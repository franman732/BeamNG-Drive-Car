import numpy as np
import heapq
import math

from constants import (
    METERS_PER_PIXEL,
    MAX_STEERING_ANGLE,
    WHEELBASE
)


# ==============================================================================
# 1. HYBRID A* CONFIGURATION
# ==============================================================================

# The occupancy grid is aligned so the vehicle initially faces the top.
# Coordinates are (x, y), where positive y points down.
START_HEADING = (0.0, -1.0)

# Distance traveled during each motion primitive.
PRIMITIVE_LENGTH_M = 0.25

# Check the vehicle's center frequently along each primitive.
INTEGRATION_STEP_M = METERS_PER_PIXEL * 0.5

# The goal can be reached within this distance, regardless of final heading.
GOAL_TOLERANCE_M = 0.20

# Discretization used to distinguish heading states.
HEADING_BINS = 72

# Maximum number of states expanded before giving up.
MAX_ITERATIONS = 150000

# Cost configuration.
TRAVELEDVAL = 1.2
STEERING_COST_WEIGHT = 0.10

# Try several steering angles, including intermediate steering angles.
STEERING_ANGLES = (
    -MAX_STEERING_ANGLE,
    -0.5 * MAX_STEERING_ANGLE,
    0.0,
    0.5 * MAX_STEERING_ANGLE,
    MAX_STEERING_ANGLE
)


# ==============================================================================
# 2. GENERAL HELPERS
# ==============================================================================

def calcDist(p1, p2):

    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    return np.linalg.norm(p2 - p1)


def normalize_angle(angle):

    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def heading_to_bin(theta):

    angle = theta % (2.0 * math.pi)

    return int(round(
        angle * HEADING_BINS / (2.0 * math.pi)
    )) % HEADING_BINS


def get_state_key(pose):

    x, y, theta = pose

    return (
        int(round(x)),
        int(round(y)),
        heading_to_bin(theta)
    )


def get_penalty_value(penalty, x, y):

    value = float(penalty[y, x])

    if not math.isfinite(value):
        return 0.0

    return max(0.0, value)


# ==============================================================================
# 3. VEHICLE MOTION MODEL
# ==============================================================================

def simulate_motion(
    pose,
    steeringAngle,
    occupancy,
    penalty,
    startPixel
):

    x, y, theta = pose

    height, width = occupancy.shape

    # Bicycle-model curvature.
    #
    # Positive steering represents a left turn.
    # Since image y increases downward, left turns decrease theta.

    curvature = -math.tan(steeringAngle) / WHEELBASE

    numberSteps = max(
        1,
        int(math.ceil(PRIMITIVE_LENGTH_M / INTEGRATION_STEP_M))
    )

    ds = PRIMITIVE_LENGTH_M / numberSteps

    edgePoints = []

    penaltyCost = 0.0

    lastPenaltyPixel = startPixel

    for _ in range(numberSteps):

        deltaTheta = curvature * ds
        newTheta = theta + deltaTheta

        # Integrate the bicycle model.
        #
        # This uses the exact circular-arc displacement for
        # constant steering over this integration step.

        if abs(curvature) < 1e-10:

            dx = ds * math.cos(theta)
            dy = ds * math.sin(theta)

        else:

            dx = (
                math.sin(newTheta) - math.sin(theta)
            ) / curvature

            dy = (
                math.cos(theta) - math.cos(newTheta)
            ) / curvature

        # Convert displacement in meters to occupancy-grid pixels.

        x += dx / METERS_PER_PIXEL
        y += dy / METERS_PER_PIXEL

        theta = normalize_angle(newTheta)

        pixelX = int(round(x))
        pixelY = int(round(y))

        # Reject motion outside the occupancy grid.

        if not (
            0 <= pixelX < width and
            0 <= pixelY < height
        ):
            return None

        currentPixel = (pixelX, pixelY)

        # Permit the primitive to leave the starting pixel.
        # All subsequent pixels must be collision-free.

        if (
            occupancy[pixelY, pixelX] != 0 and
            currentPixel != startPixel
        ):
            return None

        # Add clearance penalty when entering a new pixel.

        if currentPixel != lastPenaltyPixel:

            penaltyCost += get_penalty_value(
                penalty,
                pixelX,
                pixelY
            )

            lastPenaltyPixel = currentPixel

        edgePoints.append((x, y))

    newPose = (x, y, theta)

    return newPose, edgePoints, penaltyCost


# ==============================================================================
# 4. PATH RECONSTRUCTION
# ==============================================================================

def reconstruct_path(nodes, currentNode):

    nodeChain = []

    while currentNode is not None:

        nodeChain.append(currentNode)

        currentNode = nodes[currentNode][2]

    nodeChain.reverse()

    # Start with the original vehicle position.

    startPose = nodes[nodeChain[0]][0]

    path = [
        (startPose[0], startPose[1])
    ]

    # Every node stores the intermediate positions generated
    # by the motion primitive connecting it to its parent.

    for nodeID in nodeChain[1:]:

        edgePoints = nodes[nodeID][3]

        path.extend(edgePoints)

    return path


# ==============================================================================
# 5. HYBRID A*
# ==============================================================================

def Hybrid_A_star(
    occupancy,
    start,
    end,
    penalty,
    start_heading=START_HEADING
):

    occupancy = np.asarray(occupancy)

    if occupancy.ndim != 2:
        raise ValueError("Occupancy grid must be a 2D array.")

    if METERS_PER_PIXEL <= 0:
        raise ValueError("METERS_PER_PIXEL must be positive.")

    if WHEELBASE <= 0:
        raise ValueError("WHEELBASE must be positive.")

    if MAX_STEERING_ANGLE <= 0:
        raise ValueError("MAX_STEERING_ANGLE must be positive.")

    height, width = occupancy.shape

    # Convert the input positions into continuous grid coordinates.

    startX = float(start[0])
    startY = float(start[1])

    endX = float(end[0])
    endY = float(end[1])

    startPixel = (
        int(round(startX)),
        int(round(startY))
    )

    # Verify that the start and goal are inside the map.

    if not (
        0 <= startPixel[0] < width and
        0 <= startPixel[1] < height
    ):
        return None

    if not (
        0 <= int(round(endX)) < width and
        0 <= int(round(endY)) < height
    ):
        return None

    # Validate the penalty grid.

    if penalty is None:

        penalty = np.zeros(
            occupancy.shape,
            dtype=float
        )

    else:

        penalty = np.asarray(
            penalty,
            dtype=float
        )

        if penalty.shape != occupancy.shape:
            raise ValueError(
                "Penalty grid and occupancy grid must have matching shapes."
            )

    # Convert the starting heading into an angle.
    #
    # theta = atan2(direction_y, direction_x)
    #
    # For (0, -1), theta is -pi/2.

    heading = np.asarray(
        start_heading,
        dtype=float
    )

    headingMagnitude = np.linalg.norm(heading)

    if headingMagnitude < 1e-9:
        raise ValueError("Starting heading cannot be zero.")

    heading /= headingMagnitude

    startTheta = math.atan2(
        heading[1],
        heading[0]
    )

    startPose = (
        startX,
        startY,
        startTheta
    )

    # A path shorter than the goal tolerance is not useful
    # as a driving trajectory.

    if calcDist(
        (startX, startY),
        (endX, endY)
    ) <= GOAL_TOLERANCE_M / METERS_PER_PIXEL:

        return None

    # --------------------------------------------------------------------------
    # Initialize the search.
    # --------------------------------------------------------------------------

    startKey = get_state_key(startPose)

    startPenalty = get_penalty_value(
        penalty,
        startPixel[0],
        startPixel[1]
    )

    # Each node stores:
    #
    # (pose, gScore, parentNodeID, edgePoints)
    #
    # Nodes are stored by unique ID rather than only by state key.
    # This keeps previously generated parent paths valid when a better
    # continuous pose later reaches the same discretized state.

    nodes = {
        0: (
            startPose,
            startPenalty,
            None,
            []
        )
    }

    bestNodeForKey = {
        startKey: 0
    }

    heap = []

    heuristic = calcDist(
        (startX, startY),
        (endX, endY)
    )

    heapq.heappush(
        heap,
        (startPenalty + heuristic, startPenalty, 0)
    )

    nextNodeID = 1

    goalNode = None

    goalTolerancePixels = (
        GOAL_TOLERANCE_M / METERS_PER_PIXEL
    )

    primitiveLengthPixels = (
        PRIMITIVE_LENGTH_M / METERS_PER_PIXEL
    )

    # --------------------------------------------------------------------------
    # Search.
    # --------------------------------------------------------------------------

    iterations = 0

    while heap and iterations < MAX_ITERATIONS:

        _, currentG, currentNodeID = heapq.heappop(heap)

        iterations += 1

        currentPose, nodeG, _, _ = nodes[currentNodeID]

        currentKey = get_state_key(currentPose)

        # Ignore outdated queue entries.

        if bestNodeForKey.get(currentKey) != currentNodeID:
            continue

        if currentG > nodeG + 1e-9:
            continue

        x, y, theta = currentPose

        # The goal does not specify a final heading.
        # Any heading is acceptable once the target position is reached.

        distanceToGoal = math.hypot(
            endX - x,
            endY - y
        )

        if distanceToGoal <= goalTolerancePixels:

            goalNode = currentNodeID

            break

        # ----------------------------------------------------------------------
        # Expand the current state using each steering primitive.
        # ----------------------------------------------------------------------

        for steeringAngle in STEERING_ANGLES:

            result = simulate_motion(
                currentPose,
                steeringAngle,
                occupancy,
                penalty,
                startPixel
            )

            if result is None:
                continue

            newPose, edgePoints, penaltyCost = result

            newKey = get_state_key(newPose)

            if newKey == currentKey:
                continue

            # Distance traveled is measured in grid pixels.
            # This preserves the relative scale of your previous A* cost.

            distanceCost = (
                primitiveLengthPixels * TRAVELEDVAL
            )

            steeringRatio = (
                abs(steeringAngle) / MAX_STEERING_ANGLE
            )

            steeringCost = (
                STEERING_COST_WEIGHT *
                steeringRatio *
                primitiveLengthPixels
            )

            tentativeG = (
                currentG +
                distanceCost +
                penaltyCost +
                steeringCost
            )

            # Check whether this state has already been reached more cheaply.

            previousNodeID = bestNodeForKey.get(newKey)

            if previousNodeID is not None:

                previousG = nodes[previousNodeID][1]

                if tentativeG >= previousG - 1e-9:
                    continue

            # Store a new immutable search node.

            newNodeID = nextNodeID
            nextNodeID += 1

            nodes[newNodeID] = (
                newPose,
                tentativeG,
                currentNodeID,
                edgePoints
            )

            bestNodeForKey[newKey] = newNodeID

            # Euclidean distance is a lower-bound heuristic because
            # the vehicle cannot travel less than straight-line distance.

            heuristic = math.hypot(
                endX - newPose[0],
                endY - newPose[1]
            )

            newF = tentativeG + heuristic

            heapq.heappush(
                heap,
                (
                    newF,
                    tentativeG,
                    newNodeID
                )
            )

    # --------------------------------------------------------------------------
    # Return the reconstructed path.
    # --------------------------------------------------------------------------

    if goalNode is None:
        return None

    path = reconstruct_path(
        nodes,
        goalNode
    )

    return path


# ==============================================================================
# 6. COMPATIBILITY FUNCTIONS
# ==============================================================================

def A_star(
    occupancy,
    start,
    end,
    penalty,
    start_heading=START_HEADING
):

    return Hybrid_A_star(
        occupancy,
        start,
        end,
        penalty,
        start_heading
    )


def create_path(
    occupancy,
    start,
    end,
    penalty
):

    return Hybrid_A_star(
        occupancy,
        start,
        end,
        penalty,
        START_HEADING
    )