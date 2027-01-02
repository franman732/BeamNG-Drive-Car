import numpy as np
import heapq
import math
import time
import threading
import copy


from constants import (
    METERS_PER_PIXEL,
    MAX_STEERING_ANGLE,
    WHEELBASE
)


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

START_HEADING = (0.0, -1.0)

PRIMITIVE_LENGTH_M = 0.60
INTEGRATION_STEP_M = METERS_PER_PIXEL * 0.5

GOAL_TOLERANCE_M = 0.40

# >1 makes the search head for the goal instead of fanning out.
HEURISTIC_WEIGHT = 1.5

# If the search runs out, still use a path that got at least this far.
MIN_PARTIAL_PATH_M = 3.0

HEADING_BINS = 72

# Hard limits on search work.
#
# The time budget is the primary limit. The iteration limit is a
# secondary safeguard in case the clock behaves unexpectedly.

MAX_SEARCH_TIME_MS = 135.0
MAX_ITERATIONS = 20000

# Check the deadline every N popped queue entries.
# A smaller value gives a tighter deadline but adds overhead.

DEADLINE_CHECK_INTERVAL = 8

TRAVELEDVAL = 1.2
STEERING_COST_WEIGHT = 0.10

STEERING_ANGLES = (
    -MAX_STEERING_ANGLE,
    -0.5 * MAX_STEERING_ANGLE,
    0.0,
    0.5 * MAX_STEERING_ANGLE,
    MAX_STEERING_ANGLE
)


# Precompute values that never change between searches.

_TWO_PI = 2.0 * math.pi
_HEADING_SCALE = HEADING_BINS / _TWO_PI

_PRIMITIVE_LENGTH_PIXELS = (
    PRIMITIVE_LENGTH_M / METERS_PER_PIXEL
)

_GOAL_TOLERANCE_PIXELS = (
    GOAL_TOLERANCE_M / METERS_PER_PIXEL
)

_NUMBER_STEPS = max(
    1,
    int(math.ceil(
        PRIMITIVE_LENGTH_M / INTEGRATION_STEP_M
    ))
)

_DS = PRIMITIVE_LENGTH_M / _NUMBER_STEPS

_INV_METERS_PER_PIXEL = 1.0 / METERS_PER_PIXEL

_STEERING_DATA = tuple(
    (
        steeringAngle,
        -math.tan(steeringAngle) / WHEELBASE,
        abs(steeringAngle) / MAX_STEERING_ANGLE
    )
    for steeringAngle in STEERING_ANGLES
)


# ==============================================================================
# 2. PERFORMANCE TIMING
# ==============================================================================

LAST_HYBRID_ASTAR_TIMINGS = None
HYBRID_ASTAR_TIMING_HISTORY = []

MAX_TIMING_HISTORY = 200

_TIMING_LOCK = threading.Lock()


class TimingCollector:

    def __init__(self):

        self.statistics = {}
        self.metadata = {}

    def record(self, name, elapsed):

        stats = self.statistics.get(name)

        if stats is None:

            stats = {
                "calls": 0,
                "total": 0.0,
                "maximum": 0.0
            }

            self.statistics[name] = stats

        stats["calls"] += 1
        stats["total"] += elapsed

        if elapsed > stats["maximum"]:
            stats["maximum"] = elapsed

    def set_metric(self, name, value):

        self.metadata[name] = value

    def snapshot(self, totalElapsed):

        functionStatistics = {}

        for name, stats in self.statistics.items():

            calls = stats["calls"]
            total = stats["total"]

            functionStatistics[name] = {
                "calls": calls,
                "total_ms": total * 1000.0,
                "average_ms": (
                    total / calls * 1000.0
                    if calls
                    else 0.0
                ),
                "maximum_ms": stats["maximum"] * 1000.0
            }

        result = {
            "total_ms": totalElapsed * 1000.0,
            "functions": functionStatistics,
            "metadata": self.metadata.copy()
        }

        result["search_loop_ms"] = (
            functionStatistics.get(
                "search_loop",
                {}
            ).get("total_ms", 0.0)
        )

        result["simulate_motion_total_ms"] = (
            functionStatistics.get(
                "simulate_motion",
                {}
            ).get("total_ms", 0.0)
        )

        return result


def get_hybrid_astar_timings():

    with _TIMING_LOCK:

        if LAST_HYBRID_ASTAR_TIMINGS is None:
            return None

        return copy.deepcopy(
            LAST_HYBRID_ASTAR_TIMINGS
        )


def print_hybrid_astar_timings():

    with _TIMING_LOCK:

        latest = copy.deepcopy(
            LAST_HYBRID_ASTAR_TIMINGS
        )

        history = copy.deepcopy(
            HYBRID_ASTAR_TIMING_HISTORY
        )

    if latest is None:

        print("No Hybrid A* timing data is available.")
        return

    print("\n")
    print("=" * 65)
    print("                    HYBRID A* TIMING")
    print("=" * 65)

    print(
        f"TOTAL EXECUTION TIME: "
        f"{latest['total_ms']:.3f} ms"
    )

    if latest["total_ms"] > 0.0:

        print(
            f"THEORETICAL MAXIMUM FREQUENCY: "
            f"{1000.0 / latest['total_ms']:.2f} Hz"
        )

    print("-" * 65)

    functionOrder = (
        "setup",
        "search_loop",
        "simulate_motion",
        "reconstruct_path"
    )

    print("FUNCTION TIMINGS:")

    for name in functionOrder:

        stats = latest["functions"].get(name)

        if stats is None:
            continue

        print(f"\n{name}:")

        print(f"    Total:   {stats['total_ms']:.3f} ms")
        print(f"    Average: {stats['average_ms']:.6f} ms")
        print(f"    Maximum: {stats['maximum_ms']:.3f} ms")
        print(f"    Calls:   {stats['calls']}")

    metadata = latest["metadata"]

    print("\n" + "-" * 65)
    print("SEARCH STATISTICS:")

    for key, label in (
        ("iterations", "Iterations"),
        ("expanded_states", "Expanded states"),
        ("generated_nodes", "Generated nodes"),
        ("motion_attempts", "Motion attempts"),
        ("accepted_motions", "Accepted motions"),
        ("rejected_motions", "Rejected motions"),
        ("same_state_rejections", "Same-state rejections"),
        ("non_improving_rejections", "Non-improving rejections"),
        ("stale_queue_entries", "Stale queue entries"),
        ("maximum_heap_size", "Maximum heap size"),
        ("path_points", "Final path points")
    ):

        print(label + ":", metadata.get(key, 0))

    print("Search successful:", metadata.get("success", False))
    print("Timed out:", metadata.get("timed_out", False))
    print("Iteration limit reached:", metadata.get("iteration_limit", False))

    print("-" * 65)

    if history:

        print("HISTORICAL PERFORMANCE:")
        print("Recorded searches:", len(history))

        for key, label in (
            ("total_ms", "Total execution"),
            ("search_loop_ms", "Search loop"),
            ("simulate_motion_total_ms", "Motion simulation")
        ):

            values = np.asarray(
                [entry[key] for entry in history],
                dtype=float
            )

            print(f"\n{label}:")

            print(f"    Average: {np.mean(values):.3f} ms")
            print(f"    Median:  {np.median(values):.3f} ms")

            print(
                f"    95th percentile: "
                f"{np.percentile(values, 95):.3f} ms"
            )

            print(f"    Maximum: {np.max(values):.3f} ms")

    print("=" * 65)
    print("\n")


def clear_hybrid_astar_timing_history():

    global LAST_HYBRID_ASTAR_TIMINGS

    with _TIMING_LOCK:

        LAST_HYBRID_ASTAR_TIMINGS = None
        HYBRID_ASTAR_TIMING_HISTORY.clear()


# ==============================================================================
# 3. GENERAL HELPERS
# ==============================================================================

def calcDist(p1, p2):

    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])

    return math.hypot(dx, dy)


def normalize_angle(angle):

    return (angle + math.pi) % _TWO_PI - math.pi


def heading_to_bin(theta):

    angle = theta % _TWO_PI

    return int(round(
        angle * _HEADING_SCALE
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
# 4. VEHICLE MOTION MODEL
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

    curvature = -math.tan(steeringAngle) / WHEELBASE

    numberSteps = _NUMBER_STEPS
    ds = _DS

    edgePoints = []
    penaltyCost = 0.0

    lastPenaltyX, lastPenaltyY = startPixel

    straight = abs(curvature) < 1e-10

    for _ in range(numberSteps):

        newTheta = theta + curvature * ds

        if straight:

            dx = ds * math.cos(theta)
            dy = ds * math.sin(theta)

        else:

            dx = (
                math.sin(newTheta) - math.sin(theta)
            ) / curvature

            dy = (
                math.cos(theta) - math.cos(newTheta)
            ) / curvature

        x += dx * _INV_METERS_PER_PIXEL
        y += dy * _INV_METERS_PER_PIXEL

        theta = normalize_angle(newTheta)

        pixelX = int(round(x))
        pixelY = int(round(y))

        if (
            pixelX < 0 or
            pixelX >= width or
            pixelY < 0 or
            pixelY >= height
        ):
            return None

        if occupancy[pixelY, pixelX] != 0:

            if (
                pixelX != startPixel[0] or
                pixelY != startPixel[1]
            ):
                return None

        if (
            pixelX != lastPenaltyX or
            pixelY != lastPenaltyY
        ):

            penaltyValue = float(
                penalty[pixelY, pixelX]
            )

            if math.isfinite(penaltyValue) and penaltyValue > 0.0:
                penaltyCost += penaltyValue

            lastPenaltyX = pixelX
            lastPenaltyY = pixelY

        edgePoints.append((x, y))

    return (
        (x, y, theta),
        edgePoints,
        penaltyCost
    )


# ==============================================================================
# 5. PATH RECONSTRUCTION
# ==============================================================================

def reconstruct_path(nodes, currentNode):

    nodeChain = []

    while currentNode is not None:

        nodeChain.append(currentNode)
        currentNode = nodes[currentNode][2]

    nodeChain.reverse()

    startPose = nodes[nodeChain[0]][0]

    path = [
        (startPose[0], startPose[1])
    ]

    for nodeID in nodeChain[1:]:

        path.extend(
            nodes[nodeID][3]
        )

    return path


# ==============================================================================
# 6. HYBRID A* IMPLEMENTATION
# ==============================================================================

def _Hybrid_A_star_impl(
    occupancy,
    start,
    end,
    penalty,
    start_heading,
    timings,
    reference=None
):

    setupStart = time.perf_counter()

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

    # Optional continuous lane guide in grid coordinates, x for each row.
    # The additional motion primitive follows its tangent. The normal
    # steering choices stay available if that primitive would collide.
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (height,) or not np.isfinite(reference).all():
            raise ValueError("Invalid lane reference.")
        headings = -math.pi / 2 - np.arctan(np.gradient(reference))

    startX = float(start[0])
    startY = float(start[1])

    endX = float(end[0])
    endY = float(end[1])

    startPixelX = int(round(startX))
    startPixelY = int(round(startY))

    if (
        startPixelX < 0 or
        startPixelX >= width or
        startPixelY < 0 or
        startPixelY >= height
    ):
        return None

    endPixelX = int(round(endX))
    endPixelY = int(round(endY))

    if (
        endPixelX < 0 or
        endPixelX >= width or
        endPixelY < 0 or
        endPixelY >= height
    ):
        return None

    if penalty is None:

        penalty = np.zeros(
            occupancy.shape,
            dtype=np.float64
        )

    else:

        penalty = np.asarray(
            penalty,
            dtype=np.float64
        )

        if penalty.shape != occupancy.shape:

            raise ValueError(
                "Penalty grid and occupancy grid must have matching shapes."
            )

    headingX = float(start_heading[0])
    headingY = float(start_heading[1])

    headingMagnitude = math.hypot(
        headingX,
        headingY
    )

    if headingMagnitude < 1e-9:
        raise ValueError("Starting heading cannot be zero.")

    inverseHeadingMagnitude = 1.0 / headingMagnitude

    headingX *= inverseHeadingMagnitude
    headingY *= inverseHeadingMagnitude

    startTheta = math.atan2(
        headingY,
        headingX
    )

    startPose = (
        startX,
        startY,
        startTheta
    )

    startToGoalDistance = math.hypot(
        endX - startX,
        endY - startY
    )

    if startToGoalDistance <= _GOAL_TOLERANCE_PIXELS:
        return None

    startKey = (
        startPixelX,
        startPixelY,
        heading_to_bin(startTheta)
    )

    startPenalty = get_penalty_value(
        penalty,
        startPixelX,
        startPixelY
    )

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

    heap = [
        (
            startPenalty + startToGoalDistance,
            startPenalty,
            0
        )
    ]

    nextNodeID = 1
    goalNode = None
    bestNode, bestH = 0, startToGoalDistance

    maximumHeapSize = 1

    timings.record(
        "setup",
        time.perf_counter() - setupStart
    )

    # --------------------------------------------------------------------------
    # Counters
    # --------------------------------------------------------------------------

    iterations = 0
    expandedStates = 0

    motionAttempts = 0
    acceptedMotions = 0
    rejectedMotions = 0

    sameStateRejections = 0
    nonImprovingRejections = 0
    staleQueueEntries = 0

    timedOut = False
    iterationLimitReached = False

    # --------------------------------------------------------------------------
    # Deadline
    # --------------------------------------------------------------------------

    searchStart = time.perf_counter()

    budget_ms = MAX_SEARCH_TIME_MS if reference is None else 45.0
    deadline = searchStart + budget_ms / 1000.0

    # Local references avoid repeated global lookups in the hot loop.

    heappop = heapq.heappop
    heappush = heapq.heappush

    hypot = math.hypot
    roundFunction = round
    normalizeAngle = normalize_angle
    headingToBin = heading_to_bin

    steeringData = _STEERING_DATA

    primitiveCost = (
        _PRIMITIVE_LENGTH_PIXELS * TRAVELEDVAL
    )

    steeringWeight = (
        STEERING_COST_WEIGHT *
        _PRIMITIVE_LENGTH_PIXELS
    )

    inverseMetersPerPixel = _INV_METERS_PER_PIXEL

    numberSteps = _NUMBER_STEPS
    ds = _DS

    # --------------------------------------------------------------------------
    # Search
    # --------------------------------------------------------------------------

    while heap:

        if iterations >= MAX_ITERATIONS:

            iterationLimitReached = True
            break

        if iterations % DEADLINE_CHECK_INTERVAL == 0:

            if time.perf_counter() >= deadline:

                timedOut = True
                break

        _, currentG, currentNodeID = heappop(heap)

        iterations += 1

        currentPose, nodeG, _, _ = nodes[currentNodeID]

        x, y, theta = currentPose

        currentKey = (
            int(roundFunction(x)),
            int(roundFunction(y)),
            headingToBin(theta)
        )

        if bestNodeForKey.get(currentKey) != currentNodeID:

            staleQueueEntries += 1
            continue

        if currentG > nodeG + 1e-9:

            staleQueueEntries += 1
            continue

        expandedStates += 1

        distanceToGoal = hypot(
            endX - x,
            endY - y
        )

        if distanceToGoal <= _GOAL_TOLERANCE_PIXELS:

            goalNode = currentNodeID
            break

        # ----------------------------------------------------------------------
        # Expand steering primitives
        # ----------------------------------------------------------------------

        choices = steeringData
        if reference is not None:
            # Integrate to the next tangent, with a small correction for
            # accumulated lateral error. Avoid snapping to half/full lock.
            # Interpolate at the continuous pose so rounding to a row
            # cannot introduce a spurious bend into a smooth arc.
            row = max(0, min(int(y), height - 2))
            ref_x = reference[row] + (y - row) * (reference[row+1] - reference[row])
            ahead = y + _PRIMITIVE_LENGTH_PIXELS * math.sin(theta)
            ahead = min(height - 1.0, max(0.0, ahead))
            j = min(int(ahead), height - 2)
            desired = headings[j] + (ahead - j) * (headings[j+1] - headings[j])
            desired += math.atan((ref_x - x) * METERS_PER_PIXEL * 0.25)
            k = normalizeAngle(desired - theta) / PRIMITIVE_LENGTH_M
            steer = max(-MAX_STEERING_ANGLE,
                        min(MAX_STEERING_ANGLE, -math.atan(WHEELBASE * k)))
            guided = (steer, -math.tan(steer) / WHEELBASE, abs(steer) / MAX_STEERING_ANGLE)
            choices = (guided,) + steeringData

        for steeringAngle, curvature, steeringRatio in choices:

            motionAttempts += 1

            # --------------------------------------------------------------
            # Simulate motion.
            #
            # This is intentionally inlined rather than calling a helper.
            # It avoids function-call overhead thousands of times per search.
            # --------------------------------------------------------------

            newX = x
            newY = y
            newTheta = theta

            penaltyCost = 0.0

            lastPenaltyX, lastPenaltyY = currentKey[:2]

            edgePoints = []

            straight = abs(curvature) < 1e-10

            collision = False

            for _ in range(numberSteps):

                nextTheta = newTheta + curvature * ds

                if straight:

                    dx = ds * math.cos(newTheta)
                    dy = ds * math.sin(newTheta)

                else:

                    dx = (
                        math.sin(nextTheta) -
                        math.sin(newTheta)
                    ) / curvature

                    dy = (
                        math.cos(newTheta) -
                        math.cos(nextTheta)
                    ) / curvature

                newX += dx * inverseMetersPerPixel
                newY += dy * inverseMetersPerPixel

                newTheta = normalizeAngle(nextTheta)

                pixelX = int(roundFunction(newX))
                pixelY = int(roundFunction(newY))

                if (
                    pixelX < 0 or
                    pixelX >= width or
                    pixelY < 0 or
                    pixelY >= height
                ):

                    collision = True
                    break

                if occupancy[pixelY, pixelX] != 0:

                    if (
                        pixelX != startPixelX or
                        pixelY != startPixelY
                    ):

                        collision = True
                        break

                if (
                    pixelX != lastPenaltyX or
                    pixelY != lastPenaltyY
                ):

                    penaltyValue = float(
                        penalty[pixelY, pixelX]
                    )

                    if (
                        math.isfinite(penaltyValue) and
                        penaltyValue > 0.0
                    ):

                        penaltyCost += penaltyValue

                    lastPenaltyX = pixelX
                    lastPenaltyY = pixelY

                edgePoints.append(
                    (newX, newY)
                )

            if collision:

                rejectedMotions += 1
                continue

            acceptedMotions += 1

            # --------------------------------------------------------------
            # State discretization
            # --------------------------------------------------------------

            newKey = (
                int(roundFunction(newX)),
                int(roundFunction(newY)),
                headingToBin(newTheta)
            )

            if newKey == currentKey:

                sameStateRejections += 1
                continue

            # --------------------------------------------------------------
            # Cost calculation
            # --------------------------------------------------------------

            steeringCost = (
                steeringWeight * steeringRatio
            )

            tentativeG = (
                currentG +
                primitiveCost +
                penaltyCost +
                steeringCost
            )

            if reference is not None:
                # Score along the whole bend, not just distance to its end.
                # The guided primitive costs least when it is traversable.
                cross_track = abs(newX - reference[newKey[1]]) * METERS_PER_PIXEL
                heading_error = abs(normalizeAngle(newTheta - desired))
                tentativeG += _PRIMITIVE_LENGTH_PIXELS * (
                    0.35 * cross_track + 2.0 * heading_error
                )

            previousNodeID = bestNodeForKey.get(newKey)

            if previousNodeID is not None:

                previousG = nodes[previousNodeID][1]

                if tentativeG >= previousG - 1e-9:

                    nonImprovingRejections += 1
                    continue

            # --------------------------------------------------------------
            # Store improved state
            # --------------------------------------------------------------

            newNodeID = nextNodeID
            nextNodeID += 1

            newPose = (
                newX,
                newY,
                newTheta
            )

            nodes[newNodeID] = (
                newPose,
                tentativeG,
                currentNodeID,
                edgePoints
            )

            bestNodeForKey[newKey] = newNodeID

            heuristic = hypot(
                endX - newX,
                endY - newY
            )

            newF = tentativeG + HEURISTIC_WEIGHT * heuristic

            if heuristic < bestH:
                bestNode, bestH = newNodeID, heuristic

            heappush(
                heap,
                (
                    newF,
                    tentativeG,
                    newNodeID
                )
            )

            heapSize = len(heap)

            if heapSize > maximumHeapSize:
                maximumHeapSize = heapSize

    # --------------------------------------------------------------------------
    # Record search timing and counters
    # --------------------------------------------------------------------------

    searchElapsed = time.perf_counter() - searchStart

    timings.record(
        "search_loop",
        searchElapsed
    )

    timings.set_metric("iterations", iterations)
    timings.set_metric("expanded_states", expandedStates)
    timings.set_metric("generated_nodes", len(nodes))

    timings.set_metric("motion_attempts", motionAttempts)
    timings.set_metric("accepted_motions", acceptedMotions)
    timings.set_metric("rejected_motions", rejectedMotions)

    timings.set_metric(
        "same_state_rejections",
        sameStateRejections
    )

    timings.set_metric(
        "non_improving_rejections",
        nonImprovingRejections
    )

    timings.set_metric(
        "stale_queue_entries",
        staleQueueEntries
    )

    timings.set_metric(
        "maximum_heap_size",
        maximumHeapSize
    )

    timings.set_metric("timed_out", timedOut)

    timings.set_metric(
        "iteration_limit",
        iterationLimitReached
    )

    # --------------------------------------------------------------------------
    # Return path
    # --------------------------------------------------------------------------

    # Out of time or options: fall back to the path that got closest to the goal.
    progress = startToGoalDistance - bestH

    minimum = MIN_PARTIAL_PATH_M if reference is None else 10.0
    if goalNode is None and progress >= minimum / METERS_PER_PIXEL:
        goalNode = bestNode

    if goalNode is None:

        timings.set_metric("success", False)
        timings.set_metric("path_points", 0)

        return None

    reconstructionStart = time.perf_counter()

    path = reconstruct_path(
        nodes,
        goalNode
    )

    timings.record(
        "reconstruct_path",
        time.perf_counter() - reconstructionStart
    )

    timings.set_metric("success", True)
    timings.set_metric("path_points", len(path))

    return path


# ==============================================================================
# 7. PUBLIC HYBRID A* FUNCTION
# ==============================================================================

def Hybrid_A_star(
    occupancy,
    start,
    end,
    penalty,
    start_heading=START_HEADING,
    reference=None
):

    global LAST_HYBRID_ASTAR_TIMINGS

    timings = TimingCollector()

    totalStart = time.perf_counter()

    result = None
    errorOccurred = False

    try:

        result = _Hybrid_A_star_impl(
            occupancy,
            start,
            end,
            penalty,
            start_heading,
            timings,
            reference
        )

        return result

    except Exception:

        errorOccurred = True
        raise

    finally:

        totalElapsed = (
            time.perf_counter() - totalStart
        )

        timings.set_metric(
            "success",
            result is not None and not errorOccurred
        )

        if errorOccurred:
            timings.set_metric("error", True)

        if result is not None:

            timings.set_metric(
                "path_points",
                len(result)
            )

        snapshot = timings.snapshot(
            totalElapsed
        )

        with _TIMING_LOCK:

            LAST_HYBRID_ASTAR_TIMINGS = snapshot

            HYBRID_ASTAR_TIMING_HISTORY.append(
                snapshot
            )

            if len(HYBRID_ASTAR_TIMING_HISTORY) > MAX_TIMING_HISTORY:

                del HYBRID_ASTAR_TIMING_HISTORY[
                    0
                ]


# ==============================================================================
# 8. COMPATIBILITY FUNCTIONS
# ==============================================================================

def A_star(
    occupancy,
    start,
    end,
    penalty,
    start_heading=START_HEADING,
    reference=None
):

    return Hybrid_A_star(
        occupancy,
        start,
        end,
        penalty,
        start_heading,
        reference
    )


def create_path(
    occupancy,
    start,
    end,
    penalty,
    reference=None
):

    return Hybrid_A_star(
        occupancy,
        start,
        end,
        penalty,
        START_HEADING,
        reference
    )
