from get_data import get_car_data, world_to_vehicle
from create_velocity_profiles import (
    build_linear_velocity_profile,
    calculate_curvature
)
from constants import (
    METERS_PER_PIXEL,
    WHEELBASE,
    MAX_STEERING_ANGLE,
    MAX_VELOCITY,
    START_POINT,
    MAX_LONG_DECEL,
    MAX_LONG_ACCEL,
    MAX_PATH_AGE,
    LOG_DRIVE
)
from pid_controller import PIDController, BeamNGCommandSender

import numpy as np
import os
import threading
import time


# --------------------------------------------------
# DRIVE CONTROLLER CONFIGURATION
# --------------------------------------------------

LOOKAHEAD_DIST = 5.0
LOOKAHEAD_GAIN = 0.50

MIN_LOOKAHEAD = 6.0
MAX_LOOKAHEAD = 15.0

MIN_REMAINING_PATH = 4.0     # [m] below this, stop steering at the path end
STEER_FILTER_TIME = 0.055    # [s] attenuate small frame-to-frame changes
MAX_STEER_LAT_ACCEL = 4.0    # [m/s^2] limits steering at speed
MAX_STEER_RATE = 1.0         # [steering input per second]

class DriveController:
    def __init__(self, updateRate=60):

        if updateRate <= 0:
            raise ValueError("Update rate must be greater than zero.")

        # Controller loop configuration
        self.updateRate = updateRate
        self.updateInterval = 1.0 / updateRate

        # Thread management
        self.running = False
        self.thread = None
        self.stopEvent = threading.Event()

        # Shared trajectory information
        self.trajectoryLock = threading.Lock()
        self._startData = None
        self.trajectoryVersion = 0

        # Controller output information
        self.outputLock = threading.Lock()

        self.targetSteering = 0.0
        self.targetVelocity = 0.0
        self.currentVelocity = 0.0
        self.currentCurvature = 0.0

        # Active trajectory information
        self.activeVersion = -1
        self.trajectoryProgress = 0

        self.interpolatedPath = None
        self.pathPositions = None

        self.cumulativeDistances = None
        self.curvature = None
        self.forwardVelProfile = None

        # Captured reference pose
        self.referencePosition = None
        self.referenceYaw = None

        # Current vehicle position in occupancy-grid coordinates
        self.carOccPos = np.array([0.0, 0.0])
        self.carOccAngle = 0.0

        # Vehicle speed at trajectory capture
        self.carSpeed = 0.0

        # Path age, steering limiter and debug log
        self.pathTime = 0.0
        self.activeLane = None
        self.frameCheck = "no_path"
        self.laneOffset = self.laneWidth = self.fitError = float("nan")
        self.lastSteering = 0.0
        self.logFile = None
        self.logEnabled = LOG_DRIVE

        # PID controller and BeamNG communication
        self.pidController = PIDController(
            speedKp=1.1,
            speedErrorDeadband=0.05,
            accelerationDeadband=0.05,
            accelerationFilterTime=0.10,
            brakingFilterTime=0.04
        )

        self.commandSender = BeamNGCommandSender(
            host="127.0.0.1",
            port=4445
        )

    # --------------------------------------------------
    # TRAJECTORY INPUT
    # --------------------------------------------------

    @property
    def startData(self):

        with self.trajectoryLock:
            return self._startData

    @startData.setter
    def startData(self, newData):

        with self.trajectoryLock:

            self._startData = newData
            self.trajectoryVersion += 1

    def updateTrajectory(self, newData):
        """
        Supply a new trajectory package.

        This can also be done by assigning directly to startData.
        Either method increments the trajectory version.
        """

        self.startData = newData

    def _getLatestTrajectory(self):

        with self.trajectoryLock:

            return (
                self._startData,
                self.trajectoryVersion
            )

    # --------------------------------------------------
    # PUBLIC FUNCTIONS
    # --------------------------------------------------

    @staticmethod
    def wrap_angle(angle):

        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def start(self):
        """Start the persistent drive controller thread."""

        if self.thread is not None and self.thread.is_alive():
            return

        self.stopEvent.clear()
        self.running = True

        self.thread = threading.Thread(
            target=self._controllerLoop,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        """Stop the controller thread."""

        self.running = False
        self.stopEvent.set()

        if self.thread is not None:

            if self.thread is not threading.current_thread():
                self.thread.join()

        self.thread = None

        self._setSafeOutputs()
        if self.logFile is not None:
            self.logFile.close()
            self.logFile = None

    @staticmethod
    def calculateLookaheadDistance(currentVelocity):

        lookaheadDistance = (
            LOOKAHEAD_DIST
            + LOOKAHEAD_GAIN * abs(currentVelocity)
        )

        return np.clip(
            lookaheadDistance,
            MIN_LOOKAHEAD,
            MAX_LOOKAHEAD
        )

    # --------------------------------------------------
    # COORDINATE TRANSFORMATIONS
    # --------------------------------------------------

    @staticmethod
    def transformToOccupancyGrid(
        deltaX,
        deltaY,
        deltaAngle,
        pixelsPerMeter,
        initialGridPosition,
        referenceYaw
    ):

        forwardDisplacement, leftDisplacement = world_to_vehicle(
            deltaX, deltaY, referenceYaw
        )

        # Occupancy-grid x points right.
        # Occupancy-grid y points down.

        pixelDisplacement = np.array([
            -leftDisplacement * pixelsPerMeter,
            -forwardDisplacement * pixelsPerMeter
        ])

        currentGridPosition = (
            np.asarray(initialGridPosition, dtype=float)
            + pixelDisplacement
        )

        # Both the raw telemetry and the image rotate positive to the
        # right. Wrap differences when the sender crosses +/- pi.
        gridAngle = DriveController.wrap_angle(deltaAngle)

        return currentGridPosition, gridAngle

    @staticmethod
    def gridPointToVehicleCoordinates(
        targetPoint,
        currentGridPosition,
        gridAngle
    ):

        delta = (
            np.asarray(targetPoint, dtype=float)
            - np.asarray(currentGridPosition, dtype=float)
        )

        dx = delta[0]
        dy = delta[1]

        c = np.cos(gridAngle)
        s = np.sin(gridAngle)

        forward = s * dx - c * dy
        left = -c * dx - s * dy

        return np.array([forward, left])

    # --------------------------------------------------
    # VEHICLE STATE
    # --------------------------------------------------

    @staticmethod
    def calculateLongitudinalVelocity(
        globalVelocity,
        currentHeading
    ):

        forward, _ = world_to_vehicle(
            globalVelocity[0], globalVelocity[1], currentHeading
        )
        return forward

    # --------------------------------------------------
    # PATH TRACKING
    # --------------------------------------------------

    @staticmethod
    def find_closest_point(
        interpolatedPoints,
        currentPos,
        previousIndex=0,
        searchAhead=30,
        backwardAllowance=2
    ):

        currentPos = np.asarray(currentPos, dtype=float)

        if len(interpolatedPoints) == 0:
            raise ValueError("Interpolated path cannot be empty.")

        # Only search near the previous path position.
        startIndex = max(
            0,
            previousIndex - backwardAllowance
        )

        endIndex = min(
            len(interpolatedPoints),
            previousIndex + searchAhead + 1
        )

        localPath = interpolatedPoints[startIndex:endIndex]

        distances = np.linalg.norm(
            localPath - currentPos,
            axis=1
        )

        localClosestIndex = int(np.argmin(distances))

        closestIndex = startIndex + localClosestIndex

        return (
            closestIndex,
            interpolatedPoints[closestIndex],
            distances[localClosestIndex]
        )

    @staticmethod
    def calculatePurePursuit(targetLocal):
        forward = targetLocal[0]
        left = targetLocal[1]

        lookaheadDistance = np.linalg.norm(targetLocal)

        if lookaheadDistance < 1e-6:
            return 0.0, 0.0

        curvature = (
            2.0 * left / (lookaheadDistance ** 2)
        )

        steeringAngle = np.arctan(
            WHEELBASE * curvature
        )

        steeringAngle = np.clip(
            steeringAngle,
            -MAX_STEERING_ANGLE,
            MAX_STEERING_ANGLE
        )

        return steeringAngle, curvature

    
    
    @staticmethod
    def getVelocityTargets(
        velocityProfile,
        cumulativeDistances,
        closestIndex
    ):

        velocityProfile = np.asarray(
            velocityProfile,
            dtype=float
        )

        cumulativeDistances = np.asarray(
            cumulativeDistances,
            dtype=float
        )

        if velocityProfile.ndim != 1:
            raise ValueError("Velocity profile must be one-dimensional.")

        if cumulativeDistances.ndim != 1:
            raise ValueError("Cumulative distances must be one-dimensional.")

        if len(velocityProfile) != len(cumulativeDistances):
            raise ValueError("Velocity profile and distance dimensions do not match.")

        if len(velocityProfile) == 0:
            raise ValueError("Velocity profile cannot be empty.")

        closestIndex = int(np.clip(
            closestIndex,
            0,
            len(velocityProfile) - 1
        ))

        # --------------------------------------------------
        # 1. CURRENT TARGET VELOCITY
        # --------------------------------------------------

        # The target velocity corresponds to the current
        # position along the planned trajectory.

        currentProfileVelocity = float(
            velocityProfile[closestIndex]
        )

        targetVelocity = min(
            currentProfileVelocity,
            MAX_VELOCITY
        )

        # --------------------------------------------------
        # 2. FEEDFORWARD ACCELERATION
        # --------------------------------------------------

        # A ~2 m baseline keeps the feedforward term from reacting to one
        # noisy derivative sample. The profile is already braking-limited.
        nextIndex = min(len(velocityProfile) - 1, int(np.searchsorted(
            cumulativeDistances, cumulativeDistances[closestIndex] + 2.0)))

        if nextIndex <= closestIndex:

            feedforwardAcceleration = 0.0

        else:

            currentDistance = float(
                cumulativeDistances[closestIndex]
            )

            nextDistance = float(
                cumulativeDistances[nextIndex]
            )

            segmentDistance = (
                nextDistance - currentDistance
            )

            if segmentDistance <= 1e-9:

                raise ValueError(
                    "Invalid distance between consecutive path samples."
                )

            nextProfileVelocity = float(
                velocityProfile[nextIndex]
            )

            # v_next^2 = v_current^2 + 2*a*ds
            #
            # Rearranging gives:
            # a = (v_next^2 - v_current^2) / (2*ds)

            feedforwardAcceleration = (
                nextProfileVelocity ** 2
                - currentProfileVelocity ** 2
            ) / (2.0 * segmentDistance)

        feedforwardAcceleration = float(np.clip(
            feedforwardAcceleration,
            -MAX_LONG_DECEL,
            MAX_LONG_ACCEL
        ))

        return (
            targetVelocity,
            feedforwardAcceleration
        )

    @staticmethod
    def getVelocityTarget(
        velocityProfile,
        cumulativeDistances,
        closestIndex
    ):

        targetVelocity, _ = DriveController.getVelocityTargets(
            velocityProfile,
            cumulativeDistances,
            closestIndex
        )

        return targetVelocity



    # --------------------------------------------------
    # PATH PROCESSING
    # --------------------------------------------------

    @staticmethod
    def _prepareInterpolatedPath(path):

        """
        Validate the interpolated path and remove duplicate
        consecutive positions.

        The expected path structure is:
            (positions, velocities, accelerations)
        """

        if path is None or len(path) != 3:

            raise ValueError(
                "Path must contain positions, velocities, and accelerations."
            )

        positions, velocities, accelerations = path

        positions = np.asarray(positions, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        accelerations = np.asarray(accelerations, dtype=float)

        if positions.ndim != 2 or positions.shape[1] != 2:

            raise ValueError(
                "Path positions must have shape (N, 2)."
            )

        if velocities.shape != positions.shape:
            raise ValueError("Path velocity dimensions do not match positions.")

        if accelerations.shape != positions.shape:
            raise ValueError("Path acceleration dimensions do not match positions.")

        if not (
            np.all(np.isfinite(positions))
            and np.all(np.isfinite(velocities))
            and np.all(np.isfinite(accelerations))
        ):

            raise ValueError("Path contains non-finite values.")

        # Remove consecutive duplicate positions.
        # This prevents zero-length segments from causing
        # numerical problems in curvature calculations.

        segmentLengths = np.linalg.norm(
            np.diff(positions, axis=0),
            axis=1
        )

        keepPoints = np.concatenate((
            [True],
            segmentLengths > 1e-9
        ))

        positions = positions[keepPoints]
        velocities = velocities[keepPoints]
        accelerations = accelerations[keepPoints]

        if len(positions) < 3:

            raise ValueError(
                "Interpolated path must contain at least three unique points."
            )

        return (
            positions,
            velocities,
            accelerations
        )

    @staticmethod
    def calculatePathCurvature(positions):

        """
        Calculate geometric curvature directly from path positions.

        The input positions are in occupancy-grid pixels.
        The returned curvature is in inverse meters.
        """

        differences = np.diff(positions, axis=0)

        segmentLengths = np.linalg.norm(
            differences,
            axis=1
        )

        cumulativeDistances = np.concatenate((
            [0.0],
            np.cumsum(segmentLengths)
        ))

        # Differentiate using the actual distance between points.
        # This does not require perfectly uniform point spacing.

        dx = np.gradient(
            positions[:, 0],
            cumulativeDistances,
            edge_order=2
        )

        dy = np.gradient(
            positions[:, 1],
            cumulativeDistances,
            edge_order=2
        )

        d2x = np.gradient(
            dx,
            cumulativeDistances,
            edge_order=2
        )

        d2y = np.gradient(
            dy,
            cumulativeDistances,
            edge_order=2
        )

        numerator = dx * d2y - dy * d2x

        denominator = (
            dx ** 2 + dy ** 2
        ) ** 1.5

        curvaturePixels = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 1e-9
        )

        # Convert inverse pixels into inverse meters.
        curvatureMeters = (
            curvaturePixels / METERS_PER_PIXEL
        )

        return curvatureMeters

    def _checkLaneUpdate(self, lane, position, yaw, captured, length, speed):
        """Check continuity in the previous camera frame, allowing real motion."""
        previous = self.activeLane
        if previous is None or lane is None:
            return "accepted"
        gap = captured - self.pathTime
        if gap <= 0.0:
            return "out_of_order"
        if gap > MAX_PATH_AGE and speed < 1.0:
            # Allow a fresh start after stopping or resetting the vehicle.
            return "accepted"

        delta = position - self.referencePosition
        pos, angle = self.transformToOccupancyGrid(
            delta[0], delta[1], yaw - self.referenceYaw,
            1.0 / METERS_PER_PIXEL, START_POINT, self.referenceYaw
        )
        # Project the proposed lane center at the new axle into the old
        # grid. A one-lane jump can still have a very low polynomial error.
        offset = lane.center[START_POINT[1]] - START_POINT[0]
        x = pos[0] + offset * np.cos(angle)
        y = pos[1] + offset * np.sin(angle)
        if previous.end_row <= y <= len(previous.center) - 1:
            old_x = np.interp(y, np.arange(len(previous.center)), previous.center)
            jump_m = abs(x - old_x) * METERS_PER_PIXEL
            if jump_m > 0.30 * previous.width_m:
                return "lane_jump"

            # A single bad frame in the log cut a 34 m view to 12.6 m
            # and shifted the fitted center. Bridge only a brief dropout.
            available = (pos[1] - previous.end_row) * METERS_PER_PIXEL
            if gap < 0.20 and length < 0.55 * available and jump_m > 0.35:
                return "short_outlier"
        return "accepted"

    def _buildTrajectory(self, newData, newVersion):

        """
        Prepare a newly supplied trajectory.

        This function does NOT perform A* or interpolation.
        It only processes the already interpolated path.
        """

        if newData.path is None:

            raise ValueError("No interpolated path was supplied.")

        if newData.carValues is None or len(newData.carValues) != 4:

            raise ValueError("Invalid captured vehicle data.")

        # --------------------------------------------------
        # 1. GET THE ALREADY INTERPOLATED PATH
        # --------------------------------------------------

        positions, velocities, accelerations = (
            self._prepareInterpolatedPath(newData.path)
        )

        finalPath = (
            positions,
            velocities,
            accelerations
        )

        # --------------------------------------------------
        # 2. CALCULATE PATH CURVATURE
        # --------------------------------------------------

        curvature = calculate_curvature(finalPath)

        # The spline derivatives are expressed in pixels.
        # Convert curvature from inverse pixels to inverse meters.

        curvature = curvature / METERS_PER_PIXEL

        # --------------------------------------------------
        # 3. CALCULATE CAPTURE-TIME LONGITUDINAL VELOCITY
        # --------------------------------------------------

        captureVelocity = newData.carValues[3]
        captureYaw = float(newData.carValues[2])

        if captureVelocity is None:

            raise ValueError(
                "Captured vehicle velocity is unavailable."
            )

        startSpeed = self.calculateLongitudinalVelocity(
            captureVelocity,
            captureYaw
        )

        # The velocity profile is for forward driving.
        startSpeed = np.clip(
            startSpeed,
            0.0,
            MAX_VELOCITY
        )

        # --------------------------------------------------
        # 4. BUILD THE VELOCITY PROFILE
        # --------------------------------------------------

        # A moving planning window is neither a stop line nor a new launch.
        # Compute the speed ceiling independently of measured speed. The
        # controller limits actual acceleration from the current speed.
        velocityProfile = build_linear_velocity_profile(
            finalPath, curvature, startSpeed=MAX_VELOCITY, endSpeed=MAX_VELOCITY
        )

        velocityProfile = np.asarray(
            velocityProfile,
            dtype=float
        )

        if velocityProfile.shape != (len(positions),):

            raise ValueError(
                "Velocity profile does not match the path length."
            )

        if not np.all(np.isfinite(velocityProfile)):

            raise ValueError(
                "Velocity profile contains non-finite values."
            )

        velocityProfile = np.clip(
            velocityProfile,
            0.0,
            MAX_VELOCITY
        )

        # --------------------------------------------------
        # 5. CALCULATE CUMULATIVE PATH DISTANCE
        # --------------------------------------------------

        differences = np.diff(
            positions,
            axis=0
        )

        segmentDistances = (
            np.linalg.norm(differences, axis=1)
            * METERS_PER_PIXEL
        )

        cumulativeDistances = np.concatenate((
            [0.0],
            np.cumsum(segmentDistances)
        ))

        # --------------------------------------------------
        # 6. SAVE THE CAPTURED REFERENCE POSE
        # --------------------------------------------------

        referencePosition = np.asarray(
            newData.carValues[:2],
            dtype=float
        )

        referenceYaw = float(newData.carValues[2])

        if not (
            np.all(np.isfinite(referencePosition))
            and np.isfinite(referenceYaw)
        ):

            raise ValueError("Invalid reference vehicle pose.")

        # --------------------------------------------------
        # 7. COMMIT THE NEW TRAJECTORY
        # --------------------------------------------------

        captured = getattr(newData, "captureTime", None)
        if captured is None:
            captured = time.perf_counter()
        if not np.isfinite(captured) or time.perf_counter() - captured > MAX_PATH_AGE:
            raise ValueError("Frame expired during processing.")

        lane = getattr(newData, "lane", None)
        check = self._checkLaneUpdate(lane, referencePosition, referenceYaw, captured,
                                      cumulativeDistances[-1], startSpeed)
        if check != "accepted":
            # Preserve the original timestamp. Rejected frames must never
            # extend the validity of the last usable path.
            self.frameCheck = check
            return False

        # Only install this path if it is still the newest
        # trajectory. This prevents an older path from
        # replacing a newer one after processing.

        with self.trajectoryLock:

            if self.trajectoryVersion != newVersion:
                return False

            self.interpolatedPath = finalPath
            self.pathPositions = positions

            self.curvature = curvature
            self.forwardVelProfile = velocityProfile
            self.cumulativeDistances = cumulativeDistances

            self.referencePosition = referencePosition
            self.referenceYaw = referenceYaw

            self.carSpeed = startSpeed
            self.pathTime = float(captured)
            self.activeLane = lane
            self.frameCheck = check
            if lane is not None:
                # Positive offset means the lane center is to the right.
                self.laneOffset = (lane.center[START_POINT[1]] - START_POINT[0]) * METERS_PER_PIXEL
                self.laneWidth = lane.width_m
                self.fitError = lane.fit_error_m
            else:
                self.laneOffset = self.laneWidth = self.fitError = float("nan")

            # Reset tracking for the new path.
            self.trajectoryProgress = 0

            self.carOccPos = np.asarray(
                START_POINT,
                dtype=float
            )

            self.carOccAngle = 0.0

            self.activeVersion = newVersion

        return True

    # --------------------------------------------------
    # CONTROLLER OUTPUT
    # --------------------------------------------------

    def _calculateControllerOutput(self, currentCarData, dt):

        """
        Calculate steering and velocity targets using the
        currently active trajectory.
        """

        if self.pathPositions is None:
            return

        if self.forwardVelProfile is None:
            return

        # --------------------------------------------------
        # 1. GET CURRENT VEHICLE POSE
        # --------------------------------------------------

        currentCarPos = np.asarray(
            currentCarData.carPos[:2],
            dtype=float
        )

        currentCarYaw = float(
            currentCarData.carRot[2]
        )

        currentCarVel = currentCarData.carVel

        if not (
            np.all(np.isfinite(currentCarPos))
            and np.isfinite(currentCarYaw)
        ):

            raise ValueError("Invalid current vehicle pose.")

        # --------------------------------------------------
        # 2. TRANSFORM GLOBAL POSITION INTO GRID COORDINATES
        # --------------------------------------------------

        deltaPosition = (
            currentCarPos - self.referencePosition
        )

        deltaYaw = self.wrap_angle(
            currentCarYaw - self.referenceYaw
        )

        pixelsPerMeter = 1.0 / METERS_PER_PIXEL

        self.carOccPos, self.carOccAngle = (
            self.transformToOccupancyGrid(
                deltaPosition[0],
                deltaPosition[1],
                deltaYaw,
                pixelsPerMeter,
                START_POINT,
                self.referenceYaw
            )
        )

        # --------------------------------------------------
        # 3. CALCULATE CURRENT LONGITUDINAL VELOCITY
        # --------------------------------------------------

        currentVelocity = self.calculateLongitudinalVelocity(
            currentCarVel,
            currentCarYaw
        )

        # --------------------------------------------------
        # 4. Locate the car on this short forward-only path, even after a
        # delayed update. Interpolate the lookahead between samples.
        age = time.perf_counter() - self.pathTime
        i, _, _ = self.find_closest_point(
            self.pathPositions, self.carOccPos, self.trajectoryProgress,
            searchAhead=len(self.pathPositions)
        )
        self.trajectoryProgress = i
        distances = self.cumulativeDistances
        remaining = distances[-1] - distances[i]
        lookahead = self.calculateLookaheadDistance(currentVelocity)
        status = "tracking"
        if age > MAX_PATH_AGE:
            status = "stale_frame"
        elif remaining < max(MIN_REMAINING_PATH, 0.60 * lookahead):
            status = "short_path"

        target = np.zeros(2)
        if status == "tracking":
            s = min(distances[i] + lookahead, distances[-1])
            point = np.array([np.interp(s, distances, coord) for coord in self.pathPositions.T])
            target = METERS_PER_PIXEL * self.gridPointToVehicleCoordinates(
                point, self.carOccPos, self.carOccAngle)
            if target[0] < 0.5 * lookahead:
                status = "target_too_close"

        if status == "tracking":
            steering, curvature = self.calculatePurePursuit(target)
            velocity, acceleration = self.getVelocityTargets(
                self.forwardVelProfile, distances, i)
            controls = self.pidController.update(
                steering, velocity, currentVelocity, dt,
                feedforwardAcceleration=acceleration)
            if velocity < MAX_VELOCITY - 0.01:
                status = "profile"
        else:
            # No extrapolation from a stale plan. Stop accelerating and
            # unwind smoothly instead of holding the last turn indefinitely.
            self.pidController.reset()
            steering = curvature = velocity = 0.0
            controls = {"steering": 0.0, "throttle": 0.0, "brake": 0.35}

        controls["steering"] = self._limitSteering(controls["steering"], currentVelocity, dt)
        self.commandSender.send(controls)
        with self.outputLock:
            self.targetSteering = float(steering)
            self.targetVelocity = float(velocity)
            self.currentVelocity = float(currentVelocity)
            self.currentCurvature = float(curvature)
        self._log(currentCarPos, currentCarYaw, currentVelocity, age, i, remaining,
                  target, controls, velocity, status, dt, np.hypot(*currentCarVel[:2]))

    def _limitSteering(self, steering, speed, dt):
        # Convert a lateral-acceleration bound to normalized steering.
        limit = min(1.0, np.arctan(WHEELBASE * MAX_STEER_LAT_ACCEL /
                                  max(speed**2, 1.0)) / MAX_STEERING_ANGLE)
        requested = np.clip(steering, -limit, limit)
        change = (requested - self.lastSteering) * dt / (STEER_FILTER_TIME + dt)
        maxChange = MAX_STEER_RATE * dt
        self.lastSteering = float(np.clip(
            self.lastSteering + np.clip(change, -maxChange, maxChange), -limit, limit))
        return self.lastSteering

    def _log(self, position, yaw, speed, pathAge, index, remaining, target,
             controls, profile_speed, status, dt, ground_speed):
        if not self.logEnabled:
            return
        try:
            if self.logFile is None:
                os.makedirs("debug", exist_ok=True)
                self.logFile = open("debug/drive_log.csv", "w", buffering=1)
                self.logFile.write(
                    "t,x,y,yaw,speed,path_age,index,remaining_m,"
                    "target_fwd,target_left,steering,throttle,brake,"
                    "speed_kmh,target_kmh,status,curvature_per_m,dt_s,"
                    "lane_center_right_m,lane_width_m,fit_error_m,ground_kmh,"
                    "frame_forward_m,frame_left_m,frame_id,frame_check\n")
            self.logFile.write(
                f"{time.perf_counter():.3f},{position[0]:.3f},{position[1]:.3f},"
                f"{yaw:.4f},{speed:.2f},{pathAge:.3f},{index},{remaining:.2f},"
                f"{target[0]:.2f},{target[1]:.2f},{controls['steering']:.5f},"
                f"{controls['throttle']:.3f},{controls['brake']:.3f},"
                f"{speed*3.6:.2f},{profile_speed*3.6:.2f},{status},"
                f"{self.curvature[index]:.6f},{dt:.5f},"
                f"{self.laneOffset:.3f},{self.laneWidth:.3f},{self.fitError:.3f},"
                f"{3.6*ground_speed:.2f},"
                f"{(START_POINT[1]-self.carOccPos[1])*METERS_PER_PIXEL:.3f},"
                f"{(START_POINT[0]-self.carOccPos[0])*METERS_PER_PIXEL:.3f},"
                f"{self.activeVersion},{self.frameCheck}\n")
        except OSError as error:
            print("Drive logging disabled:", error)
            self.logEnabled = False

    def _setSafeOutputs(self):
        self.lastSteering = 0.0
        self.pidController.reset()
        with self.outputLock:
            self.targetSteering = 0.0
            self.targetVelocity = 0.0
            self.currentVelocity = 0.0
            self.currentCurvature = 0.0
        self.commandSender.sendSafeStop()

    def getControllerOutput(self):

        """
        Safely retrieve the most recent controller outputs.
        """

        with self.outputLock:

            return {
                "targetSteering": self.targetSteering,
                "targetVelocity": self.targetVelocity,
                "currentVelocity": self.currentVelocity,
                "currentCurvature": self.currentCurvature
            }

    def _clearActiveTrajectory(self, newVersion):

        """Discard the old trajectory before switching paths."""

        self.interpolatedPath = None
        self.pathPositions = None

        self.cumulativeDistances = None
        self.curvature = None
        self.forwardVelProfile = None

        self.referencePosition = None
        self.referenceYaw = None

        self.trajectoryProgress = 0

        self.carOccPos = np.asarray(
            START_POINT,
            dtype=float
        )

        self.carOccAngle = 0.0

        self.activeVersion = newVersion
        self.activeLane = None
        self.frameCheck = "no_path"

    def _controllerLoop(self):
        """Time every control tick independently of vision updates."""
        lastControlTime = time.perf_counter() - self.updateInterval
        lastAttemptedVersion = -1
        lastError = None
        try:
            while self.running and not self.stopEvent.is_set():
                newData, version = self._getLatestTrajectory()
                if version != lastAttemptedVersion:
                    lastAttemptedVersion = version
                    if newData is None:
                        self._clearActiveTrajectory(version)
                    else:
                        try:
                            self._buildTrajectory(newData, version)
                        except Exception as error:
                            # A missed frame can use the previous path only
                            # until its original capture deadline.
                            if str(error) != lastError:
                                print("DriveController trajectory error:", error)
                                lastError = str(error)

                now = time.perf_counter()
                dt = min(0.1, max(1e-4, now - lastControlTime))
                lastControlTime = now
                current = get_car_data()
                try:
                    if self.pathPositions is None or current is None:
                        self._setSafeOutputs()
                    else:
                        self._calculateControllerOutput(current, dt)
                        lastError = None
                except Exception as error:
                    if str(error) != lastError:
                        print("DriveController update error:", error)
                        lastError = str(error)
                    self._setSafeOutputs()

                # Schedule from the actual tick. A Windows capture stall
                # should not trigger a second command 0.5 ms later.
                remaining = self.updateInterval - (time.perf_counter() - lastControlTime)
                if remaining > 0:
                    self.stopEvent.wait(remaining)
        finally:
            self.running = False
            self._setSafeOutputs()
