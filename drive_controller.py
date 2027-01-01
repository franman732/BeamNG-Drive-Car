from get_data import get_car_data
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
    MAX_LONG_ACCEL
    )
from pid_controller import PIDController, BeamNGCommandSender

import numpy as np
import os
import threading
import time


# --------------------------------------------------
# DRIVE CONTROLLER CONFIGURATION
# --------------------------------------------------

LOOKAHEAD_DIST = 1.2
LOOKAHEAD_GAIN = 0.35

MIN_LOOKAHEAD = 1.5
MAX_LOOKAHEAD = 6.0

MIN_REMAINING_PATH = 2.0     # [m] below this, stop steering at the path end
MAX_PATH_AGE = 1.0           # [s] older than this, the path is stale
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
        self.lastSteering = 0.0
        self.logFile = None

        # PID controller and BeamNG communication
        self.pidController = PIDController(
            speedKp=0.5,
            steeringSign=-1.0,
            steeringCommandGain=0.3,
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
        print("DRIVECONTROLLER!")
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

        # Convert global displacement into the original
        # vehicle's forward and left coordinate directions.

        c = np.cos(referenceYaw)
        s = np.sin(referenceYaw)

        forwardDisplacement = (
            deltaX * s - deltaY * c
        )

        leftDisplacement = (
            deltaX * c + deltaY * s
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

        # Positive BeamNG yaw corresponds to a left turn.
        # Positive image rotation corresponds to a right turn.

        gridAngle = -deltaAngle

        gridAngle = DriveController.wrap_angle(gridAngle)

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

        velocityX = globalVelocity[0]
        velocityY = globalVelocity[1]

        # BeamNG vehicle forward direction:
        # [sin(yaw), -cos(yaw)]

        longitudinalVelocity = (
            velocityX * np.sin(currentHeading)
            - velocityY * np.cos(currentHeading)
        )

        return longitudinalVelocity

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

        # Calculate the desired acceleration between the
        # current path sample and the next path sample.

        nextIndex = closestIndex + 1

        if nextIndex >= len(velocityProfile):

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

        maxCurvature = np.tan(MAX_STEERING_ANGLE) / WHEELBASE
        print("MAX ALLOWED CURVATURE:", maxCurvature)

        print("FIRST 20 PATH CURVATURES:")
        print(np.round(curvature[:20], 3))

        print(
            "MAX INITIAL PATH CURVATURE:",
            np.max(np.abs(curvature[:20]))
        )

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

        # The endpoint is the end of the current planning
        # horizon, not necessarily a location where the car
        # should stop.

        #print("FINAL PATH: ", finalPath, "      curavture:", curvature, "    startSpeed: ", startSpeed)

        velocityProfile = build_linear_velocity_profile(
            finalPath,
            curvature,
            startSpeed,
            MAX_VELOCITY
        )
        print("VELOCITY PROFIEL: ", velocityProfile)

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
            self.pathTime = time.perf_counter()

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
        # 4. FIND CLOSEST POINT ON THE PATH
        # --------------------------------------------------

        closestIndex, closestPoint, closestDistance = (
            self.find_closest_point(
                self.pathPositions,
                self.carOccPos,
                self.trajectoryProgress,
                # A new path arrives late, so the car may already be well along
                # it: search all of it the first time, then only just ahead.
                searchAhead=(
                    len(self.pathPositions)
                    if self.trajectoryProgress == 0 else 30
                )
            )
        )

        self.trajectoryProgress = closestIndex

        # --------------------------------------------------
        # 5. FIND LOOKAHEAD TARGET
        # --------------------------------------------------

        lookaheadDistance = self.calculateLookaheadDistance(
            currentVelocity
        )

        targetDistance = (
            self.cumulativeDistances[closestIndex]
            + lookaheadDistance
        )

        targetIndex = int(np.searchsorted(
            self.cumulativeDistances,
            targetDistance,
            side="left"
        ))

        targetIndex = min(
            targetIndex,
            len(self.pathPositions) - 1
        )

        targetPoint = self.pathPositions[targetIndex]

        # Past the end, carry on straight, so the target never bunches up
        # under the car and blows up the steering angle.
        overshoot = targetDistance - self.cumulativeDistances[-1]

        if overshoot > 0.0:
            direction = self.pathPositions[-1] - self.pathPositions[-8:][0]
            direction = direction / max(np.linalg.norm(direction), 1e-9)
            targetPoint = targetPoint + direction * overshoot / METERS_PER_PIXEL

        remaining = (
            self.cumulativeDistances[-1]
            - self.cumulativeDistances[closestIndex]
        )
        pathAge = time.perf_counter() - self.pathTime

        # --------------------------------------------------
        # 6. PURE PURSUIT STEERING
        # --------------------------------------------------

        targetLocalPixels = self.gridPointToVehicleCoordinates(
            targetPoint,
            self.carOccPos,
            self.carOccAngle
        )

        # Pure Pursuit requires meters, not pixels.

        targetLocalMeters = (
            targetLocalPixels * METERS_PER_PIXEL
        )

        #print(np.round(self.pathPositions[:25], 3))

        targetSteering, currentCurvature = (
            self.calculatePurePursuit(
                targetLocalMeters
            )
        )

        
        # --------------------------------------------------
        # 7. VELOCITY TARGET + FEEDFORWARD ACCELERATION
        # --------------------------------------------------

        targetVelocity, feedforwardAcceleration = (
            self.getVelocityTargets(
                self.forwardVelProfile,
                self.cumulativeDistances,
                closestIndex
            )
        )

        # --------------------------------------------------
        # 8. FEEDFORWARD + FEEDBACK CONTROLLER
        # --------------------------------------------------

        controls = self.pidController.update(
            targetSteering,
            targetVelocity,
            currentVelocity,
            dt,
            feedforwardAcceleration=feedforwardAcceleration
        )

        # Nothing trustworthy left to follow: hold the wheel and brake gently.
        # Never aim at the last point, which is beside or behind the car.
        if remaining < MIN_REMAINING_PATH or pathAge > MAX_PATH_AGE:
            controls = {
                "steering": self.lastSteering,
                "throttle": 0.0,
                "brake": 0.3
            }

        controls["steering"] = self._limitSteering(
            controls["steering"], currentVelocity, dt
        )

        self._log(
            currentCarPos, currentCarYaw, currentVelocity, pathAge,
            closestIndex, remaining, targetLocalMeters, controls
        )

        with self.outputLock:
            self.targetSteering = float(targetSteering)
            self.targetVelocity = float(targetVelocity)
            self.currentVelocity = float(currentVelocity)
            self.currentCurvature = float(currentCurvature)

        """print(
            f"PATH INDEX: {closestIndex} | "
            f"CURRENT VELOCITY: {currentVelocity:.3f} | "
            f"TARGET VELOCITY: {targetVelocity:.3f} | "
            f"ERROR: {targetVelocity - currentVelocity:.3f} | "
            f"FEEDFORWARD: {feedforwardAcceleration:.3f} | "
            f"ACCEL COMMAND: {self.pidController.accelerationCommand:.3f} | "
            f"THROTTLE: {controls['throttle']:.3f} | "
            f"BRAKE: {controls['brake']:.3f}"
        )"""

        # Send commands directly to BeamNG.

        self.commandSender.send(controls)

    def _limitSteering(self, steering, speed, dt):
        """Cap steering by speed, then cap how fast it can change."""

        speed = max(abs(speed), 1.0)
        limit = (
            np.arctan(WHEELBASE * MAX_STEER_LAT_ACCEL / speed ** 2)
            / MAX_STEERING_ANGLE
        )
        steering = np.clip(steering, -limit, limit)

        maxChange = MAX_STEER_RATE * dt
        steering = np.clip(
            steering,
            self.lastSteering - maxChange,
            self.lastSteering + maxChange
        )

        self.lastSteering = float(steering)
        return self.lastSteering

    def _log(self, position, yaw, speed, pathAge, index, remaining,
             target, controls):

        if self.logFile is None:
            os.makedirs("debug", exist_ok=True)
            self.logFile = open("debug/drive_log.csv", "w", buffering=1)
            self.logFile.write(
                "t,x,y,yaw,speed,path_age,index,remaining_m,"
                "target_fwd,target_left,steering,throttle,brake\n"
            )

        self.logFile.write(
            f"{time.perf_counter():.3f},{position[0]:.3f},{position[1]:.3f},"
            f"{yaw:.4f},{speed:.2f},{pathAge:.3f},{index},{remaining:.2f},"
            f"{target[0]:.2f},{target[1]:.2f},{controls['steering']:.4f},"
            f"{controls['throttle']:.2f},{controls['brake']:.2f}\n"
        )

    def _setSafeOutputs(self):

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

        self._setSafeOutputs()

    # --------------------------------------------------
    # MAIN CONTROLLER LOOP
    # --------------------------------------------------

    def _controllerLoop(self):

        """Persistent controller thread running at the configured rate."""

        nextUpdate = time.perf_counter()
        lastControlTime = time.perf_counter()
        lastAttemptedVersion = -1

        # Tracks whether the controller has already sent a safe-stop command.
        # This prevents repeatedly sending identical stop commands every frame.
        safeStopActive = False

        while self.running and not self.stopEvent.is_set():

            # Schedule the next update.
            nextUpdate += self.updateInterval

            # --------------------------------------------------
            # 1. CHECK FOR NEW TRAJECTORY DATA
            # --------------------------------------------------

            newData, newVersion = self._getLatestTrajectory()

            if (
                newVersion != self.activeVersion
                and newVersion != lastAttemptedVersion
            ):

                lastAttemptedVersion = newVersion

                if newData is None:

                    # No replacement trajectory exists.
                    # Clear the active trajectory and stop safely.

                    self._clearActiveTrajectory(newVersion)
                    safeStopActive = True

                else:

                    try:

                        # Build and install the new trajectory without
                        # discarding the currently active trajectory first.

                        self._buildTrajectory(
                            newData,
                            newVersion
                        )

                    except Exception as error:

                        print(
                            "DriveController trajectory error:",
                            error
                        )

                        # Keep the previous valid trajectory.
                        # Do not issue an emergency stop just because
                        # a replacement trajectory failed to build.

                    lastControlTime = time.perf_counter()

            # --------------------------------------------------
            # 2. UPDATE DRIVE CONTROLLER
            # --------------------------------------------------

            if self.pathPositions is not None:

                try:

                    currentCarData = get_car_data()

                    if currentCarData is not None:

                        currentTime = time.perf_counter()
                        dt = currentTime - lastControlTime
                        lastControlTime = currentTime

                        dt = max(dt, 1e-4)
                        dt = min(dt, 0.1)

                        self._calculateControllerOutput(
                            currentCarData,
                            dt
                        )

                        # A valid driving command was sent.
                        safeStopActive = False

                    else:

                        # Send a safe-stop command only when entering
                        # the safe-stop state.

                        if not safeStopActive:
                            self._setSafeOutputs()
                            safeStopActive = True

                except Exception as error:

                    print(
                        "DriveController update error:",
                        error
                    )

                    # Send a safe-stop command only once until
                    # normal controller operation resumes.

                    if not safeStopActive:
                        self._setSafeOutputs()
                        safeStopActive = True

            else:

                # No active trajectory.
                # Avoid sending the same stop command every iteration.

                if not safeStopActive:
                    self._setSafeOutputs()
                    safeStopActive = True

            # --------------------------------------------------
            # 3. CONTROL LOOP TIMING
            # --------------------------------------------------

            remaining = (
                nextUpdate - time.perf_counter()
            )

            if remaining > 0:

                self.stopEvent.wait(remaining)

            else:

                # Processing took longer than the update interval.
                # Reset the deadline instead of executing catch-up frames.

                nextUpdate = time.perf_counter()

        self.running = False
        self._setSafeOutputs()
