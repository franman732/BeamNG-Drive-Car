import socket
import math

from constants import (
    MAX_STEERING_ANGLE,
    MAX_LONG_ACCEL,
    MAX_LONG_DECEL,
    STEERING_GAIN,
    STEERING_SIGN
)
from create_velocity_profiles import PLAN_ACCEL, PLAN_DECEL


class PIDController:

    def __init__(
        self,
        speedKp=0.8,
        steeringSign=STEERING_SIGN,
        steeringCommandGain=STEERING_GAIN,
        speedErrorDeadband=0.05,
        accelerationDeadband=0.05,
        accelerationFilterTime=0.10,
        brakingFilterTime=0.04
    ):

        # --------------------------------------------------
        # LONGITUDINAL FEEDFORWARD + FEEDBACK CONFIGURATION
        # --------------------------------------------------

        if speedKp < 0.0:
            raise ValueError("Speed feedback gain cannot be negative.")

        if speedErrorDeadband < 0.0:
            raise ValueError("Speed error deadband cannot be negative.")

        if accelerationDeadband < 0.0:
            raise ValueError("Acceleration deadband cannot be negative.")

        if accelerationFilterTime < 0.0:
            raise ValueError("Acceleration filter time cannot be negative.")

        if brakingFilterTime < 0.0:
            raise ValueError("Braking filter time cannot be negative.")

        if MAX_LONG_ACCEL <= 0.0 or MAX_LONG_DECEL <= 0.0:
            raise ValueError("Acceleration and deceleration limits must be positive.")

        self.speedKp = speedKp
        self.dragCompensation = 0.0

        self.speedErrorDeadband = speedErrorDeadband
        self.accelerationDeadband = accelerationDeadband

        self.accelerationFilterTime = accelerationFilterTime
        self.brakingFilterTime = brakingFilterTime

        # Previous filtered acceleration command.

        self.filteredAcceleration = 0.0

        # Final acceleration command sent to the actuators.

        self.accelerationCommand = 0.0

        # --------------------------------------------------
        # STEERING INPUT CONFIGURATION
        # --------------------------------------------------

        if MAX_STEERING_ANGLE <= 0.0:
            raise ValueError("Steering angle scale must be positive.")

        if steeringSign not in (-1.0, 1.0):
            raise ValueError("Steering sign must be either -1 or 1.")

        self.steeringCommandGain = steeringCommandGain
        self.steeringAngleAtFullInput = MAX_STEERING_ANGLE
        self.steeringSign = steeringSign

    @staticmethod
    def clip(value, minimum, maximum):

        return max(
            minimum,
            min(value, maximum)
        )

    # --------------------------------------------------
    # ACCELERATION COMMAND FILTER
    # --------------------------------------------------

    def _filterAcceleration(self, requestedAcceleration, dt):

        if dt <= 0.0:
            return self.filteredAcceleration

        # Respond more quickly when reducing acceleration.
        # This makes transitions toward braking faster than
        # transitions toward increased throttle.

        if requestedAcceleration < self.filteredAcceleration:

            filterTime = self.brakingFilterTime

        else:

            filterTime = self.accelerationFilterTime

        if filterTime > 0.0:

            alpha = dt / (filterTime + dt)

        else:

            alpha = 1.0

        self.filteredAcceleration += (
            alpha * (
                requestedAcceleration - self.filteredAcceleration
            )
        )

        return self.filteredAcceleration

    # --------------------------------------------------
    # MAIN CONTROLLER
    # --------------------------------------------------

    def update(
        self,
        targetSteering,
        targetVelocity,
        currentVelocity,
        dt,
        feedforwardAcceleration=0.0
    ):

        values = (
            targetSteering,
            targetVelocity,
            currentVelocity,
            dt,
            feedforwardAcceleration
        )

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Controller received a non-finite input.")

        if dt < 0.0:
            raise ValueError("Controller timestep cannot be negative.")

        # --------------------------------------------------
        # 1. STEERING
        # --------------------------------------------------

        # Convert the desired wheel angle in radians into
        # BeamNG's normalized steering input.

        steering = (
            targetSteering
            / self.steeringAngleAtFullInput
        )

        steering *= self.steeringSign
        steering *= self.steeringCommandGain

        steering = self.clip(
            steering,
            -1.0,
            1.0
        )

        # --------------------------------------------------
        # 2. VELOCITY FEEDBACK
        # --------------------------------------------------

        speedError = (
            targetVelocity - currentVelocity
        )

        # Ignore small velocity errors caused by measurement
        # noise or tiny differences around the target speed.

        if abs(speedError) <= self.speedErrorDeadband:

            feedbackAcceleration = 0.0

        else:

            feedbackAcceleration = (
                self.speedKp * speedError
            )

        # --------------------------------------------------
        # 3. FEEDFORWARD + FEEDBACK
        # --------------------------------------------------

        # Slowly compensate for drag near cruise. Avoid integrating while
        # accelerating from rest or slowing for a bend.
        if speedError < -0.3 or targetVelocity < 1.0:
            self.dragCompensation = 0.0
        elif abs(speedError) < 1.0:
            self.dragCompensation = self.clip(
                self.dragCompensation + 0.35 * speedError * dt, 0.0, 1.0
            )

        # The profile is a speed ceiling. A falling ceiling should only
        # request braking when the vehicle is near that ceiling.
        if feedforwardAcceleration < 0:
            feedforwardAcceleration *= self.clip(1.0 - speedError / 1.5, 0.0, 1.0)
        elif feedforwardAcceleration > 0:
            feedforwardAcceleration *= self.clip(speedError / 1.5, 0.0, 1.0)
        requestedAcceleration = self.clip(
            feedbackAcceleration + feedforwardAcceleration + self.dragCompensation,
            -min(MAX_LONG_DECEL, PLAN_DECEL),
            min(MAX_LONG_ACCEL, PLAN_ACCEL)
        )

        # --------------------------------------------------
        # 4. FILTER ACCELERATION COMMAND
        # --------------------------------------------------

        acceleration = self._filterAcceleration(
            requestedAcceleration,
            dt
        )

        # Remove very small acceleration commands. This
        # provides a neutral region between throttle and brake.

        if abs(acceleration) < self.accelerationDeadband:

            acceleration = 0.0

        self.accelerationCommand = acceleration

        # --------------------------------------------------
        # 5. CONVERT ACCELERATION INTO THROTTLE AND BRAKE
        # --------------------------------------------------

        # Positive acceleration produces throttle.
        # Negative acceleration produces braking.
        # The two commands are mutually exclusive.

        if acceleration > 0.0:

            throttle = acceleration / MAX_LONG_ACCEL
            brake = 0.0

        elif acceleration < 0.0:

            throttle = 0.0
            brake = -acceleration / MAX_LONG_DECEL

        else:

            throttle = 0.0
            brake = 0.0

        throttle = self.clip(
            throttle,
            0.0,
            1.0
        )

        brake = self.clip(
            brake,
            0.0,
            1.0
        )

        return {
            "steering": steering,
            "throttle": throttle,
            "brake": brake
        }

    # --------------------------------------------------
    # RESET
    # --------------------------------------------------

    def reset(self):

        self.dragCompensation = 0.0

        self.filteredAcceleration = 0.0
        self.accelerationCommand = 0.0


class BeamNGCommandSender:

    def __init__(
        self,
        host="127.0.0.1",
        port=4445
    ):

        self.address = (host, port)

        self.socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

    def send(self, controls):

        steering = controls["steering"]
        throttle = controls["throttle"]
        brake = controls["brake"]

        # Keep every command within BeamNG's input ranges.

        steering = max(-1.0, min(steering, 1.0))
        throttle = max(0.0, min(throttle, 1.0))
        brake = max(0.0, min(brake, 1.0))

        # Simple ASCII packet so Lua can parse it easily.

        packet = (
            f"CMD1,{steering:.6f},"
            f"{throttle:.6f},{brake:.6f}"
        )

        self.socket.sendto(
            packet.encode("ascii"),
            self.address
        )

    def sendSafeStop(self):

        self.send({
            "steering": 0.0,
            "throttle": 0.0,
            "brake": 1.0
        })

    def sendNeutral(self):

        self.send({
            "steering": 0.0,
            "throttle": 0.0,
            "brake": 0.0
        })

    def close(self):

        self.socket.close()
