import socket
import math

from constants import (
    MAX_STEERING_ANGLE,
    MAX_LONG_ACCEL,
    MAX_LONG_DECEL
)


class PID:

    def __init__(
        self,
        kp,
        ki,
        kd,
        outputMin,
        outputMax,
        integralLimit=5.0,
        derivativeFilter=0.08
    ):

        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.outputMin = outputMin
        self.outputMax = outputMax

        self.integralLimit = integralLimit
        self.derivativeFilter = derivativeFilter

        self.integral = 0.0
        self.previousMeasurement = None
        self.filteredDerivative = 0.0

        self.output = 0.0

    @staticmethod
    def clip(value, minimum, maximum):

        return max(
            minimum,
            min(value, maximum)
        )

    def reset(self):

        self.integral = 0.0
        self.previousMeasurement = None
        self.filteredDerivative = 0.0
        self.output = 0.0

    def update(self, target, measurement, dt):
        #print("TARGET: ", target, "    MEASUREMENT: ", measurement, "      DT: ", dt)
        if dt <= 0.0:
            return self.output

        error = target - measurement

        # --------------------------------------------------
        # 1. CALCULATE DERIVATIVE
        # --------------------------------------------------

        # Differentiate the measurement rather than the error.
        # This avoids a derivative kick when the target changes.

        if self.previousMeasurement is None:

            derivative = 0.0

        else:

            derivative = (
                measurement - self.previousMeasurement
            ) / dt

        self.previousMeasurement = measurement

        # Apply a low-pass filter to reduce measurement noise.

        if self.derivativeFilter > 0.0:

            alpha = dt / (
                self.derivativeFilter + dt
            )

            self.filteredDerivative += (
                alpha * (
                    derivative - self.filteredDerivative
                )
            )

        else:

            self.filteredDerivative = derivative

        # --------------------------------------------------
        # 2. CALCULATE CANDIDATE INTEGRAL
        # --------------------------------------------------

        candidateIntegral = self.clip(
            self.integral + error * dt,
            -self.integralLimit,
            self.integralLimit
        )

        # --------------------------------------------------
        # 3. CALCULATE PID OUTPUT
        # --------------------------------------------------

        candidateOutput = (
            self.kp * error
            + self.ki * candidateIntegral
            - self.kd * self.filteredDerivative
        )

        # --------------------------------------------------
        # 4. ANTI-WINDUP
        # --------------------------------------------------

        # Only integrate when the controller is not saturated,
        # or when the error is helping it leave saturation.

        saturatedHigh = candidateOutput > self.outputMax
        saturatedLow = candidateOutput < self.outputMin

        if (
            not saturatedHigh and not saturatedLow
            or saturatedHigh and error < 0.0
            or saturatedLow and error > 0.0
        ):

            self.integral = candidateIntegral

        # Recalculate with the accepted integral value.

        self.output = self.clip(
            self.kp * error
            + self.ki * self.integral
            - self.kd * self.filteredDerivative,
            self.outputMin,
            self.outputMax
        )

        return self.output


class PIDController:

    def __init__(
        self,
        speedKp=1.0,
        speedKi=0.0,
        speedKd=0.0,
        steeringSign=-1.0,
        steeringCommandGain=0.5
    ):

        # --------------------------------------------------
        # LONGITUDINAL PID
        # --------------------------------------------------

        self.speedPID = PID(
            kp=speedKp,
            ki=speedKi,
            kd=speedKd,
            outputMin=-MAX_LONG_DECEL,
            outputMax=MAX_LONG_ACCEL
        )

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

    def update(
        self,
        targetSteering,
        targetVelocity,
        currentVelocity,
        dt
    ):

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
        # 2. LONGITUDINAL PID
        # --------------------------------------------------

        # PID output represents desired acceleration in m/s^2.

        acceleration = self.speedPID.update(
            targetVelocity,
            currentVelocity,
            dt
        )

        # --------------------------------------------------
        # 3. CONVERT ACCELERATION INTO THROTTLE AND BRAKE
        # --------------------------------------------------

        if acceleration >= 0.0:

            throttle = acceleration / MAX_LONG_ACCEL
            brake = 0.0

        else:

            throttle = 0.0
            brake = -acceleration / MAX_LONG_DECEL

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

    def reset(self):

        self.speedPID.reset()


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

        print("STEERING: ", steering, "   THROTTLE: ", throttle, "    BRAKE: ", brake)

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
