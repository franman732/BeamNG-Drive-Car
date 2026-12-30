from take_screenshot import take_screenshot, process_image
from get_data import get_car_data

import numpy as np
import threading
import time
import pprint


class PhotoController:

    def __init__(
        self,
        driveController,
        updateRate=20,
        failSafeOnError=True
    ):

        if updateRate <= 0:
            raise ValueError("Update rate must be greater than zero.")

        # --------------------------------------------------
        # CONTROLLER CONFIGURATION
        # --------------------------------------------------

        self.driveController = driveController

        self.updateRate = updateRate
        self.updateInterval = 1.0 / updateRate

        self.failSafeOnError = failSafeOnError

        # --------------------------------------------------
        # THREAD MANAGEMENT
        # --------------------------------------------------

        self.running = False
        self.thread = None
        self.stopEvent = threading.Event()

        # --------------------------------------------------
        # PERFORMANCE INFORMATION
        # --------------------------------------------------

        self.metricsLock = threading.Lock()

        self.framesAttempted = 0
        self.framesCaptured = 0
        self.framesPublished = 0
        self.failedFrames = 0

        self.actualFPS = 0.0
        self.lastProcessingTime = 0.0

        self.lastFrameStart = None
        self.lastError = None

    # --------------------------------------------------
    # PUBLIC FUNCTIONS
    # --------------------------------------------------

    def start(self):
        print("PHOTOCONTROLLER!")
        """Start the persistent photo-processing thread."""

        if self.thread is not None and self.thread.is_alive():
            return

        self.stopEvent.clear()
        self.running = True

        self.thread = threading.Thread(
            target=self._controllerLoop,
            daemon=True,
            name="PhotoController"
        )

        self.thread.start()

    def stop(self):

        """Stop the photo-processing thread."""

        self.running = False
        self.stopEvent.set()

        if self.thread is not None:

            if self.thread is not threading.current_thread():
                self.thread.join()

        self.thread = None

        # Stop the old trajectory from remaining active.
        self.driveController.updateTrajectory(None)

    def getStats(self):

        """Return the latest photo-thread performance information."""

        with self.metricsLock:

            return {
                "framesAttempted": self.framesAttempted,
                "framesCaptured": self.framesCaptured,
                "framesPublished": self.framesPublished,
                "failedFrames": self.failedFrames,
                "actualFPS": self.actualFPS,
                "lastProcessingTime": self.lastProcessingTime,
                "lastError": self.lastError
            }

    # --------------------------------------------------
    # IMAGE AND TRAJECTORY PROCESSING
    # --------------------------------------------------

    def _captureAndPublish(self):

        """
        Capture one frame, obtain matching vehicle telemetry,
        process the image, build a trajectory, and publish it.
        """

        # --------------------------------------------------
        # 1. CAPTURE SCREENSHOT
        # --------------------------------------------------

        rawImage = take_screenshot()

        if rawImage is None:
            raise ValueError("Screenshot capture failed.")

        with self.metricsLock:
            self.framesCaptured += 1

        # --------------------------------------------------
        # 2. CAPTURE VEHICLE TELEMETRY
        # --------------------------------------------------

        # Capture telemetry immediately after the screenshot,
        # before performing image processing.

        carData = get_car_data()

        if carData is None:
            raise ValueError("Vehicle telemetry is unavailable.")

        carVelocity = np.asarray(
            carData.carVel,
            dtype=float
        ).copy()

        if (
            carVelocity.ndim != 1
            or len(carVelocity) < 2
            or not np.all(np.isfinite(carVelocity))
        ):
            raise ValueError("Vehicle velocity data is invalid.")

        carValues = (
            float(carData.carPos[0]),
            float(carData.carPos[1]),
            float(carData.carRot[2]),
            carVelocity
        )

        # --------------------------------------------------
        # 3. PROCESS IMAGE
        # --------------------------------------------------

        processedImage = process_image(rawImage)

        if (
            processedImage is None
            or processedImage.ndim != 2
        ):
            raise ValueError("Image processing produced an invalid image.")

        # --------------------------------------------------
        # 4. CREATE A NEW OCCUPANCY GRID OBJECT
        # --------------------------------------------------

        # Import locally because newIPW imports START_POINT
        # from main.py. This avoids importing it prematurely
        # while main.py may still be initializing.
        from newIPW import occupancyGrid

        newData = occupancyGrid()

        # --------------------------------------------------
        # 5. BUILD COMPLETE TRAJECTORY DATA
        # --------------------------------------------------

        newData.updateData(
            processedImage,
            carValues
        )

        if newData.path is None:
            raise ValueError("No interpolated path was generated.")

        # --------------------------------------------------
        # 6. PUBLISH TO DRIVE CONTROLLER
        # --------------------------------------------------

        # The object is complete and will not be modified again.
        # DriveController can safely retain it while processing
        # its path on its own thread.

        #print("JUST TESTINGQ:")
        self.driveController.updateTrajectory(newData)
        #print("CAR VALUES: ", newData.carValues)

        with self.metricsLock:
            self.framesPublished += 1
            self.lastError = None

    # --------------------------------------------------
    # MAIN PHOTO LOOP
    # --------------------------------------------------

    def _controllerLoop(self):

        """Persistent image-processing thread running at the configured rate."""

        nextUpdate = time.perf_counter()

        while self.running and not self.stopEvent.is_set():

            loopStart = time.perf_counter()

            # --------------------------------------------------
            # 1. UPDATE PERFORMANCE INFORMATION
            # --------------------------------------------------

            with self.metricsLock:

                self.framesAttempted += 1

                if self.lastFrameStart is not None:

                    elapsed = loopStart - self.lastFrameStart

                    if elapsed > 0.0:
                        self.actualFPS = 1.0 / elapsed

                self.lastFrameStart = loopStart

            # --------------------------------------------------
            # 2. CAPTURE AND PROCESS A NEW FRAME
            # --------------------------------------------------

            try:

                self._captureAndPublish()

            except Exception as error:

                errorMessage = (
                    f"{type(error).__name__}: {error}"
                )

                with self.metricsLock:

                    self.failedFrames += 1

                    if self.lastError != errorMessage:
                        print(
                            "PhotoController error:",
                            errorMessage
                        )

                    self.lastError = errorMessage

                # Do not let the vehicle continue following
                # an old trajectory if the new frame failed.

                if self.failSafeOnError:

                    try:
                        self.driveController.updateTrajectory(None)

                    except Exception as controllerError:

                        print(
                            "PhotoController could not stop "
                            "DriveController:",
                            controllerError
                        )

            finally:

                with self.metricsLock:

                    self.lastProcessingTime = (
                        time.perf_counter() - loopStart
                    )

            # --------------------------------------------------
            # 3. CONTROL LOOP TIMING
            # --------------------------------------------------

            nextUpdate += self.updateInterval

            remaining = (
                nextUpdate - time.perf_counter()
            )

            if remaining > 0.0:

                self.stopEvent.wait(remaining)

            else:

                # Processing took longer than the target interval.
                # Start the next frame immediately rather than
                # creating a backlog of missed frames.

                nextUpdate = time.perf_counter()

        self.running = False
