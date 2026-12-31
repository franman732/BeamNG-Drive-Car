from take_screenshot import take_screenshot, process_image
from get_data import beamng_data, get_car_data
from newIPW import occupancyGrid
from drive_controller import DriveController
import time

# Capture one image.
rawImage = take_screenshot()

# Capture the corresponding vehicle state.
carData = get_car_data()

carValues = (
    carData.carPos[0],
    carData.carPos[1],
    carData.carRot[2],
    carData.carVel.copy()
)

# Process the image.
processedImage = process_image(rawImage)

# Generate one trajectory.
newData = occupancyGrid()
newData.updateData(processedImage, carValues)

driveController = DriveController(
    updateRate=60
)

# Publish it once.
driveController.updateTrajectory(newData)

# Start the drive controller.
driveController.start()

try:
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    print("Shutting down controllers...")

    driveController.stop()
    beamng_data.stop()

# Do NOT start PhotoController for this experiment.