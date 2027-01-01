import numpy as np
from constants import START_POINT

END_ROW = 500     # plan to this bird's-eye row (the car is at row 772)
MAX_SHIFT = 6     # max sideways move of the lane centre per 10 rows


def find_end_point(dilated):
    """
    Walk up the lane from the car, following the middle of the free space.
    Treats left and right bends the same and plans a similar distance each time.
    """
    x, end, laneWidth = START_POINT[0], None, None

    for y in range(START_POINT[1] - 10, END_ROW - 1, -10):
        free = np.flatnonzero(dilated[y] == 0)

        if free.size == 0:
            break

        # Split the row into free stretches and keep the one we are in.
        stretches = np.split(free, np.flatnonzero(np.diff(free) > 1) + 1)
        stretch = min(stretches, key=lambda r: max(r[0] - x, x - r[-1], 0))

        # A sudden widening means a line is missing (dash gap): go straight on.
        width = int(stretch[-1]) - int(stretch[0])

        if laneWidth is None or width < 1.4 * laneWidth:
            middle = (int(stretch[0]) + int(stretch[-1])) // 2
            x += int(np.clip(middle - x, -MAX_SHIFT, MAX_SHIFT))
            laneWidth = width

        if dilated[y, x] == 0:
            end = (x, y)

    return end or (START_POINT[0], END_ROW)
