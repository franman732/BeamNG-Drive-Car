import numpy as np
import heapq

DIRECTIONS = ((-1, 1), (0, 1), (1, 1),
              (-1, 0),         (1, 0),
              (-1, -1), (0, -1), (1, -1))

DISTANCES = (1.414, 1, 1.414, 1, 1, 1.414, 1, 1.414)
TRAVELEDVAL = 1.2

def calcDist(p1, p2):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    return np.linalg.norm(p2 - p1)

def reconstruct_path(cameFrom, current):
    path = [current]
    
    while current in cameFrom:
        current = cameFrom[current]
        path.append(current)
    path.reverse()
    
    return path

def A_star(occupancy, start, end, penalty):
    heap = []
    cameFromDict = {}
    gScoreDict = {}
    height, width = occupancy.shape

    gScore = penalty[start[1], start[0]] # distance from object + distance traveled
    start_f = gScore + calcDist(start, end) # final score = g + distance from ending

    heapq.heappush(heap,(start_f, start))
    gScoreDict[start] = gScore

    while heap:
        score, pos =  heapq.heappop(heap)

        if pos == end:
            return reconstruct_path(cameFromDict, pos)

        if score > gScoreDict.get(pos, float('inf')) + calcDist(pos, end):
            continue

        for i, dir in enumerate(DIRECTIONS):
            new = (pos[0] + dir[0], pos[1] + dir[1])

            if not (0 <= new[0] < width and 0 <= new[1] < height):
                continue
            if occupancy[new[1], new[0]] != 0:
                continue

            step_cost = DISTANCES[i] * TRAVELEDVAL
            tentativeG = gScoreDict[pos] + step_cost + penalty[new[1], new[0]]
            
            if tentativeG < gScoreDict.get(new, float('inf')):
                cameFromDict[new] = pos
                gScoreDict[new] = tentativeG
                newF = tentativeG + calcDist(new, end)
                heapq.heappush(heap, (newF, new))

    return None

def clean_path(path):
    if not path or len(path) <= 2:
        return path
    
    waypoints = [path[0]]

    prev_dir = (path[1][0] - path[0][0], path[1][1] - path[0][1])

    for i in range(1, len(path) - 1):
        curr_dir = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        
        # If the slope/direction changes, keep path[i] as a turning waypoint
        if curr_dir != prev_dir:
            waypoints.append(path[i])
            prev_dir = curr_dir

    waypoints.append(path[-1])
    return waypoints
    

def create_path(occupancy, start, end, penalty):
    uncleanedPath = A_star(
        occupancy,
        start,
        end,
        penalty
    )

    if uncleanedPath is None:
        return None

    cleanedPath = clean_path(uncleanedPath)

    return cleanedPath