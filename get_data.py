from collections import deque
from dataclasses import dataclass, field
import socket
import struct
import threading
import time
import numpy as np

from constants import MAX_TELEMETRY_AGE

def world_to_vehicle(dx, dy, yaw):
    """Project a world vector onto forward and left using raw BNG1 yaw.

    In this feed, yaw zero points along world -Y. Turning left toward
    world +X decreases yaw. Use the same axes for position and velocity.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return -dx * s - dy * c, dx * c - dy * s


def _readonly_copy(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class cameraData:
    camPos: np.ndarray
    camWorldPos: np.ndarray
    camRot: np.ndarray
    measuredUp: np.ndarray

@dataclass(frozen=True)
class carData:
    carPos: np.ndarray
    carRot: np.ndarray
    carVel: np.ndarray
    receivedAt: float = field(default_factory=time.perf_counter)

class BeamNGData:
    def __init__(self, host: str = "127.0.0.1", port: int = 4444, auto_start: bool = True):
        self.HOST = host
        self.PORT = port

        self.CAR_STRUCT_FORMAT = "<4s21f"
        self.CAMERA_STRUCT_FORMAT = "<4s6f"
        self.CAR_PACKET_SIZE = struct.calcsize(self.CAR_STRUCT_FORMAT)
        self.CAMERA_PACKET_SIZE = struct.calcsize(self.CAMERA_STRUCT_FORMAT)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.HOST, self.PORT))
        self.sock.settimeout(0.2)

        self.camPos = None
        self.camWorldPos = None
        self.camRot = None
        self.carRot = None
        self.carPos = None
        self.measuredUp = None

        self.normMeasuredUp = None
        self.calculatedUp = None

        self.currentCameraPacket = None
        self.currentCarPacket = None

        self.Q = None  # Vehicle to World
        self.G = None  # Ground to World

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera_snapshot: cameraData | None = None
        self._car_snapshot: carData | None = None

        self._history = deque(maxlen=256)

        if auto_start:
            self.start()

    def create_vehicle_to_world(self, carRotation):
        cr, sr = np.cos(carRotation[0]), np.sin(carRotation[0])  # cosineRoll, sineRoll
        cp, sp = np.cos(carRotation[1]), np.sin(carRotation[1])
        # BNG1 yaw is clockwise, the rotation matrix is counterclockwise.
        cy, sy = np.cos(carRotation[2]), -np.sin(carRotation[2])

        rRoll = np.array([
            [cr, 0, -sr],
            [0, 1, 0],
            [sr, 0, cr]
        ])

        rPitch = np.array([
            [1, 0, 0],
            [0, cp, sp],
            [0, -sp, cp]
        ])

        rYaw = np.array([
            [cy, -sy, 0],
            [sy, cy, 0],
            [0, 0, 1]
        ])

        return rYaw @ rPitch @ rRoll

    def create_ground_to_world(self, Q):
        gForward = Q @ np.array([0, -1, 0])

        gForward[2] = 0
        gForward /= np.linalg.norm(gForward)

        gUp = np.array([0, 0, 1])

        gLeft = np.cross(gUp, gForward)
        gLeft /= np.linalg.norm(gLeft)

        G = np.column_stack((gLeft, -gForward, gUp))

        return G

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.sock.close()

    def _listen_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                packet, address = self.sock.recvfrom(1024)

            except socket.timeout:
                continue
            except OSError:
                break

            updated = False
            if len(packet) == self.CAR_PACKET_SIZE:
                unpacked = struct.unpack(self.CAR_STRUCT_FORMAT, packet)
                header = unpacked[0].decode("ascii", errors="ignore")
                if header == "BNG1":
                    with self._lock:
                        self.currentCarPacket = unpacked
                        self._update_locked()
                    updated = True

            if not updated:
                continue

    def _update_locked(self) -> None:
        if self.currentCarPacket is None:
            return
        (
            carX, carY, carZ,
            velX, velY, velZ,
            accX, accY, accZ,
            upX, upY, upZ,
            roll, pitch, yaw,
            rollVel, pitchVel, yawVel,
            rollAcc, pitchAcc, yawAcc
        ) = self.currentCarPacket[1:]

        if not np.isfinite(self.currentCarPacket[1:]).all():
            return
        self.carPos = np.array([carX, carY, carZ], dtype=np.float64)
        self.carVel = np.array([velX, velY], dtype=np.float64)
        self.carRot = np.array([roll, pitch, yaw], dtype=np.float64)
        self.measuredUp = np.array([upX, upY, upZ], dtype=np.float64)
        self.normMeasuredUp = self.measuredUp / max(1e-9, np.linalg.norm(self.measuredUp))

        self._car_snapshot = carData(
            carPos=_readonly_copy(self.carPos),
            carRot=_readonly_copy(self.carRot),
            carVel=_readonly_copy(self.carVel)
        )

        self._history.append(self._car_snapshot)

    def formatData(self) -> None:
        if (self.currentCameraPacket is not None) and (self.currentCarPacket is not None):
            Q = self.create_vehicle_to_world(self.carRot)
            G = self.create_ground_to_world(Q)

            self.Q = Q
            self.G = G

            d = self.camPos - self.carPos
            self.camPos = Q.T @ d

            self.calculatedUp = Q[:, 2]

# Shared module-level instance and standalone accessor functions
beamng_data = BeamNGData()


def get_camera_data() -> cameraData | None:
    with beamng_data._lock:
        return beamng_data._camera_snapshot


def get_car_data(at_time=None) -> carData | None:
    """Newest fresh BNG1 sample, or the one nearest a screenshot's midpoint."""
    with beamng_data._lock:
        latest = beamng_data._car_snapshot
        if latest is None or time.perf_counter() - latest.receivedAt > MAX_TELEMETRY_AGE:
            return None
        if at_time is None:
            return latest
        sample = min(beamng_data._history, key=lambda item: abs(item.receivedAt - at_time))
        if abs(sample.receivedAt - at_time) > MAX_TELEMETRY_AGE:
            return None
        return sample
