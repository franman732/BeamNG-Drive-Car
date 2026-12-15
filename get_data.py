import socket
import struct
import numpy as np
import time

from create_homo_matrix import Matrixes

class BeamNGData:
    def __init__(self):
        self.HOST = "127.0.0.1"
        self.PORT = 4444

        self.CAR_STRUCT_FORMAT = "<4s21f"
        self.CAMERA_STRUCT_FORMAT = "<4s6f"
        self.CAR_PACKET_SIZE = struct.calcsize(self.CAR_STRUCT_FORMAT)
        self.CAMERA_PACKET_SIZE = struct.calcsize(self.CAMERA_STRUCT_FORMAT)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.HOST, self.PORT))
        self.sock.setblocking(False)

        
        self.camPos = None
        self.camRot = None
        self.carRot = None
        self.carPos = None
        self.measuredUp = None

        self.normMeasuredUp = None
        self.calculatedUp = None

        self.currentCameraPacket = None
        self.currentCarPacket = None

        self.Q = None # Vehicle to World
        self.G = None # Ground to World

        time.sleep(.1)

    def create_vehicle_to_world(self, carRotation):
        cr, sr = np.cos(carRotation[0]), np.sin(carRotation[0]) #cosineRoll, sineRoll
        cp, sp = np.cos(carRotation[1]), np.sin(carRotation[1])
        cy, sy = np.cos(carRotation[2]), np.sin(carRotation[2])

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

    def getData(self):
        packet = None
        while True:
            try:
                packet, address = self.sock.recvfrom(1024)

            except BlockingIOError:
                break

            if len(packet) == self.CAR_PACKET_SIZE:
                unpacked = struct.unpack(self.CAR_STRUCT_FORMAT, packet)
                header = unpacked[0].decode("ascii", errors="ignore")
                if header == "BNG1":
                    self.currentCarPacket = unpacked

            elif len(packet) == self.CAMERA_PACKET_SIZE:
                unpacked = struct.unpack(self.CAMERA_STRUCT_FORMAT, packet)
                header = unpacked[0].decode("ascii", errors="ignore")
                if header == "BNG1":
                    self.currentCameraPacket = unpacked

        if self.currentCarPacket is not None:
            # Map the remaining 21 floats to variables
            (
                carX, carY, carZ,
                velX, velY, velZ,
                accX, accY, accZ,
                upX, upY, upZ,
                roll, pitch, yaw,
                rollVel, pitchVel, yawVel,
                rollAcc, pitchAcc, yawAcc
            ) = self.currentCarPacket[1:]

        if self.currentCameraPacket is not None:
            (
                camX, camY, camZ,
                camYaw, camPitch, camRoll
            ) = self.currentCameraPacket[1:]

        self.carPos = np.array([carX, carY, carZ], dtype=np.float64)
        self.camPos = np.array([camX, camY, camZ], dtype=np.float64)
        self.camWorldPos = self.camPos
        self.camRot = np.array([camRoll, camPitch, camYaw], dtype=np.float64)
        self.carRot = np.array([roll, pitch, yaw], dtype=np.float64)
        self.measuredUp = np.array([upX, upY, upZ], dtype=np.float64)
        self.normMeasuredUp = self.measuredUp / np.linalg.norm(self.measuredUp)

        self.formatData()

    def formatData(self):
        if (self.currentCameraPacket is not None) and (self.currentCarPacket is not None):
            Q = self.create_vehicle_to_world(self.carRot)
            G = self.create_ground_to_world(Q)
            
            self.Q = Q
            self.G = G

            d = self.camPos - self.carPos
            self.camPos = Q.T @ d
            
            self.calculatedUp = Q[:, 2]
