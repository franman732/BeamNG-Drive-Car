import socket
import struct
import numpy as np

class BeamNGData:
    def __init__(self):
        self.HOST = "127.0.0.1"
        self.PORT = 4444

        self.CAR_STRUCT_FORMAT = "<4s21f"
        self.CAMERA_STRUCT_FORMAT = "<4s3f"
        self.CAR_PACKET_SIZE = struct.calcsize(self.CAR_STRUCT_FORMAT)
        self.CAMERA_PACKET_SIZE = struct.calcsize(self.CAMERA_STRUCT_FORMAT)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.HOST, self.PORT))
        self.sock.setblocking(False)

        self.carPos = None
        self.camPos = None
        self.carRot = None

        self.currentCameraPacket = None
        self.currentCarPacket = None

    def getData(self):
        packet = None
        while True:
            try:
                packet, address = self.sock.recvfrom(1024)

            except BlockingIOError:
                break

            print("TRY")

            if len(packet) == self.CAR_PACKET_SIZE:
                unpacked = struct.unpack(self.CAR_STRUCT_FORMAT, packet)
                header = unpacked[0].decode("ascii", errors="ignore")
                if header == "BNG1":
                    self.currentCarPacket = unpacked
                    print("CAR UNPACKED")

            elif len(packet) == self.CAMERA_PACKET_SIZE:
                unpacked = struct.unpack(self.CAMERA_STRUCT_FORMAT, packet)
                header = unpacked[0].decode("ascii", errors="ignore")
                if header == "BNG1":
                    self.currentCameraPacket = unpacked
                    print("CAMERA UNPACKED")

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
            ) = self.currentCameraPacket[1:]
        
        if (self.currentCameraPacket is not None) and (self.currentCarPacket is not None):
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pitch), np.sin(pitch)
            
            # Vehicle Forward vector (-Y axis rotated into world space)
            v_forward = np.array([
                sy * cp,
                -cy * cp,
                sp
            ])

            v_up = np.array([upX, upY, upZ])
            cam_pos = np.array([camX, camY, camZ])
            car_pos = np.array([carX, carY, carZ])
            
            # Vehicle Left vector (+X axis, orthogonal to forward and up)
            v_left = np.cross(v_up, v_forward)
            v_left /= np.linalg.norm(v_left)
            
            # 4. Calculate Camera-to-Car relative C vector (assuming you have cam_pos)
            d = cam_pos - car_pos
            C = np.array([
                np.dot(d, v_left),      # +X (Left)
                np.dot(d, -v_forward),  # +Y (Backward; negative if cam is in front)
                np.dot(d, v_up)         # +Z (Up)
            ])


            self.camPos = C # This is the camera position relative to the car, so the car is at grid (0,0,0)
            self.carPos = car_pos
            self.carRot = np.array([roll, pitch, yaw])
