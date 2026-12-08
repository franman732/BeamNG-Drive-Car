import socket
import struct

class BeamNGData:
    def __init__(self):
        self.HOST = "127.0.0.1"
        self.PORT = 4444
        self.STRUCT_FORMAT = "<4s21f"
        self.PACKET_SIZE = struct.calcsize(self.STRUCT_FORMAT)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.HOST, self.PORT))

        self.posX = 0
        self.posY = 0
        self.posZ = 0

        self.velX = 0
        self.velY = 0
        self.velZ = 0

        self.accX = 0
        self.accY = 0
        self.accZ = 0

    def getData(self):
        packet, address = self.sock.recvfrom(1024)

        if len(packet) == self.PACKET_SIZE:
            unpacked = struct.unpack(self.STRUCT_FORMAT, packet)

            header = unpacked[0].decode("ascii", errors="ignore")

            if header != "BNG1":
                return

            # Map the remaining 21 floats to variables
            (
                self.posX, self.posY, self.posZ,
                self.velX, self.velY, self.velZ,
                self.accX, self.accY, self.accZ,
                upX, upY, upZ,
                rollPos, pitchPos, yawPos,
                rollVel, pitchVel, yawVel,
                rollAcc, pitchAcc, yawAcc
            ) = unpacked[1:]

            #print(f"Pos: ({posX:.2f}, {posY:.2f}, {posZ:.2f}) | Roll/Pitch/Yaw: ({rollPos:.2f}, {pitchPos:.2f}, {yawPos:.2f})")