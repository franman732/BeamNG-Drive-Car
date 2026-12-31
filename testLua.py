import socket
import time

BEAMNG_HOST = "127.0.0.1"
BEAMNG_PORT = 4445

# Same packet format used by BeamNGCommandSender in pid_controller.py:
# CMD1,steering,throttle,brake
PACKET = b"CMD1,0.000000,0.150000,0.000000"


def main():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udpSocket:
        print(f"Sending UDP test packets to {BEAMNG_HOST}:{BEAMNG_PORT}")
        print(f"Packet: {PACKET.decode('ascii')}")
        print("Sending 10 packets at 10 Hz. Press Ctrl+C to stop early.\n")

        for packetNumber in range(1, 11):
            udpSocket.sendto(PACKET, (BEAMNG_HOST, BEAMNG_PORT))
            print(f"Sent packet {packetNumber}/10")
            time.sleep(0.1)

    print("\nFinished. Python sent the UDP packets; UDP does not confirm receipt.")


if __name__ == "__main__":
    main()
