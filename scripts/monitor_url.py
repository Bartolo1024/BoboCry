"""Print the phone URL (with access token) for the home monitor on the local network."""

import socket
import sys
from app.monitor import monitor_token


def lan_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # TEST-NET address: no packet is sent for UDP connect
        return s.getsockname()[0]


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "8000"
    print(f"Open on your phone (same Wi-Fi): http://{lan_ip()}:{port}/monitor?token={monitor_token()}")
