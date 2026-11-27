"""
Module 3: V2I (Vehicle-to-Infrastructure) Communication Simulation
---------------------------------------------------------------------
Review-1 prototype.

Real IEEE 802.11p / C-V2X radios are not available in a software prototype,
so this module simulates the MESSAGE-LEVEL protocol: a Roadside Unit (RSU)
detects a pedestrian near a crossing and broadcasts a standards-inspired
warning message (fields modeled loosely on SAE J2735 Basic Safety Message /
Pedestrian Safety Message concepts) to nearby vehicles over a local socket,
each tagged with a simulated latency to represent wireless transmission.

This proves the V2I data flow shown in the architecture diagram:
  RSU detection -> broadcast message -> vehicle receives -> fuses with
  onboard detection/prediction -> safety decision.

UPGRADE PATH: replace the loopback TCP socket with an actual DSRC/C-V2X
radio interface or a network simulator (e.g. ns-3, Veins/SUMO) once hardware
or simulation licenses are available.
"""

import json
import random
import socket
import threading
import time
from dataclasses import dataclass, asdict


@dataclass
class PedestrianSafetyMessage:
    msg_id: int
    rsu_id: str
    timestamp: float
    pedestrian_lat: float
    pedestrian_lon: float
    crossing_id: str
    risk_level: str        # "low" | "medium" | "high"
    crossing_probability: float


class RoadsideUnit:
    """Simulated RSU: periodically 'detects' a pedestrian event and
    broadcasts a warning message to any connected vehicle client."""

    def __init__(self, rsu_id: str, host="127.0.0.1", port=5050):
        self.rsu_id = rsu_id
        self.host = host
        self.port = port
        self._msg_counter = 0

    def _build_message(self, crossing_probability: float) -> PedestrianSafetyMessage:
        self._msg_counter += 1
        risk = "high" if crossing_probability > 0.7 else "medium" if crossing_probability > 0.4 else "low"
        return PedestrianSafetyMessage(
            msg_id=self._msg_counter,
            rsu_id=self.rsu_id,
            timestamp=time.time(),
            pedestrian_lat=round(17.3850 + random.uniform(-0.0005, 0.0005), 6),
            pedestrian_lon=round(78.4867 + random.uniform(-0.0005, 0.0005), 6),
            crossing_id="XING-01",
            risk_level=risk,
            crossing_probability=round(crossing_probability, 2),
        )

    def broadcast(self, conn: socket.socket, crossing_probability: float, sim_latency_ms=25):
        msg = self._build_message(crossing_probability)
        payload = json.dumps(asdict(msg)).encode("utf-8")
        time.sleep(sim_latency_ms / 1000.0)  # simulate wireless transmission delay
        conn.sendall(payload + b"\n")
        return msg


def run_server(n_messages: int, probabilities: list[float]):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 5050))
    server.listen(1)
    conn, _ = server.accept()
    rsu = RoadsideUnit(rsu_id="RSU-Junction-14")
    for i in range(n_messages):
        p = probabilities[i % len(probabilities)]
        rsu.broadcast(conn, crossing_probability=p)
    conn.close()
    server.close()


def fuse_and_decide(v2i_risk_level: str, onboard_crossing_prob: float) -> str:
    """Simple fusion rule combining the RSU's V2I risk flag with the vehicle's
    own onboard crossing-intention estimate (from crossing_intention_predictor.py)."""
    escalate = {"low": 0, "medium": 1, "high": 2}[v2i_risk_level]
    if onboard_crossing_prob > 0.7:
        escalate = max(escalate, 2)
    elif onboard_crossing_prob > 0.4:
        escalate = max(escalate, 1)

    return ["No action", "Advisory alert to driver", "AUTO-BRAKE + audible warning"][escalate]


def run_client(n_messages: int):
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect(("127.0.0.1", 5050))
    buf = b""
    received = 0
    while received < n_messages:
        chunk = client.recv(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            msg = json.loads(line.decode("utf-8"))
            received += 1
            onboard_prob = random.uniform(0.2, 0.95)  # stand-in for Module 2 output
            action = fuse_and_decide(msg["risk_level"], onboard_prob)
            print(f"[Vehicle OBU] Received msg #{msg['msg_id']} from {msg['rsu_id']} "
                  f"| V2I risk={msg['risk_level']:6s} P_cross(V2I)={msg['crossing_probability']:.2f} "
                  f"| onboard P_cross={onboard_prob:.2f} "
                  f"-> DECISION: {action}")
    client.close()


def main():
    probabilities = [0.2, 0.55, 0.85, 0.3, 0.9]
    n = len(probabilities)

    server_thread = threading.Thread(target=run_server, args=(n, probabilities))
    server_thread.start()
    time.sleep(0.2)  # let the server bind/listen first
    run_client(n)
    server_thread.join()


if __name__ == "__main__":
    main()
