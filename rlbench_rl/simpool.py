"""Start RLBench simulation processes and talk to them.

Each sim process is started through ``bash -c 'source $SIM_ENV_SH; exec python sim_worker.py ...'`` so the
CoppeliaSim / sysroot library paths exist only in the simulation processes, never in the model process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from multiprocessing.connection import Client

from robot_use import protocol

HERE = os.path.dirname(os.path.abspath(__file__))
AUTHKEY = b"jevbot-rlbench"


class SimError(RuntimeError):
    pass


class Sim:
    def __init__(self, index: int, log_dir: str, env_sh: str):
        self.index = index
        self.address = f"/tmp/jevbot_sim_{os.getpid()}_{index}.sock"
        if os.path.exists(self.address):
            os.unlink(self.address)
        python = os.environ.get("SIM_PYTHON", sys.executable)
        cmd = f"source {env_sh} >/dev/null 2>&1; exec {python} -u {HERE}/sim_worker.py --address {self.address}"
        self.log = open(os.path.join(log_dir, f"sim_{index}.log"), "a")
        self.proc = subprocess.Popen(["bash", "-c", cmd], stdout=self.log, stderr=subprocess.STDOUT,
                                     cwd=os.path.dirname(HERE))
        self.conn = None

    def connect(self, timeout: float = 600.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise SimError(f"sim {self.index} exited with {self.proc.returncode}; see sim_{self.index}.log")
            if os.path.exists(self.address):
                try:
                    self.conn = Client(self.address, authkey=AUTHKEY)
                    return
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
            time.sleep(1.0)
        raise SimError(f"sim {self.index} did not start in {timeout}s")

    def send(self, *msg):
        self.conn.send(msg)

    def recv(self):
        status, payload = self.conn.recv()
        if status != "ok":
            raise SimError(f"sim {self.index}: {payload}")
        return payload

    def call(self, *msg):
        self.send(*msg)
        return self.recv()

    def close(self):
        try:
            if self.conn is not None:
                self.call("close")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()


def start_pool(n: int, log_dir: str, env_sh: str) -> list[Sim]:
    sims = [Sim(i, log_dir, env_sh) for i in range(n)]
    for sim in sims:
        sim.connect()
    return sims


class Episode:
    """One episode: the model-visible observation history plus the environment-side record."""

    def __init__(self, task: str, variation: int, seed: int, reset_reply: dict, max_rounds: int):
        self.task, self.variation, self.seed = task, variation, seed
        self.instruction = reset_reply["instruction"]
        self.max_rounds = max_rounds
        self.recent: list[dict] = []
        self.round = 0
        self.last = reset_reply
        self.choices: list[str] = []
        self.hidden_index: list[int] = []  # rows in the trainer's hidden-state buffer
        self.invalid = 0
        self.success = False
        self.done = False
        d0 = reset_reply["env"]["distance"]
        self.segments: list[tuple[float, float]] = []  # closed (d_start, d_end)
        self.d_start = d0
        self.d_now = d0
        self.step_seconds = 0.0

    def observation(self) -> protocol.Observation:
        return protocol.Observation(instruction=self.instruction, robot=protocol.RobotState(**self.last["robot"]),
                                    images=tuple(self.last["images"]), recent_changes=tuple(self.recent),
                                    round_index=self.round)

    def request(self) -> dict:
        return protocol.model_request(self.observation())  # audits: no leak keys, no reasoning text

    def apply(self, choice: str, reply: dict):
        self.choices.append(choice)
        self.recent.append(protocol.record_change(choice))
        self.round += 1
        self.last = reply
        env = reply["env"]
        self.invalid += int(env["invalid"])
        self.step_seconds += env.get("step_seconds", 0.0)
        for seg in env.get("segments_closed", []):
            # push_buttons: this button's segment ends; the next segment starts at the new button's distance
            self.segments.append((self.d_start, seg["d_end"]))
            self.d_start = env["distance"]
        self.d_now = env["distance"]
        if env["success"]:
            self.success = True
        if env["success"] or env["terminate"] or self.round >= self.max_rounds:
            self.done = True

    def progress(self) -> float:
        """Sum over distance segments of (d_start - d_end), metres. Counted once per segment, not per step."""
        if self.d_now is None:
            return 0.0
        return sum(a - b for a, b in self.segments) + (self.d_start - self.d_now)
