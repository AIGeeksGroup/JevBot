"""RLBench simulation process (CoppeliaSim + PyRep + RLBench, PerAct fork).

Runs in its own process with the CoppeliaSim library paths. It owns reset, execution, the success flag, the
training distance and the camera images. The model process talks to it over a multiprocessing connection.

Messages (pickled tuples):
    ("reset", task_name, variation, seed) -> reply
    ("step", choice)                      -> reply
    ("close",)
A reply holds what may go to the model (instruction, measured pose, gripper width, images) and, under "env",
the environment-side facts (success, distance, invalid) that never enter the model state.

One option is one RLBench action in end-effector pose mode: decode the option into a change in cm / rad, add
it to the measured tip pose, convert to metres and a quaternion, and let RLBench plan and execute to that pose.
grip_open / grip_close only move the gripper; hold moves nothing.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import subprocess
import sys
import time
import traceback
from multiprocessing.connection import Listener

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robot_use import protocol  # noqa: E402
from rlbench_rl import oracle  # noqa: E402

IMAGE_SIZE = (256, 256)
# cameras sent to the model, in this order; JevBot-KF uses front,left_shoulder,right_shoulder,wrist
VIEWS = tuple(os.environ.get("JEVBOT_VIEWS", "front,wrist").split(","))
DISTANCE_TASKS = ("reach_target", "slide_block_to_color_target", "push_buttons")
# optional: save a video of every successful JevBot-KF episode into this directory (off when empty)
RECORD_DIR = os.environ.get("JEVBOT_RECORD_DIR", "")
RECORD_SIZE = int(os.environ.get("JEVBOT_RECORD_SIZE", "512"))
RECORD_MAX_FRAMES = int(os.environ.get("JEVBOT_RECORD_MAX_FRAMES", "3000"))
RECORD_FFMPEG = os.environ.get("JEVBOT_FFMPEG", "ffmpeg")


class Recorder:
    """Video of one episode from a copy of the front camera, one frame per simulation step (20 Hz).

    Frames are piped to ffmpeg while the episode runs; the file is kept only if the episode succeeds.
    """

    def __init__(self, scene):
        from pyrep.const import RenderMode
        from pyrep.objects.vision_sensor import VisionSensor
        front = VisionSensor("cam_front")
        self.cam = VisionSensor.create([RECORD_SIZE, RECORD_SIZE], explicit_handling=True,
                                       near_clipping_plane=front.get_near_clipping_plane(),
                                       far_clipping_plane=front.get_far_clipping_plane(),
                                       view_angle=front.get_perspective_angle(), render_mode=RenderMode.OPENGL3)
        self.cam.set_pose(front.get_pose())
        self.proc, self.tmp, self.final, self.n, self.last = None, "", "", 0, b""
        os.makedirs(RECORD_DIR, exist_ok=True)
        scene.register_step_callback(self.snap)

    def start(self, name: str):
        self.drop()
        self.final = os.path.join(RECORD_DIR, name + ".mp4")
        self.tmp = os.path.join(RECORD_DIR, f".tmp_{os.getpid()}_{name}.mp4")
        cmd = [RECORD_FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{RECORD_SIZE}x{RECORD_SIZE}", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", self.tmp]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.n = 0
        self.snap()

    def snap(self):
        if self.proc is None or self.n >= RECORD_MAX_FRAMES:
            return
        try:
            self.cam.handle_explicitly()
            self.last = (np.clip(self.cam.capture_rgb(), 0.0, 1.0) * 255).astype(np.uint8).tobytes()
            self.proc.stdin.write(self.last)
            self.n += 1
        except Exception:
            traceback.print_exc()
            self.drop()

    def keep(self):
        if self.proc is None:
            return
        try:
            for _ in range(20):  # hold the last frame for one second
                self.proc.stdin.write(self.last)
            self.proc.stdin.close()
            self.proc.wait(timeout=180)
            os.replace(self.tmp, self.final)
            print(f"[rec] saved {self.final} ({self.n} frames)", flush=True)
        except Exception:
            traceback.print_exc()
        self.proc = None

    def drop(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            self.proc.kill()
            self.proc.wait(timeout=30)
        except Exception:
            pass
        try:
            os.remove(self.tmp)
        except OSError:
            pass
        self.proc = None


def task_class(name: str):
    import importlib
    module = importlib.import_module(f"rlbench.tasks.{name}")
    return getattr(module, "".join(part.capitalize() for part in name.split("_")))


def png_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Distance:
    """Training distance in metres, measured from simulator poses. Never sent to the model."""

    def __init__(self, task_name: str, task):
        self.name = task_name
        self.t = task  # rlbench.backend.task.Task instance
        self.pressed = 0  # push_buttons: target buttons already pressed, latched in order
        if task_name == "slide_block_to_color_target":
            # the success sensor of this variation, taken from the task's own DetectedCondition
            self.goal = self.t._success_conditions[0]._detector

    def tip(self) -> np.ndarray:
        return np.asarray(self.t.robot.arm.get_tip().get_position())

    def value(self) -> float:
        if self.name == "reach_target":
            return float(np.linalg.norm(self.tip() - np.asarray(self.t.target.get_position())))
        if self.name == "slide_block_to_color_target":
            block = np.asarray(self.t.block.get_position())
            goal = np.asarray(self.goal.get_position())
            return float(np.linalg.norm(block[:2] - goal[:2]))
        if self.name == "push_buttons":
            k = min(self.pressed, self.t.buttons_to_push - 1)
            return float(np.linalg.norm(self.tip() - np.asarray(self.t.target_buttons[k].get_position())))
        raise ValueError(f"no training distance for {self.name}")

    def latch_buttons(self) -> int:
        """push_buttons: latch newly pressed target buttons in order; return how many were newly pressed."""
        new = 0
        while self.pressed < self.t.buttons_to_push and self.t.goal_conditions[self.pressed].condition_met()[0]:
            self.pressed += 1
            new += 1
        return new


class Worker:
    def __init__(self, headless: bool = True):
        from rlbench.action_modes.action_mode import MoveArmThenGripper
        from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
        from rlbench.action_modes.gripper_action_modes import Discrete
        from rlbench.environment import Environment
        from rlbench.observation_config import ObservationConfig

        oc = ObservationConfig()
        oc.set_all(False)
        for cam in [getattr(oc, f"{v}_camera") for v in VIEWS]:
            cam.rgb = True
            cam.image_size = IMAGE_SIZE
        oc.gripper_pose = True
        oc.gripper_open = True
        oc.gripper_joint_positions = True
        oc.joint_velocities = True  # keyframe discovery for the scripted expert
        self.oc = oc
        self.action_mode = MoveArmThenGripper(
            EndEffectorPoseViaPlanning(absolute_mode=True, frame="world", collision_checking=False), Discrete())
        self.env = Environment(self.action_mode, obs_config=oc, headless=headless)
        self.env.launch()
        self.rec = Recorder(self.env._scene) if RECORD_DIR else None
        self.tasks: dict = {}
        self.te = None
        self.dist: Distance | None = None
        self.task_name = ""
        self.expert: oracle.Expert | None = None

    def _robot(self, obs) -> protocol.RobotState:
        x, y, z, qx, qy, qz, qw = obs.gripper_pose
        roll, pitch, yaw = Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz")
        width_cm = float(np.sum(obs.gripper_joint_positions)) * 100.0
        return protocol.RobotState(x * 100, y * 100, z * 100, roll, pitch, yaw, width_cm)

    def _reply(self, obs, **env) -> dict:
        return {"robot": self._robot(obs).__dict__,
                "images": [png_data_url(getattr(obs, f"{v}_rgb")) for v in VIEWS],
                "env": env}

    def reset(self, task_name: str, variation: int, seed: int, with_expert: bool = False, kf: bool = False) -> dict:
        if self.rec is not None:
            self.rec.drop()  # the previous episode did not succeed
        if task_name != self.task_name or self.te is None:
            # get_task unloads the previous task's scene, so a cached TaskEnvironment goes stale on a switch
            self.te = self.env.get_task(task_class(task_name))
        self.task_name = task_name
        np.random.seed(seed)  # same seed + same variation -> same initial state for the whole group
        self.te.set_variation(int(variation) % self.te.variation_count())
        self.expert = None
        if with_expert or kf:
            # live demo from the same random state, cameras off (fast); then restore that initial state
            cams = [getattr(self.oc, f"{v}_camera") for v in VIEWS]
            for cam in cams:
                cam.rgb = False
            try:
                demo = self.te.get_demos(1, live_demos=True, max_attempts=3)[0]
            finally:
                for cam in cams:
                    cam.rgb = True
            if kf:  # JevBot-KF: the demo's keyframes as (pose, open, ignore_collisions), PerAct's labelling
                keys = oracle.keypoint_discovery([o.gripper_open for o in demo], [o.joint_velocities for o in demo])
                kf_list = [[np.asarray(demo[i].gripper_pose, dtype=float).tolist(), float(demo[i].gripper_open > 0.5),
                            float(getattr(demo[max(0, i - 1)], "ignore_collisions", 1.0))] for i in keys]
            if with_expert:
                targets = oracle.build_targets([o.gripper_pose for o in demo], [o.gripper_open for o in demo],
                                               [o.joint_velocities for o in demo])
            desc, obs = self.te.reset_to_demo(demo)
            if with_expert:
                self.expert = oracle.Expert(targets, initial_open=float(obs.gripper_open > 0.5))
                self.demo_info = {"demo_len": len(demo), "targets": len(targets),
                                  "keys": sum(t.key for t in targets)}
        else:
            desc, obs = self.te.reset()
        self.cmd_open = 1.0 if obs.gripper_open > 0.5 else 0.0  # last commanded gripper state (Discrete action)
        self.dist = Distance(task_name, self.te._task) if task_name in DISTANCE_TASKS else None
        out = self._reply(obs, success=False, terminate=False, invalid=False,
                          distance=self.dist.value() if self.dist else None, segments_closed=[])
        out["instruction"] = desc[0]
        out["variation"] = int(self.te._variation_number)
        if self.expert is not None:
            out["env"]["demo"] = self.demo_info
        if kf:
            out["env"]["keyframes"] = kf_list
        if self.rec is not None:
            self.rec.start(f"{task_name}__var{out['variation']}__seed{seed}")
        return out

    def step_kf(self, pose, open_: float, ignore: bool) -> dict:
        """JevBot-KF: plan and execute to an absolute tip pose (world frame), then set the gripper."""
        scene = self.te._scene
        invalid, err = False, ""
        t0 = time.time()
        try:
            self.action_mode.arm_action_mode.action(scene, np.asarray(pose, dtype=float), bool(ignore))
        except Exception as e:  # no path / IK failure: the arm stays where it is
            invalid, err = True, repr(e)[-160:]
        self.cmd_open = 1.0 if open_ > 0.5 else 0.0
        self.action_mode.gripper_action_mode.action(scene, np.array([self.cmd_open]))
        success, terminate = self.te._task.success()
        if self.rec is not None and success:
            self.rec.keep()
        obs = scene.get_observation()
        return self._reply(obs, success=bool(success), terminate=bool(terminate), invalid=invalid, error=err,
                           distance=None, segments_closed=[], step_seconds=time.time() - t0)

    def is_open(self) -> float:
        return 1.0 if self.te._robot.gripper.get_open_amount()[0] > 0.9 else 0.0

    def expert_choice(self) -> dict:
        """The scripted expert's option for the current state (needs reset(..., with_expert=True))."""
        pose = np.asarray(self.te._robot.arm.get_tip().get_pose())
        # commanded, not measured: a gripper closed on a wide handle or cup can still read as open
        choice, info = self.expert.choose(pose, self.cmd_open)
        return {"choice": choice, "info": info}

    def step(self, choice: str) -> dict:
        from rlbench.backend.exceptions import InvalidActionError
        delta = protocol.decode(choice)
        scene = self.te._scene
        tip_pose = np.asarray(self.te._robot.arm.get_tip().get_pose())  # = obs.gripper_pose, without rendering
        invalid = False
        t0 = time.time()
        if any(getattr(delta, f) != 0.0 for f in ("x_cm", "y_cm", "z_cm", "roll_rad", "pitch_rad", "yaw_rad")):
            target = oracle.apply_delta(tip_pose, delta)  # same arithmetic as the expert
            try:
                self.action_mode.arm_action_mode.action(scene, target, True)
            except InvalidActionError:
                invalid = True  # no path: the arm stays where it is
                if self.expert is not None:
                    self.expert.ban(choice)
            if not invalid and self.expert is not None:
                # blocked by contact: the tip covered less than half the commanded change -> don't repeat it here
                after = np.asarray(self.te._robot.arm.get_tip().get_pose())
                if oracle.score(after, target) > 0.5 * oracle.score(tip_pose, target):
                    self.expert.ban(choice)
        if delta.gripper_width_cm != 0.0:
            self.cmd_open = 1.0 if delta.gripper_width_cm > 0 else 0.0
            self.action_mode.gripper_action_mode.action(scene, np.array([self.cmd_open]))
        success, terminate = self.te._task.success()
        closed = []
        if self.dist is not None and self.task_name == "push_buttons":
            before = self.dist.pressed
            d_old = self.dist.value()  # distance to the button that was current before this step
            if self.dist.latch_buttons():
                closed.append({"button": before, "d_end": d_old})
        obs = scene.get_observation()
        return self._reply(obs, success=bool(success), terminate=bool(terminate), invalid=invalid,
                           distance=self.dist.value() if self.dist else None, segments_closed=closed,
                           step_seconds=time.time() - t0)

    def close(self):
        try:
            self.env.shutdown()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", required=True)
    ap.add_argument("--authkey", default="jevbot-rlbench")
    args = ap.parse_args()
    worker = Worker(headless=True)
    with Listener(args.address, authkey=args.authkey.encode()) as listener:
        print(f"[sim] ready on {args.address}", flush=True)
        with listener.accept() as conn:
            while True:
                msg = conn.recv()
                try:
                    if msg[0] == "reset":
                        conn.send(("ok", worker.reset(*msg[1:])))
                    elif msg[0] == "expert":
                        conn.send(("ok", worker.expert_choice()))
                    elif msg[0] == "reset_kf":  # (task, variation, seed, with_demo_keyframes)
                        conn.send(("ok", worker.reset(msg[1], msg[2], msg[3], False, bool(msg[4]))))
                    elif msg[0] == "step_kf":  # (pose7, open, ignore_collisions)
                        conn.send(("ok", worker.step_kf(*msg[1:])))
                    elif msg[0] == "step":
                        conn.send(("ok", worker.step(msg[1])))
                    elif msg[0] == "close":
                        conn.send(("ok", None))
                        break
                    else:
                        conn.send(("error", f"unknown message {msg[0]!r}"))
                except Exception:
                    conn.send(("error", traceback.format_exc()))
    worker.close()


if __name__ == "__main__":
    main()
