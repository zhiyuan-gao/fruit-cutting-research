"""Torque-driven Panda. Isaac Sim integrates the arm while Taichi integrates the fruit."""

import atexit
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import tempfile
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation as R
from panda import Panda, ROOT, DT, WORLD


class Arm:
    def __init__(self, case):
        case = case.resolve()
        reference = case.parent / "reference.npz"
        self.panda = Panda(reference)
        self.names = self.panda.names
        self.limit = self.panda.effort
        self.tip = self.names.index("Knife")
        with np.load(reference) as r:
            self.ref = r["q"]
            self.origin = r["origin"]
            self.vel_lim = r["q_limits"]
        with np.load(case / "plan.npz") as plan:
            self.target = plan["xyz_m"]
            self.rot = R.from_quat(plan["quat_xyzw"])
        # A filesystem socket is visible on both sides of the Docker bind mount.
        # Its private parent directory also isolates simultaneous strokes.
        script = Path("scripts/cucumber_peel/physx_robot.py")
        self.log = (case / "physx.log").open("w")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp, socket.socket(socket.AF_UNIX) as server:
            endpoint = Path(tmp) / "robot.sock"
            server.bind(str(endpoint))
            server.listen(1)
            server.settimeout(1.0)
            self.proc = subprocess.Popen(
                [str(ROOT / "python.sh"), str(script), str(endpoint.relative_to(ROOT))],
                cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
            )
            while self.proc.poll() is None:
                try:
                    peer, _ = server.accept()
                    break
                except socket.timeout:
                    continue
            else:
                self.log.close()
                raise RuntimeError(f"Isaac worker did not connect. See {self.log.name}")
            self.conn = Connection(peer.detach())
        atexit.register(self.close)
        self.conn.send((str(case.relative_to(ROOT)), str(reference.relative_to(ROOT)), self.ref[0]))
        self.conn.send(self.panda.rigid_bodies(case))
        self.q, self.qd, self.poses = map(np.asarray, self.read())
        self.prev_ref = self.ref[0].copy()
        self.prev_vel = np.zeros(7)
        self.clock = 0.0
        p, r = self.pose()
        np.testing.assert_allclose(p, self.target[0], rtol=0, atol=2e-6)
        assert (r.inv() * self.rot[0]).magnitude() < 1e-5

    def read(self):
        try:
            value = self.conn.recv()
        except EOFError as exc:
            raise RuntimeError(f"Isaac process exited. See {self.log.name}") from exc
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(value["error"])
        return value

    def close(self):
        if self.conn.closed:
            return
        if self.proc.poll() is None:
            try:
                self.conn.send(("close", None))
            except OSError:
                pass
        self.conn.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.log.close()

    def pose(self):
        tip = self.poses[self.tip]
        return WORLD.inv().apply(tip[:3] - self.origin), WORLD.inv() * R.from_quat(
            np.roll(tip[3:], -1)
        )

    def links(self):
        return self.poses.copy()

    def reset(self, q, qd, clock):
        self.conn.send(("reset", (q, qd, clock)))
        self.q, self.qd, self.poses = map(np.asarray, self.read())
        self.clock = clock

    def step(self, i, off, wrench):
        target = self.origin + WORLD.apply(self.target[i] - [0, off, 0])
        qref = self.panda.ik(self.ref[i], target, WORLD * self.rot[i])
        vref = np.clip((qref - self.prev_ref) / DT, -self.vel_lim * 0.9, self.vel_lim * 0.9)
        acc = np.clip((vref - self.prev_vel) / DT, -20, 20)
        load = np.r_[WORLD.apply(wrench[:3]), WORLD.apply(wrench[3:])]
        self.conn.send(("step", (self.prev_ref, qref, vref, acc, load)))
        state, cmd, applied, measured, velocity, self.clock = self.read()
        self.sub_cmd, self.sub_applied, self.sub_measured = map(
            np.asarray, (cmd, applied, measured)
        )
        self.q, self.qd, self.poses = map(np.asarray, state)
        self.peak_ratio = float(np.max(np.abs(velocity) / self.vel_lim))
        self.prev_ref = qref
        self.prev_vel = vref
        return self.pose()
