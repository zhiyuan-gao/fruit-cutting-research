"""Diagnostic limit of perfect pose tracking on the same supported cucumber."""

import json
import sys
import time
from pathlib import Path
import numpy as np
from peeling_env.franka_nominal import NominalStroke
from peeling_env.franka_contact import CucumberContact
from peeling_env.physics import patch

path = Path(sys.argv[1])
path.mkdir(exist_ok=True, parents=True)
g = patch(0.00062, 0.0115)[-1]
n = NominalStroke(g, 0.00248, 0.00132, 32.0)
dt = 0.002


def pose(t):
    z = max(n.end_z, n.start_z - t * 0.05)
    p, r = n.reference(z)
    p[1] += np.clip((t - 0.56) * 0.05, 0, 0.013)
    return p, r


num = 450
p, r = pose(0)
model = CucumberContact(dt, num, p, r)
record = []
wall = time.monotonic()
checkpoint = []
for i in range(num):
    p1, r1 = pose((i + 1) * dt)
    try:
        w, j = model.advance(p, r, p1, r1, i * dt < 0.56)
    except FloatingPointError as e:
        print(str(e), flush=True)
        break
    record.append([dt * (i + 1), j, *w])
    p, r = p1, r1
    if (i + 1) % 25 == 0:
        ids = model.pieces.piece
        checkpoint.append(
            [
                round((i + 1) * dt, 4),
                int(np.count_nonzero(model.broken.numpy())),
                sorted(np.bincount(ids).tolist(), reverse=True)[:6],
            ]
        )
        print(checkpoint[-1], flush=True)
ids = model.pieces.piece
body = np.argmax(np.bincount(ids))
chips = []
for ii in np.unique(ids):
    if ii == body:
        continue
    skin = model.skin[ids == ii]
    chips.append([len(skin), int(skin.sum()), int((~skin).sum())])
res = dict(
    completed=len(record) == num,
    valid_duration_s=record[-1][0],
    wall_s=time.monotonic() - wall,
    components=sorted(chips, reverse=True)[:8],
    checkpoints=checkpoint,
    peak_force_N=float(np.linalg.norm(np.array(record)[:, 2:5], axis=1).max()),
)
(path / "diagnostic.json").write_text(json.dumps(res, indent=2))
