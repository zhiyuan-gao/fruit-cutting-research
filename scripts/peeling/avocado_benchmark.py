"""Measure contact-phase performance and physical output of isolated diagnostic variants."""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import warp as wp


def load_variant(variant, scratch):
    src = Path(__file__).resolve().parents[2] / "src/mpm_cutting"
    sys.path.insert(0, str(src))
    if variant == "standard":
        return
    source = (src / "reference_cut.py").read_text()
    if variant in ("bins", "lean-bins", "cached"):
        old = "self.neighbors = wp.HashGrid(32, 32, 32, device=device)"
        assert source.count(old) == 1
        source = source.replace(
            old,
            """extent = np.ptp(xyz, axis=0)
        bins = np.maximum(8, np.ceil(extent / (2.1 * p.radius)).astype(int) + 2)
        self.neighbors = wp.HashGrid(*map(int, bins), device=device)""",
        )
    if variant != "bins":
        start = source.index("    elastic = p.F[i] - rotation(p.F[i])")
        end = source.index("\n\n@wp.kernel", start)
        source = source[:start] + source[end:]
    if variant in ("lean", "lean-bins", "cached"):
        # Keep inside and entry events on all chords that could intersect the blade.
        source = source.replace(
            "class Tool:\n",
            "class Tool:\n    bbox_min: wp.vec3\n    bbox_max: wp.vec3\n",
        )
        anchor = "        t.mesh = self.mesh.id"
        source = source.replace(
            anchor,
            anchor
            + """
        t.bbox_min = wp.vec3(*(vertices.min(0) - 1e-6))
        t.bbox_max = wp.vec3(*(vertices.max(0) + 1e-6))""",
        )
        start = source.index("    if crossed_into_mesh(tool.mesh, local0, local1):")
        end = source.index("    if run.cut == 1", start)
        source = (
            source[:start]
            + """    possible = True
    for dim in range(3):
        if (wp.max(local0[dim], local1[dim]) < tool.bbox_min[dim]
            or wp.min(local0[dim], local1[dim]) > tool.bbox_max[dim]):
            possible = False
    if possible:
        if crossed_into_mesh(tool.mesh, local0, local1):
            wp.atomic_add(log.crossings, step, 1)
        qinside = signed_query(tool, run, local1, 0.02)
        if qinside.result and qinside.sign < 0.0:
            wp.atomic_add(log.inside, step, 1)
"""
            + source[end:]
        )
    if variant == "cached":
        from avocado_neighbors import patch_cache

        source = patch_cache(src, scratch, source)
    scratch.mkdir(parents=True, exist_ok=True)
    file = scratch / "reference_cut.py"
    file.write_text(source)
    spec = importlib.util.spec_from_file_location("reference_cut", file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_cut"] = module
    spec.loader.exec_module(module)


def run(checkpoint, folder, variant):
    load_variant(variant, folder / "solver")
    from avocado_audit import make_stroke
    from launch_response import restore

    s = make_stroke(2)
    m = s.model
    with np.load(checkpoint) as data:
        c = dict(data)
    tick = int(c["tick"])
    folder.mkdir(parents=True, exist_ok=True)
    # A repeated standard branch estimates normal variation from GPU atomic summation.
    trials = []
    cache_stats = []
    for repeat in range(3):
        restore(s, c)
        if variant == "cached":
            m.pair_cache.filled.zero_()
            m.pair_cache.used_steps.zero_()
            m.pair_cache.largest_row.zero_()
        end = tick + 2048
        for k in (
            "force_impulse",
            "moment_impulse",
            "crossings",
            "inside",
            "tool_work",
        ):
            getattr(m.log, k)[tick:end].zero_()
        m.log.min_j[tick:end].fill_(10.0)
        wp.synchronize_device(m.device)
        start = perf_counter()
        s.advance(end)
        wp.synchronize_device(m.device)
        trials.append(perf_counter() - start)
        if variant == "cached":
            cache_stats.append(
                dict(
                    steps_using_cache_for_first_row=int(
                        m.pair_cache.used_steps.numpy()[0]
                    ),
                    longest_candidate_row=int(m.pair_cache.largest_row.numpy()[0]),
                )
            )
        dt = s.dt
        force = (
            m.log.force_impulse[tick:end]
            .numpy()
            .reshape(-1, 256, 3)
            .mean(1, dtype=float)
            / dt
        )
        torque = (
            m.log.moment_impulse[tick:end]
            .numpy()
            .reshape(-1, 256, 3)
            .mean(1, dtype=float)
            / dt
        )
        x = m.p.x.numpy()
        np.savez_compressed(
            folder / f"trial-{repeat}.npz",
            x=x,
            force=force,
            torque=torque,
            min_J=m.log.min_j[tick:end].numpy(),
            broken=s.broken.numpy(),
            inside=m.log.inside[tick:end].numpy(),
            crossings=m.log.crossings[tick:end].numpy(),
        )
    restore(s, c)
    wp.timing_begin()
    for _ in range(64):
        m.substep()
    timings = defaultdict(float)
    for r in wp.timing_end():
        timings[r.name] += r.elapsed
    (folder / "result.json").write_text(
        json.dumps(
            dict(
                variant=variant,
                first_tick=tick,
                steps=2048,
                graph_wall_s=trials,
                cache_stats=cache_stats,
                gpu_kernel_ms_64_steps=dict(timings),
            ),
            indent=2,
        )
        + "\n"
    )
    print(variant, trials, sorted(timings.items(), key=lambda r: -r[1])[:6], flush=True)
    s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "variant", choices=("standard", "energy", "lean", "bins", "lean-bins", "cached")
    )
    a = p.parse_args()
    run(a.checkpoint, a.folder, a.variant)
