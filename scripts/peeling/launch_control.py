"""Run overlap-term ablations in a fresh interpreter, using an isolated copy of the solver."""

import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/mpm_cutting"


def load_control(name, target, old, new):
    content = (SOURCE / (name + ".py")).read_text()
    if content.count(old) != 1:
        raise RuntimeError(f"Expected one copy of the tested expression in {name}")
    file = target / (name + ".py")
    file.write_text(content.replace(old, new))
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=int, choices=[2, 3])
    p.add_argument("control", choices=["no_tool_depth", "no_pair_depth", "no_depth"])
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()
    target = ROOT / "outputs/peeling/launch-audit/solver-controls" / args.control
    target.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SOURCE))
    if args.control in ("no_pair_depth", "no_depth"):
        load_control(
            "reference_friction",
            target,
            "overlap = 2.0 * radius - wp.length(delta) - dt * wp.min(0.0, wp.dot(rel, n))",
            "overlap = wp.min(2.0 * radius - wp.length(delta), 0.0) - dt * wp.min(0.0, wp.dot(rel, n))",
        )
    if args.control in ("no_tool_depth", "no_depth"):
        load_control(
            "reference_cut",
            target,
            "predicted = gap + dt * wp.min(0.0, wp.dot(relative, n))",
            "predicted = wp.max(gap, 0.0) + dt * wp.min(0.0, wp.dot(relative, n))",
        )
    from launch_response import main

    main(args.episode, args.control, args.extended)
