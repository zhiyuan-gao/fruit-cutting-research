"""Resolve the material solver used by a stroke and its between-stroke settling."""


def solver(name):
    if name == "warp":
        from .warp_solver import WarpPeel

        return WarpPeel
    if name == "taichi":
        from .taichi_solver import TaichiPeel

        return TaichiPeel
    raise ValueError(f"Unknown MPM backend {name!r}. Expected warp or taichi")
