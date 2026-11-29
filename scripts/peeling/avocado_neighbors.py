"""Build the isolated Verlet-list benchmark from the reference solver's pair law.

The diagnostic fork keeps the original pair law and a hash-grid fallback. It does
not change the production simulator, material properties or collision tolerances.
"""

import importlib.util
import sys


CACHE_KERNELS = """
@wp.struct
class PairCache:
    centers: wp.array(dtype=wp.vec3)
    filled: wp.array(dtype=int)
    count: wp.array(dtype=int)
    ids: wp.array2d(dtype=int)
    drift: wp.array(dtype=float)
    used_steps: wp.array(dtype=int)
    largest_row: wp.array(dtype=int)


@wp.kernel
def rebuild_candidates(cache: PairCache, step: wp.array(dtype=int), x: wp.array(dtype=wp.vec3),
                       grid: wp.uint64, radius: float):
    if step[0] % 64 != 0:
        return
    i = wp.tid()
    reach = 3.5 * radius + 1.e-7
    count = int(0)
    for k in wp.hash_grid_query(grid, x[i], reach):
        if k > i and wp.length_sq(x[k] - x[i]) <= reach * reach:
            if count < cache.ids.shape[1]:
                cache.ids[i, count] = k
            count += 1
    cache.centers[i] = x[i]
    cache.count[i] = count
    cache.filled[i] = 1
    wp.atomic_max(cache.largest_row, 0, count)


@wp.kernel
def cache_speed_bound(v: wp.array(dtype=wp.vec3), maximum: wp.array(dtype=float),
                      x: wp.array(dtype=wp.vec3), dt: float, cache: PairCache):
    i = wp.tid()
    speed = wp.length(v[i])
    wp.atomic_max(maximum, 0, speed)
    if cache.filled[i] != 0:
        wp.atomic_max(cache.drift, 0, wp.length(x[i] - cache.centers[i]) + dt * speed)

"""


def patch_cache(src, scratch, reference):
    friction = (src / "reference_friction.py").read_text()
    start = friction.index("@wp.kernel\ndef material_pairs(")
    end = friction.index("class ContactHistory:", start)
    original = friction[start:end]
    kernels = []
    for cached in (False, True):
        name = "cached_pairs" if cached else "material_pairs"
        kernel = original.replace("def material_pairs(", f"def {name}(")
        kernel = kernel.replace(
            "    normal_sum: wp.array(dtype=float),",
            "    normal_sum: wp.array(dtype=float),\n    cache: PairCache,",
        )
        marker = "    step = step_index[0]"
        condition = "not use_cache" if cached else "use_cache"
        guard = """    use_cache = (cache.filled[i] != 0 and cache.count[i] <= cache.ids.shape[1]
                 and 2.0 * cache.drift[0] < 1.5 * radius - 1.e-7)
"""
        kernel = kernel.replace(
            marker, guard + f"    if {condition}:\n        return\n" + marker
        )
        if cached:
            kernel = kernel.replace(
                "    for k in wp.hash_grid_query(neighbors, x[i], reach):",
                """    if i == 0:
        wp.atomic_add(cache.used_steps, 0, 1)
    for entry in range(cache.count[i]):
        k = cache.ids[i, entry]""",
            )
        kernels.append(kernel)
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / "reference_friction.py"
    path.write_text(
        friction[:start] + CACHE_KERNELS + "\n".join(kernels) + friction[end:]
    )
    spec = importlib.util.spec_from_file_location("reference_friction", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_friction"] = module
    spec.loader.exec_module(module)
    reference = reference.replace(
        "from reference_friction import (",
        "from reference_friction import (\n    PairCache, rebuild_candidates, cached_pairs, cache_speed_bound,",
    )
    marker = "        self.neighbors.build(p.x, 2.1 * p.radius)"
    init = """        self.pair_cache = cache = PairCache()
        cache.centers = zeros(len(xyz), wp.vec3)
        cache.count = zeros(len(xyz), int)
        cache.filled = zeros(len(xyz), int)
        cache.ids = zeros((len(xyz), 64), int)
        cache.drift = zeros(1)
        cache.largest_row = zeros(1, int)
        cache.used_steps = zeros(1, int)
"""
    reference = reference.replace(marker, init + marker, 1)
    start = reference.index("            wp.launch(speed_bound,")
    end = reference.index("        wp.launch(\n            scatter,", start)
    block = reference[start:end]
    count = block.count("            wp.launch(\n                material_pairs,")
    if count != 1:
        raise ValueError("Unexpected reference pair launch")
    reference = (
        reference[:start]
        + """            cache = self.pair_cache
            cache.drift.zero_()
            wp.launch(rebuild_candidates, len(p.x), [cache, r.step, p.x, self.neighbors.id, p.radius], device=self.device)
            wp.launch(cache_speed_bound, len(p.x), [p.v, h.max_speed, p.x, r.dt, cache], device=self.device)
            pair_args = [h, r.step, p.x, p.rest, p.v, p.side, self.neighbors.id, p.radius, p.mass,
                         r.dt, r.normal_scale, log.pair_impulse, cache]
            wp.launch(material_pairs, len(p.x), pair_args, device=self.device)
            wp.launch(cached_pairs, len(p.x), pair_args, device=self.device)
"""
        + reference[end:]
    )
    return reference
