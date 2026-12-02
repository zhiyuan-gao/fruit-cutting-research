"""Regression for a cut reaching one end of a shared material-grid support."""
import numpy as np
from mpm_cutting.cut_stencil import CutStencil


def main():
    # A square of four material samples can share velocity around a crack tip.
    # An intact graph edge must share every common reference node at both ends.
    indices = np.tile(np.arange(27, dtype=np.int32), (4, 1))
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    anchor = np.zeros(108, dtype=np.int32)
    anchor[0] = 1
    grid = CutStencil(indices, anchor, 27, edges)
    intact = np.ones(4, bool)
    grid.update(intact)
    for i, groups in [(0, 1), (2, 2), (1, 3)]:
        intact[i] = False
        grid.update(intact, [i])
        for a, b in edges[intact]:
            np.testing.assert_array_equal(grid.slots[a], grid.slots[b])
        for j in range(27):
            assert len(np.unique(grid.slots[:, j])) == groups
            np.testing.assert_array_equal(grid.anchor[grid.slots[:, j]], np.full(4, anchor[j]))
    before = grid.slots.copy()
    grid.update(intact)
    np.testing.assert_array_equal(before, grid.slots)
    # The body can remain connected around the tip outside a particular node.
    # Only the node whose support loses its last local path may split.
    indices[2:] += 1
    grid = CutStencil(indices, np.zeros(110,np.int32), 28, edges)
    intact[:] = True
    grid.update(intact)
    intact[0] = False
    grid.update(intact, [0])
    assert grid.slots[0,0] != grid.slots[1,0]
    assert grid.slots[0,1] == grid.slots[1,1] == grid.slots[2,0]
    print("Intact bonds share all common nodes. Opposite cut faces have independent nodes.")


if __name__ == "__main__":
    main()
