"""The block play set of the P2P tasks spec (section 2), drawn the way their Play draws its objects.

Their ``generate_handle_head_urdfs`` (isaacsimenvs/tasks/play/utils/generate_objects.py) seeds NumPy
with 42, then per size distribution draws handle densities, head densities (none for a headless
type), handle scales, head scales (none), and finally shuffles the pool. The block set is one
headless cuboid distribution, so the same calls with the spec's ranges give the same 1,000 blocks
as their code would with a ``block`` distribution of 1,000 per type.

Spec (P2P tasks spec section 2): length 60-160 mm, width 30-70 mm, height 30-70 mm, each uniform;
density uniform 300-500 kg/m^3; 1,000 blocks, seed 42, pool shuffle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OBJECT_BASE_SIZE = 0.04  # their reward-space normalisation (generate_objects._OBJECT_BASE_SIZE)


@dataclass(frozen=True)
class BlockPool:
    sizes: np.ndarray  # (n, 3) m, x long
    densities: np.ndarray  # (n,) kg/m^3
    masses: np.ndarray  # (n,) kg
    inertias: np.ndarray  # (n, 3) principal moments about the centre, kg m^2

    @property
    def scales_normalized(self) -> np.ndarray:
        """What their env stores per env (``object_scales_normalized``): size / object_base_size."""
        return self.sizes / OBJECT_BASE_SIZE

    def __len__(self) -> int:
        return len(self.sizes)


def block_pool(
    n: int = 1000,
    seed: int = 42,
    size_min=(0.06, 0.03, 0.03),
    size_max=(0.16, 0.07, 0.07),
    density_range=(300.0, 500.0),
    shuffle: bool = True,
) -> BlockPool:
    np.random.seed(seed)
    densities = np.random.uniform(density_range[0], density_range[1], size=n)  # handle densities
    sizes = np.random.uniform(size_min, size_max, size=(n, 3))  # handle scales
    if shuffle:
        idx = np.arange(n)
        np.random.shuffle(idx)
        sizes, densities = sizes[idx], densities[idx]
    lx, ly, lz = sizes[:, 0], sizes[:, 1], sizes[:, 2]
    masses = densities * lx * ly * lz
    inertias = np.stack(
        (
            masses * (ly**2 + lz**2) / 12.0,
            masses * (lx**2 + lz**2) / 12.0,
            masses * (lx**2 + ly**2) / 12.0,
        ),
        axis=-1,
    )
    return BlockPool(sizes=sizes, densities=densities, masses=masses, inertias=inertias)
