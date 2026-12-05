"""The block play set of the P2P tasks spec (section 2), drawn the way their Play draws its objects.

Their ``generate_handle_head_urdfs`` (isaacsimenvs/tasks/play/utils/generate_objects.py) seeds NumPy
with 42, then per size distribution draws handle densities, head densities (none for a headless
type), handle scales, head scales (none), and finally shuffles the pool. The block set is one
headless cuboid distribution, so the same calls with the spec's ranges give the same 1,000 blocks
as their code would with a ``block`` distribution of 1,000 per type.

Spec (P2P tasks spec sections 1-2): length 60-160 mm, width 30-70 mm, height 30-70 mm, each uniform;
1,000 blocks, seed 42, pool shuffle. Mass (12-05, his word): what the block's print would weigh, PLA
1,240 kg/m^3 with a 0.8 mm shell and an infill f uniform 10-15 % per block, i.e. an effective density
1,240 x (s + f (1 - s)) with s = 0.0008 x area / volume, and a solid box's inertia at that density. The
infill is drawn where their code draws the handle density (the same call, so the sizes don't change).
Before 12-05: density uniform 300-500 kg/m^3 (``density_range`` with ``infill_range=None``, still accepted).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OBJECT_BASE_SIZE = 0.04  # their reward-space normalisation (generate_objects._OBJECT_BASE_SIZE)
PLA_DENSITY = 1240.0  # kg/m^3, datasheet (tasks spec 1)
PRINT_SHELL = 0.0008  # m: 2 walls and the top and bottom layers, a slicer default (tasks spec 1)


def printed_density(area, volume, infill, rho=PLA_DENSITY, shell=PRINT_SHELL):
    """Tasks spec 1: the effective density of a print, rho x (s + f (1 - s)), s = shell x area / volume."""
    s = shell * np.asarray(area) / np.asarray(volume)
    return rho * (s + np.asarray(infill) * (1.0 - s))


@dataclass(frozen=True)
class BlockPool:
    sizes: np.ndarray  # (n, 3) m, x long
    densities: np.ndarray  # (n,) kg/m^3
    masses: np.ndarray  # (n,) kg
    inertias: np.ndarray  # (n, 3) principal moments about the centre, kg m^2
    infills: np.ndarray | None = None  # (n,) the print's infill fraction (None: a density range was drawn)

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
    infill_range=(0.10, 0.15),
) -> BlockPool:
    """With ``infill_range`` (the default since 12-05) each block weighs its print; with ``infill_range=None``
    the density is drawn from ``density_range`` as before."""
    np.random.seed(seed)
    if infill_range is None:
        draw = np.random.uniform(density_range[0], density_range[1], size=n)  # handle densities
    else:
        draw = np.random.uniform(infill_range[0], infill_range[1], size=n)  # infills, at the same call
    sizes = np.random.uniform(size_min, size_max, size=(n, 3))  # handle scales
    if shuffle:
        idx = np.arange(n)
        np.random.shuffle(idx)
        sizes, draw = sizes[idx], draw[idx]
    lx, ly, lz = sizes[:, 0], sizes[:, 1], sizes[:, 2]
    if infill_range is None:
        densities, infills = draw, None
    else:
        infills = draw
        densities = printed_density(2.0 * (lx * ly + ly * lz + lx * lz), lx * ly * lz, infills)
    masses = densities * lx * ly * lz
    inertias = np.stack(
        (
            masses * (ly**2 + lz**2) / 12.0,
            masses * (lx**2 + lz**2) / 12.0,
            masses * (lx**2 + ly**2) / 12.0,
        ),
        axis=-1,
    )
    return BlockPool(sizes=sizes, densities=densities, masses=masses, inertias=inertias, infills=infills)
