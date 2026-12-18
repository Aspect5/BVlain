"""Accelerated C++17 BVSE and percolation backend for BVlain."""

import numpy as np
from ase.build import make_supercell
from scipy.spatial import cKDTree

try:
    from . import _bvfast
    from .core import Lain as Stock
    from .potentials import BVSEPotential
except ImportError:
    import _bvfast
    from bvlain import Lain as Stock
    from bvlain.potentials import BVSEPotential


def _parameters(model, atoms, f):
    data = atoms.arrays
    q = data["oxi_states"]
    charge = np.where(q * model.q_mi > 0, q, 0)
    factor = 14.4 * (model.q_mi * charge / np.sqrt(model.n_mi * data["n"]))
    return np.column_stack(
        (
            atoms.positions,
            data["alpha"],
            data["r_min"],
            data["d0"],
            factor,
            f * (model.rc_mi + data["r_c"]),
        )
    )


def _quantize(value, encut):
    lo, hi, result = np.float64(0), np.float64(encut), np.inf
    while hi - lo > 0.01:
        probe = (lo + hi) / 2
        if value < probe:
            hi = probe
            result = round(probe, 4)
        else:
            lo = probe
    return result


class Lain(Stock):
    """Use BVlain's mesh, image convention, k limit and public barrier bins."""

    def _ties(self, rows, f):
        # cKDTree's selection among ties at the kth distance affects mixed sites.
        d, ids = cKDTree(self.supercell.positions).query(
            self.sites[rows], k=self.k, distance_upper_bound=self.r_cut, workers=1
        )
        r, depth, alpha, q, rc, n = (
            self._get_array(key)[ids]
            for key in ("r_min", "d0", "alpha", "oxi_states", "r_c", "n")
        )
        q = np.where(q * self.q_mi > 0, q, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            morse = BVSEPotential.Morse(d, r, depth, alpha)
            coul = BVSEPotential.Coulomb(
                d, self.q_mi, q, self.rc_mi, rc, self.n_mi, n, f=f
            )
        return np.nan_to_num(morse).sum(axis=1) + np.nan_to_num(coul).sum(axis=1)

    def bvse_distribution(
        self,
        mobile_ion=None,
        r_cut=10,
        resolution=0.2,
        k=100,
        f=0.74,
        use_softbv_covalent_radii=False,
    ):
        if k < 2 or f <= 0 or min(resolution, r_cut) <= 0:
            raise ValueError("require k >= 2 and positive f, resolution and cutoff")
        self.k, self.r_cut, self.resolution = k, r_cut, resolution
        self._get_params(mobile_ion, use_softbv_covalent_radii)
        scale = self._scale_cell(self.atoms.cell, r_cut)
        self.supercell = make_supercell(self.atoms, scale)
        shift = (np.diag(scale) - 1) / 2
        self._cartesian_sites(self._mesh(resolution, shift.tolist()))
        params = _parameters(self, self.supercell, f)
        field, self.counts, rows = _bvfast.field(
            self.sites, self.size[-1], params, r_cut, k
        )
        self.ties = len(rows)
        for start in range(0, self.ties, 2048):
            sub = rows[start : start + 2048]
            field[sub] = self._ties(sub, f)
        self.distribution = field
        self.data = field.reshape(self.size)
        return self.data

    def percolation_barriers(self, encut=10.0, n_jobs=1, backend="threading"):
        self.n_jobs, self.backend = n_jobs, backend
        self.fallback = False
        if not np.isfinite(encut):
            raise ValueError("finite cutoff required")
        # Stock joins only face counterparts at the outer seams of its 2x2x2
        # tile. The torus is equivalent if these masks agree at all probes.
        low = self.data.min()
        step = float(encut)
        while step > 0.01:
            step *= 0.5
        if step <= 0:
            return {f"E_{d}D": np.inf for d in (1, 2, 3)}
        for axis in range(3):
            a, b = self.data.take([0, -1], axis=axis).swapaxes(0, axis)
            x, y = (np.floor(np.minimum(t - low, encut) / step) for t in (a, b))
            if not np.array_equal(x, y):
                self.fallback = True
                return super().percolation_barriers(encut, n_jobs, backend)
        exact = _bvfast.barriers(self.data, encut, True, 26)
        return {f"E_{d}D": _quantize(x, encut) for d, x in enumerate(exact, 1)}
