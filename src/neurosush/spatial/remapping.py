"""Grid-place remapping measures and grid geometry estimation.

Implements the remapping analyses from Whittington et al. 2020 (TEM),
supplementary pages e11-e13 (2020 PDF p.27-29): the gridAtPlace and minDist
measures of preserved place-cell-grid-cell relationships across environments,
a permutation null, grid geometry (scale, orientation, phase) estimation from
rate maps, and a cross-environment correlation-structure measure.

Deviations:
- The paper fits ideal grids (Stemler et al. 2015, Eq. 6) to define grid peaks
  and scale; that idealized-grid fit is NOT implemented here. Grid peaks are
  local maxima of the rate map and the scale is the mean distance of the first
  ring of spatial-autocorrelogram peaks. The paper computes minDist only with
  fitted idealized grids (to cells with grid score 0.8); here minDist uses
  rate-map local maxima.
- The paper's permutation null permutes the place-cell peak and recomputes the
  measure (2020 PDF p.29); here the peak of environment B is permuted (the
  paper does not state which environment is permuted).
- The paper reports grid scale and orientation "as in Barry et al. (2012)"
  without giving the estimator; here scale, orientation and phase are estimated
  from the spatial autocorrelogram and rate-map peaks (see grid_geometry).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from neurosush.spatial.gridness import spatial_autocorrelogram


@dataclass(frozen=True)
class GridGeometry:
    """Estimated grid geometry: scale in bins, orientation in radians, phase in [0, 1)^2.

    orientation is a 6-fold fit and is only meaningful for a hexagonal lattice
    (n_ring == 6); n_ring is the number of first-ring autocorrelogram peaks.
    """

    scale: float
    orientation: float
    phase: torch.Tensor
    n_ring: int


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    """NaN-masked Pearson correlation; NaN if fewer than 3 pairs or zero variance."""
    finite = torch.isfinite(x) & torch.isfinite(y)
    if int(finite.sum()) < 3:
        return math.nan
    xf = x[finite] - x[finite].mean()
    yf = y[finite] - y[finite].mean()
    denom = xf.norm() * yf.norm()
    if denom < 1e-12:
        return math.nan
    return float((xf * yf).sum() / denom)


def grid_peaks(rate: torch.Tensor, *, threshold: float = 0.5, margin: int = 1) -> torch.Tensor:
    """Local maxima of a rate map, as (n, 2) (x, y) positions in bin coordinates.

    A bin is a peak if it is >= all eight neighbours and > threshold * max(rate).
    Bins within `margin` of the edge are excluded; NaN bins are ignored.
    """
    r = rate.detach().cpu().double()
    if r.ndim != 2 or min(r.shape) < 3:
        raise ValueError(f"rate must be a 2D map at least 3x3, got shape {tuple(r.shape)}")
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if margin < 0:
        raise ValueError(f"margin must be nonnegative, got {margin}")
    h, w = r.shape
    if not torch.isfinite(r).any():
        return torch.empty((0, 2), dtype=torch.float64)
    masked = torch.where(torch.isfinite(r), r, torch.full_like(r, float("-inf")))
    pad = F.pad(masked, (1, 1, 1, 1), value=float("-inf"))
    neighbours = torch.stack(
        [pad[i : i + h, j : j + w] for i in (0, 1, 2) for j in (0, 1, 2) if not (i == 1 and j == 1)]
    )
    is_max = (masked >= neighbours).all(0) & (masked > threshold * masked.max())
    if margin > 0:
        is_max[:margin, :] = False
        is_max[-margin:, :] = False
        is_max[:, :margin] = False
        is_max[:, -margin:] = False
    ys, xs = torch.nonzero(is_max, as_tuple=True)
    return torch.stack((xs.double(), ys.double()), -1)


def place_peaks(maps: torch.Tensor) -> torch.Tensor:
    """Location of the maximum of each rate map, as (n, 2) (x, y) bin coordinates.

    maps is (n_cells, H, W); the peak of each map is the bin with the largest
    finite value (ties broken by the first bin in row-major order). A map with
    no finite value gives a NaN peak.
    """
    m = maps.detach().cpu().double()
    if m.ndim != 3:
        raise ValueError(f"maps must be (n_cells, H, W), got shape {tuple(m.shape)}")
    _, _, w = m.shape
    masked = torch.where(torch.isfinite(m), m, torch.full_like(m, float("-inf")))
    flat = masked.flatten(1)
    idx = flat.argmax(1)
    y = (idx // w).double()
    x = (idx % w).double()
    peaks = torch.stack((x, y), -1)
    peaks[~torch.isfinite(flat.max(1).values)] = float("nan")
    return peaks


def border_mask(
    peaks_a: torch.Tensor,
    peaks_b: torch.Tensor,
    shape: tuple[int, int],
    *,
    fraction: float = 0.1,
) -> torch.Tensor:
    """Boolean mask of place cells whose peak is interior in BOTH environments.

    A place cell passes if its peak in environment A and its peak in
    environment B are each farther than `fraction` of the environment width
    from every border (2020 PDF p.28). shape is (H, W) in bins; the width is
    min(H, W). Returns (n_place,) of booleans.
    """
    pa, pb = peaks_a.detach().cpu().double(), peaks_b.detach().cpu().double()
    if pa.ndim != 2 or pa.shape[1] != 2 or pb.shape != pa.shape:
        raise ValueError(
            f"peaks must be (n_place, 2) and equal, got {tuple(pa.shape)}, {tuple(pb.shape)}"
        )
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError(f"shape must be (H, W) with positive entries, got {shape}")
    if not 0 <= fraction < 0.5:
        raise ValueError(f"fraction must be in [0, 0.5), got {fraction}")
    h, w = shape
    margin = fraction * min(h, w)

    def _interior(peaks: torch.Tensor) -> torch.Tensor:
        x, y = peaks[:, 0], peaks[:, 1]
        return (x > margin) & (x < w - 1 - margin) & (y > margin) & (y < h - 1 - margin)

    return _interior(pa) & _interior(pb)


def grid_at_place(
    grid_a: torch.Tensor,
    grid_b: torch.Tensor,
    peaks_a: torch.Tensor,
    peaks_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid-cell rate at each place peak, per environment, as (X, Y) of (n_grid, n_place).

    X[g, p] is grid_a[g] sampled at place peak p of environment A; Y[g, p] is
    grid_b[g] at the corresponding peak of environment B. Peaks are (n_place, 2)
    (x, y) bin coordinates; grid maps are (n_grid, H, W). Out-of-range or NaN
    samples are NaN.
    """
    ga, gb = grid_a.detach().cpu().double(), grid_b.detach().cpu().double()
    pa, pb = peaks_a.detach().cpu().double(), peaks_b.detach().cpu().double()
    if ga.ndim != 3 or gb.ndim != 3 or ga.shape != gb.shape:
        raise ValueError(
            f"grid maps must be (n_grid, H, W) and equal, got {tuple(ga.shape)}, {tuple(gb.shape)}"
        )
    if pa.ndim != 2 or pa.shape[1] != 2 or pb.shape != pa.shape:
        raise ValueError(
            f"peaks must be (n_place, 2) and equal, got {tuple(pa.shape)}, {tuple(pb.shape)}"
        )
    n_grid, h, w = ga.shape
    xa, ya = pa[:, 0].long(), pa[:, 1].long()
    xb, yb = pb[:, 0].long(), pb[:, 1].long()
    # NaN casts to an arbitrary integer, so test the peaks before casting
    in_a = torch.isfinite(pa).all(1) & (xa >= 0) & (xa < w) & (ya >= 0) & (ya < h)
    in_b = torch.isfinite(pb).all(1) & (xb >= 0) & (xb < w) & (yb >= 0) & (yb < h)
    xa_c, ya_c = xa.clamp(0, w - 1), ya.clamp(0, h - 1)
    xb_c, yb_c = xb.clamp(0, w - 1), yb.clamp(0, h - 1)
    g = torch.arange(n_grid)[:, None]
    out_a = ga[g, ya_c[None, :], xa_c[None, :]]
    out_b = gb[g, yb_c[None, :], xb_c[None, :]]
    out_a = torch.where(in_a[None, :], out_a, torch.full_like(out_a, float("nan")))
    out_b = torch.where(in_b[None, :], out_b, torch.full_like(out_b, float("nan")))
    return out_a, out_b


def min_dist(
    grid_a: torch.Tensor,
    grid_b: torch.Tensor,
    peaks_a: torch.Tensor,
    peaks_b: torch.Tensor,
    scales: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance from each place peak to the nearest grid peak, normalised by scale.

    X[g, p] is the Euclidean distance (bins) from place peak p of environment A
    to the nearest local maximum of grid g, divided by scales[g]; Y is the same
    for environment B. Returns (X, Y), each (n_grid, n_place). A grid with no
    peaks gives NaN.
    """
    ga, gb = grid_a.detach().cpu().double(), grid_b.detach().cpu().double()
    pa, pb = peaks_a.detach().cpu().double(), peaks_b.detach().cpu().double()
    sc = scales.detach().cpu().double()
    if ga.ndim != 3 or gb.ndim != 3 or ga.shape != gb.shape:
        raise ValueError(
            f"grid maps must be (n_grid, H, W) and equal, got {tuple(ga.shape)}, {tuple(gb.shape)}"
        )
    if pa.ndim != 2 or pa.shape[1] != 2 or pb.shape != pa.shape:
        raise ValueError(
            f"peaks must be (n_place, 2) and equal, got {tuple(pa.shape)}, {tuple(pb.shape)}"
        )
    if sc.shape != (ga.shape[0],):
        raise ValueError(f"scales must have shape (n_grid,), got {tuple(sc.shape)}")
    if (sc <= 0).any():
        raise ValueError(f"scales must be positive, got {sc.tolist()}")

    def _dist(grid: torch.Tensor, peaks: torch.Tensor) -> torch.Tensor:
        out = torch.full((grid.shape[0], peaks.shape[0]), float("nan"), dtype=torch.float64)
        for g in range(grid.shape[0]):
            gp = grid_peaks(grid[g], threshold=threshold)
            if gp.numel() == 0:
                continue
            d = torch.sqrt(((peaks[:, None, :] - gp[None, :, :]) ** 2).sum(-1)).min(1).values
            out[g] = d / sc[g]
        return out

    return _dist(ga, pa), _dist(gb, pb)


def preserved_correlation(x: torch.Tensor, y: torch.Tensor) -> float:
    """Across-environment Pearson correlation of a gridAtPlace or minDist measure.

    x and y are the (n_grid, n_place) values in environments A and B; the
    correlation is taken over all flattened pairs (the paper's gridAtPlace /
    minDist statistic). NaN pairs are excluded; NaN if fewer than 3 pairs.
    """
    xf, yf = x.detach().cpu().double(), y.detach().cpu().double()
    if xf.shape != yf.shape:
        raise ValueError(f"x and y must have equal shape, got {tuple(xf.shape)}, {tuple(yf.shape)}")
    return _pearson(xf.flatten(), yf.flatten())


def permutation_null(
    grid_a: torch.Tensor,
    grid_b: torch.Tensor,
    peaks_a: torch.Tensor,
    peaks_b: torch.Tensor,
    *,
    measure: str = "grid_at_place",
    variant: str = "other_cell",
    scales: torch.Tensor | None = None,
    n_permutations: int = 5000,
    seed: int = 0,
    border_fraction: float = 0.0,
) -> torch.Tensor:
    """Null distribution of the across-environment correlation.

    Permutation null of the paper (2020 PDF p.29): the place-cell peak of
    environment B is permuted and the measure is recomputed, breaking the
    place-grid pairing while keeping the marginal distributions. Two variants:
    "other_cell" gives every place cell another recorded cell's peak (a random
    permutation with no cell left in place; other animals are not supported); "random"
    draws each new peak uniformly over the
    bins, restricted to bins farther than `border_fraction` of the environment
    width from every border (the paper's "still passing our pre-processing
    steps"). The paper does not state which environment is permuted; here
    environment B is permuted. Returns (n_permutations,) of null correlations.
    The paper uses 5000 permutations; the count is a parameter. Same seed gives
    a bit-identical result.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")
    if measure not in ("grid_at_place", "min_dist"):
        raise ValueError(f"measure must be 'grid_at_place' or 'min_dist', got {measure!r}")
    if variant not in ("other_cell", "random"):
        raise ValueError(f"variant must be 'other_cell' or 'random', got {variant!r}")
    if not 0 <= border_fraction < 0.5:
        raise ValueError(f"border_fraction must be in [0, 0.5), got {border_fraction}")
    ga, gb = grid_a.detach().cpu().double(), grid_b.detach().cpu().double()
    pa, pb = peaks_a.detach().cpu().double(), peaks_b.detach().cpu().double()
    if ga.ndim != 3 or gb.ndim != 3 or ga.shape != gb.shape:
        raise ValueError(
            f"grid maps must be (n_grid, H, W) and equal, got {tuple(ga.shape)}, {tuple(gb.shape)}"
        )
    if pa.ndim != 2 or pa.shape[1] != 2 or pb.shape != pa.shape:
        raise ValueError(
            f"peaks must be (n_place, 2) and equal, got {tuple(pa.shape)}, {tuple(pb.shape)}"
        )
    if measure == "min_dist" and scales is None:
        raise ValueError("scales is required for measure='min_dist'")

    def _measure(pb_new: torch.Tensor) -> float:
        if measure == "grid_at_place":
            x, y = grid_at_place(ga, gb, pa, pb_new)
        else:
            x, y = min_dist(ga, gb, pa, pb_new, scales)  # type: ignore[arg-type]
        return preserved_correlation(x, y)

    n_place = pa.shape[0]
    if variant == "other_cell" and n_place < 2:
        raise ValueError(f"variant 'other_cell' needs at least 2 place cells, got {n_place}")
    h, w = ga.shape[1], ga.shape[2]
    generator = torch.Generator().manual_seed(seed)
    if variant == "random":
        # same interior as border_mask: strictly farther than the margin from both edges
        margin = border_fraction * min(h, w)
        ys = torch.arange(h, dtype=torch.float64)
        xs = torch.arange(w, dtype=torch.float64)
        ys = ys[(ys > margin) & (ys < h - 1 - margin)]
        xs = xs[(xs > margin) & (xs < w - 1 - margin)]
        if ys.numel() == 0 or xs.numel() == 0:
            raise ValueError(f"border_fraction {border_fraction} leaves no bins in a {h}x{w} map")
    null = torch.empty(n_permutations, dtype=torch.float64)
    for i in range(n_permutations):
        if variant == "other_cell":
            pb_new = pb[_derangement(n_place, generator)]
        else:
            pb_new = torch.stack(
                (
                    xs[torch.randint(0, xs.numel(), (n_place,), generator=generator)],
                    ys[torch.randint(0, ys.numel(), (n_place,), generator=generator)],
                ),
                -1,
            )
        null[i] = _measure(pb_new)
    return null


_MIN_RING_CORRELATION = 0.1


def _derangement(n: int, generator: torch.Generator) -> torch.Tensor:
    """A uniform permutation that leaves no index in place (n >= 2)."""
    identity = torch.arange(n)
    while True:
        order = torch.randperm(n, generator=generator)
        if not (order == identity).any():
            return order


def _sac_first_ring(sac: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Distances and angles (rad) of the first ring of SAC local maxima.

    The first ring is the set of local maxima above _MIN_RING_CORRELATION (our
    choice, not a value from the paper) whose distance from the SAC
    centre is within [0.7, 1.3] of the nearest such maximum.
    """
    cy, cx = h - 1, w - 1
    ys, xs = torch.meshgrid(torch.arange(sac.shape[0]), torch.arange(sac.shape[1]), indexing="ij")
    dy = ys.double() - cy
    dx = xs.double() - cx
    dist = torch.sqrt(dx**2 + dy**2)
    ang = torch.atan2(dy, dx)
    pad = F.pad(sac, (1, 1, 1, 1))
    neighbours = torch.stack(
        [
            pad[i : i + sac.shape[0], j : j + sac.shape[1]]
            for i in (0, 1, 2)
            for j in (0, 1, 2)
            if not (i == 1 and j == 1)
        ]
    )
    neighbours = torch.where(
        torch.isfinite(neighbours), neighbours, torch.full_like(neighbours, float("-inf"))
    )
    # a repeat of the pattern correlates clearly; near-zero bumps are rounding noise
    is_max = (sac >= neighbours).all(0) & torch.isfinite(sac) & (sac > _MIN_RING_CORRELATION)
    is_max[cy, cx] = False
    d = dist[is_max]
    if d.numel() == 0:
        return torch.empty(0), torch.empty(0)
    d0 = d.min()
    ring = is_max & (dist >= 0.7 * d0) & (dist <= 1.3 * d0)
    rys, rxs = torch.nonzero(ring, as_tuple=True)
    return dist[rys, rxs], ang[rys, rxs]


def _circular_mean(values: torch.Tensor) -> float:
    """Mean of values in [0, 1) on the unit circle, returned in [0, 1)."""
    a = 2 * math.pi * values
    return float(torch.atan2(torch.sin(a).sum(), torch.cos(a).sum()) / (2 * math.pi)) % 1.0


def grid_geometry(rate: torch.Tensor, *, peak_threshold: float = 0.5) -> GridGeometry:
    """Estimate grid scale, orientation and spatial phase from a rate map.

    Scale is the mean distance of the first ring of spatial-autocorrelogram
    local maxima (in bins). Orientation is a 6-fold fit to those peak angles
    (radians, meaningful only for a hexagonal lattice, n_ring == 6). Phase is
    the circular mean, in [0, 1)^2, of the lattice coordinates
    A^-1 * peak mod 1 of the rate-map peaks, where A is the hexagonal basis
    (scale, orientation) with e1 at `orientation` and e2 60 degrees further
    (the convention of neurosush.htm.grid_cells.hexagonal_rate).

    Shapes/Units:
        rate: (H, W) rate map in bins; scale in bins; orientation in radians;
        phase in [0, 1)^2.
    """
    r = rate.detach().cpu().double()
    if r.ndim != 2 or min(r.shape) < 4:
        raise ValueError(f"rate must be a 2D map at least 4x4, got shape {tuple(r.shape)}")
    if not torch.isfinite(r).any():
        raise ValueError("rate has no finite values")
    h, w = r.shape
    sac = spatial_autocorrelogram(r)
    dist, ang = _sac_first_ring(sac, h, w)
    if dist.numel() < 3:
        raise ValueError(f"need at least three first-ring SAC peaks, found {int(dist.numel())}")
    scale = float(dist.mean())
    orientation = float(torch.atan2(torch.sin(6 * ang).sum(), torch.cos(6 * ang).sum()) / 6)
    e1 = torch.tensor([math.cos(orientation), math.sin(orientation)], dtype=torch.float64)
    e2 = torch.tensor(
        [math.cos(orientation + math.pi / 3), math.sin(orientation + math.pi / 3)],
        dtype=torch.float64,
    )
    basis = scale * torch.stack((e1, e2), -1)
    inverse = torch.linalg.inv(basis)
    peaks = grid_peaks(r, threshold=peak_threshold)
    if peaks.numel() == 0:
        raise ValueError("no rate-map peaks found")
    phis = torch.remainder(peaks @ inverse.T, 1.0)
    phase = torch.tensor(
        [_circular_mean(phis[:, 0]), _circular_mean(phis[:, 1])], dtype=torch.float64
    )
    return GridGeometry(scale, orientation, phase, int(dist.numel()))


def _rate_map_correlation_matrix(maps: torch.Tensor) -> torch.Tensor:
    """Pairwise Pearson correlation of rate maps, (n_cells, n_cells).

    Each map is (H, W); the correlation is taken over the finite bins of the
    two maps. NaN where a pair has fewer than 3 finite bins or zero variance.
    """
    n = maps.shape[0]
    out = torch.full((n, n), float("nan"), dtype=torch.float64)
    for i in range(n):
        for j in range(i, n):
            a, b = maps[i].flatten(), maps[j].flatten()
            c = _pearson(a, b)
            out[i, j] = c
            out[j, i] = c
    return out


def correlation_structure(
    maps_a: torch.Tensor,
    maps_b: torch.Tensor,
) -> float:
    """Correlation of the within-module rate-map correlation structure across environments.

    For the cells of one module, build the pairwise rate-map correlation matrix
    in environment A and in environment B, then correlate the upper triangle of
    one with the upper triangle of the other (the paper's grid-cell
    correlation-structure statistic, 2020 PDF p.29). maps_a and maps_b are
    (n_cells, H, W) with the same cells in the same order. NaN if fewer than 3
    comparable pairs.
    """
    ma, mb = maps_a.detach().cpu().double(), maps_b.detach().cpu().double()
    if ma.ndim != 3 or mb.ndim != 3 or ma.shape != mb.shape:
        raise ValueError(
            f"maps must be (n_cells, H, W) and equal, got {tuple(ma.shape)}, {tuple(mb.shape)}"
        )
    if ma.shape[0] < 2:
        raise ValueError(f"need at least two cells, got {ma.shape[0]}")
    ca = _rate_map_correlation_matrix(ma)
    cb = _rate_map_correlation_matrix(mb)
    iu = torch.triu_indices(ma.shape[0], ma.shape[0], offset=1)
    return _pearson(ca[iu], cb[iu])
