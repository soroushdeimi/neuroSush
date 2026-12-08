"""Tests for grid-place remapping measures and grid geometry estimation."""

from __future__ import annotations

import math

import pytest
import torch

from neurosush.htm.grid_cells import hexagonal_rate
from neurosush.spatial import remapping
from neurosush.spatial.gridness import gridness
from neurosush.spatial.remapping import (
    border_mask,
    correlation_structure,
    grid_at_place,
    grid_geometry,
    grid_peaks,
    min_dist,
    permutation_null,
    place_peaks,
    preserved_correlation,
)


def _map(
    scale: float, orientation: float, offset: tuple[float, float], size: int = 48
) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(size, dtype=torch.float64),
        torch.arange(size, dtype=torch.float64),
        indexing="ij",
    )
    return hexagonal_rate(
        torch.stack((x, y), -1), scale=scale, orientation=orientation, offset=offset
    )


class TestRemapping:
    @pytest.fixture(autouse=True)
    def _single_thread(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        yield
        torch.set_num_threads(threads)

    def test_grid_at_place_hand_values(self):
        grid_a = _map(12.0, 0.3, (5.0, 7.0))[None]
        grid_b = _map(12.0, 0.3, (5.0, 7.0))[None]
        peaks_a = torch.tensor([[10.0, 12.0], [20.0, 25.0]])
        peaks_b = torch.tensor([[10.0, 12.0], [20.0, 25.0]])
        x, y = grid_at_place(grid_a, grid_b, peaks_a, peaks_b)
        # X[g, p] is grid_a[g] sampled at (x, y) = (10, 12), i.e. row 12, column 10.
        assert float(x[0, 0]) == pytest.approx(float(grid_a[0, 12, 10]))
        assert float(x[0, 1]) == pytest.approx(float(grid_a[0, 25, 20]))
        assert torch.equal(x, y)

    def test_grid_at_place_preserved_high_shuffled_low(self):
        scales = [12.0, 10.0, 14.0]
        orients = [0.3, 0.0, 1.0]
        offsets = [(5.0, 7.0), (3.0, 4.0), (2.0, 9.0)]
        shift = torch.tensor([5.0, 3.0])
        grid_a = torch.stack(
            [_map(s, o, off) for s, o, off in zip(scales, orients, offsets, strict=True)]
        )
        grid_b = torch.stack(
            [
                _map(s, o, (off[0] + shift[0], off[1] + shift[1]))
                for s, o, off in zip(scales, orients, offsets, strict=True)
            ]
        )
        peaks_a = torch.tensor([[10.0, 12.0], [20.0, 25.0], [35.0, 8.0], [6.0, 30.0], [40.0, 40.0]])
        peaks_b = peaks_a + shift
        x, y = grid_at_place(grid_a, grid_b, peaks_a, peaks_b)
        assert preserved_correlation(x, y) > 0.99
        shuffled = peaks_b[torch.randperm(5, generator=torch.Generator().manual_seed(0))]
        xs, ys = grid_at_place(grid_a, grid_b, peaks_a, shuffled)
        assert preserved_correlation(xs, ys) < 0.5

    def test_min_dist_hand_value(self):
        y, x = torch.meshgrid(
            torch.arange(48, dtype=torch.float64),
            torch.arange(48, dtype=torch.float64),
            indexing="ij",
        )
        bump = torch.exp(-((x - 20.0) ** 2 + (y - 15.0) ** 2) / 8.0)
        place = torch.tensor([[10.0, 12.0]])
        x, y = min_dist(bump[None], bump[None], place, place, torch.tensor([12.0]))
        expected = math.hypot(10.0 - 20.0, 12.0 - 15.0) / 12.0
        assert float(x[0, 0]) == pytest.approx(expected, abs=1e-6)

    def test_min_dist_preserved_high_shuffled_low(self):
        shift = torch.tensor([6.0, 4.0])
        grid_a = _map(12.0, 0.3, (5.0, 7.0), 64)[None]
        grid_b = _map(12.0, 0.3, (11.0, 11.0), 64)[None]
        peaks_a = torch.tensor(
            [[15.0, 18.0], [30.0, 25.0], [45.0, 40.0], [22.0, 50.0], [50.0, 15.0]]
        )
        peaks_b = peaks_a + shift
        x, y = min_dist(grid_a, grid_b, peaks_a, peaks_b, torch.tensor([12.0]))
        assert preserved_correlation(x, y) > 0.99
        shuffled = peaks_b[torch.randperm(5, generator=torch.Generator().manual_seed(0))]
        xs, ys = min_dist(grid_a, grid_b, peaks_a, shuffled, torch.tensor([12.0]))
        assert preserved_correlation(xs, ys) < 0.5

    def test_permutation_null_below_observed_both_variants(self):
        scales = [12.0, 10.0, 14.0, 11.0]
        orients = [0.3, 0.0, 1.0, 0.7]
        offsets = [(5.0, 7.0), (3.0, 4.0), (2.0, 9.0), (8.0, 3.0)]
        shift = torch.tensor([5.0, 3.0])
        grid_a = torch.stack(
            [_map(s, o, off, 64) for s, o, off in zip(scales, orients, offsets, strict=True)]
        )
        grid_b = torch.stack(
            [
                _map(s, o, (off[0] + shift[0], off[1] + shift[1]), 64)
                for s, o, off in zip(scales, orients, offsets, strict=True)
            ]
        )
        peaks_a = torch.tensor(
            [
                [10.0, 12.0],
                [20.0, 25.0],
                [35.0, 8.0],
                [6.0, 30.0],
                [40.0, 40.0],
                [25.0, 45.0],
                [50.0, 20.0],
                [15.0, 50.0],
                [45.0, 30.0],
                [30.0, 15.0],
                [55.0, 45.0],
                [12.0, 38.0],
            ]
        )
        peaks_b = peaks_a + shift
        x, y = grid_at_place(grid_a, grid_b, peaks_a, peaks_b)
        observed = preserved_correlation(x, y)
        assert observed > 0.99
        for variant in ("other_cell", "random"):
            null = permutation_null(
                grid_a,
                grid_b,
                peaks_a,
                peaks_b,
                measure="grid_at_place",
                variant=variant,
                n_permutations=200,
                seed=1,
            )
            assert null.shape == (200,)
            assert float(null.max()) < observed
            again = permutation_null(
                grid_a,
                grid_b,
                peaks_a,
                peaks_b,
                measure="grid_at_place",
                variant=variant,
                n_permutations=200,
                seed=1,
            )
            assert torch.equal(null, again)
            other = permutation_null(
                grid_a,
                grid_b,
                peaks_a,
                peaks_b,
                measure="grid_at_place",
                variant=variant,
                n_permutations=200,
                seed=2,
            )
            assert not torch.equal(null, other)

    def test_permutation_null_min_dist_and_border(self):
        scales = [12.0, 10.0, 14.0, 11.0]
        orients = [0.3, 0.0, 1.0, 0.7]
        offsets = [(5.0, 7.0), (3.0, 4.0), (2.0, 9.0), (8.0, 3.0)]
        shift = torch.tensor([5.0, 3.0])
        grid_a = torch.stack(
            [_map(s, o, off, 64) for s, o, off in zip(scales, orients, offsets, strict=True)]
        )
        grid_b = torch.stack(
            [
                _map(s, o, (off[0] + shift[0], off[1] + shift[1]), 64)
                for s, o, off in zip(scales, orients, offsets, strict=True)
            ]
        )
        peaks_a = torch.tensor(
            [
                [10.0, 12.0],
                [20.0, 25.0],
                [35.0, 8.0],
                [6.0, 30.0],
                [40.0, 40.0],
                [25.0, 45.0],
                [50.0, 20.0],
                [15.0, 50.0],
                [45.0, 30.0],
                [30.0, 15.0],
                [55.0, 45.0],
                [12.0, 38.0],
            ]
        )
        peaks_b = peaks_a + shift
        sc = torch.tensor(scales)
        x, y = min_dist(grid_a, grid_b, peaks_a, peaks_b, sc)
        observed = preserved_correlation(x, y)
        null = permutation_null(
            grid_a,
            grid_b,
            peaks_a,
            peaks_b,
            measure="min_dist",
            variant="other_cell",
            scales=sc,
            n_permutations=200,
            seed=3,
        )
        assert float(null.max()) < observed
        # The random variant respects the border margin: with a large margin the
        # null is still computed and stays below the observed value.
        null_border = permutation_null(
            grid_a,
            grid_b,
            peaks_a,
            peaks_b,
            measure="grid_at_place",
            variant="random",
            border_fraction=0.1,
            n_permutations=100,
            seed=4,
        )
        assert null_border.shape == (100,)
        assert float(null_border.max()) < 1.0

    def test_place_peaks_and_border_mask(self):
        maps = torch.zeros(3, 6, 6)
        maps[0, 2, 3] = 5.0
        maps[1, 4, 1] = 7.0
        maps[2] = float("nan")
        peaks = place_peaks(maps)
        assert peaks[0].tolist() == [3.0, 2.0]
        assert peaks[1].tolist() == [1.0, 4.0]
        assert math.isnan(float(peaks[2, 0]))
        assert math.isnan(float(peaks[2, 1]))
        # Hand-placed peaks: cell 0 is interior in both envs at fraction 0.1;
        # cell 1 is on the left border in env A; cell 2 is on the top border in
        # env B.
        peaks_a = torch.tensor([[1.5, 3.0], [0.5, 3.0], [3.0, 3.0]])
        peaks_b = torch.tensor([[1.5, 3.0], [3.0, 3.0], [3.0, 0.5]])
        mask = border_mask(peaks_a, peaks_b, (6, 6), fraction=0.1)
        assert mask.tolist() == [True, False, False]
        # A larger fraction (margin 1.8) also excludes cell 0 (x = 1.5).
        assert border_mask(peaks_a, peaks_b, (6, 6), fraction=0.3).tolist() == [False, False, False]

    def test_grid_geometry_recovers_scale_orientation_phase(self):
        for scale, orientation, offset in [
            (12.0, 0.3, (5.0, 7.0)),
            (10.0, 0.0, (3.0, 4.0)),
            (14.0, 1.0, (2.0, 9.0)),
        ]:
            geom = grid_geometry(_map(scale, orientation, offset))
            assert geom.n_ring == 6
            assert geom.scale == pytest.approx(scale, abs=0.5)
            orientation_error = min(
                abs(math.degrees(geom.orientation) - math.degrees(orientation)),
                60.0 - abs(math.degrees(geom.orientation) - math.degrees(orientation)),
            )
            assert orientation_error < 3.0
            # Phase is the circular mean of the lattice coordinates of the peaks;
            # reconstructing the map from (scale, orientation, phase) recovers it.
            e1 = torch.tensor(
                [math.cos(geom.orientation), math.sin(geom.orientation)], dtype=torch.float64
            )
            e2 = torch.tensor(
                [
                    math.cos(geom.orientation + math.pi / 3),
                    math.sin(geom.orientation + math.pi / 3),
                ],
                dtype=torch.float64,
            )
            basis = geom.scale * torch.stack((e1, e2), -1)
            offset_recon = basis @ geom.phase
            recon = _map(geom.scale, geom.orientation, tuple(offset_recon.tolist()))
            original = _map(scale, orientation, offset)
            assert (
                float(torch.corrcoef(torch.stack((recon.flatten(), original.flatten())))[0, 1])
                > 0.95
            )

    def test_grid_geometry_hexagonal_vs_square(self):
        y, x = torch.meshgrid(
            torch.arange(48, dtype=torch.float64),
            torch.arange(48, dtype=torch.float64),
            indexing="ij",
        )
        hex_rate = _map(12.0, 0.3, (5.0, 7.0))
        square_rate = 2 + torch.cos(2 * math.pi * x / 12) + torch.cos(2 * math.pi * y / 12)
        assert grid_geometry(hex_rate).n_ring == 6
        assert grid_geometry(square_rate).n_ring == 4
        assert (
            gridness(hex_rate, annulus=(6, 18)).hexagonal
            > gridness(hex_rate, annulus=(6, 18)).square
        )
        assert (
            gridness(square_rate, annulus=(6, 18)).square
            > gridness(square_rate, annulus=(6, 18)).hexagonal
        )

    def test_grid_peaks_nan_and_invalid(self):
        y, x = torch.meshgrid(
            torch.arange(48, dtype=torch.float64),
            torch.arange(48, dtype=torch.float64),
            indexing="ij",
        )
        bump = torch.exp(-((x - 20.0) ** 2 + (y - 15.0) ** 2) / 8.0)
        assert grid_peaks(bump).tolist() == [[20.0, 15.0]]
        bump_nan = bump.clone()
        bump_nan[0, 0] = float("nan")
        assert grid_peaks(bump_nan).tolist() == [[20.0, 15.0]]
        assert grid_peaks(torch.full((10, 10), float("nan"))).tolist() == []
        assert grid_peaks(bump, threshold=1.0).tolist() == []
        with pytest.raises(ValueError, match="at least 3x3"):
            grid_peaks(torch.ones(2, 5))
        with pytest.raises(ValueError, match="threshold"):
            grid_peaks(bump, threshold=1.5)

    def test_grid_at_place_nan_and_out_of_range(self):
        grid_a = _map(12.0, 0.3, (5.0, 7.0))[None]
        grid_b = grid_a.clone()
        peaks_a = torch.tensor([[10.0, 12.0], [100.0, 12.0]])
        peaks_b = torch.tensor([[10.0, 12.0], [10.0, 12.0]])
        x, y = grid_at_place(grid_a, grid_b, peaks_a, peaks_b)
        assert math.isnan(float(x[0, 1]))
        assert not math.isnan(float(y[0, 1]))
        grid_nan = grid_a.clone()
        grid_nan[0, 12, 10] = float("nan")
        x_nan, _ = grid_at_place(grid_nan, grid_b, peaks_a[:1], peaks_b[:1])
        assert math.isnan(float(x_nan[0, 0]))

    def test_min_dist_no_peaks_gives_nan(self):
        nan_grid = torch.full((1, 48, 48), float("nan"))
        grid = _map(12.0, 0.3, (5.0, 7.0))[None]
        place = torch.tensor([[10.0, 12.0]])
        x, _ = min_dist(nan_grid, grid, place, place, torch.tensor([12.0]))
        assert math.isnan(float(x[0, 0]))

    def test_correlation_structure_preserved_high_shuffled_low(self):
        y, x = torch.meshgrid(
            torch.arange(48, dtype=torch.float64),
            torch.arange(48, dtype=torch.float64),
            indexing="ij",
        )
        pos = torch.stack((x, y), -1)
        maps_a = torch.stack([hexagonal_rate(pos, 12.0, 0.3, (i * 2.0, 3.0 + i)) for i in range(4)])
        maps_b = torch.stack(
            [hexagonal_rate(pos, 12.0, 0.3, (i * 2.0 + 4.0, 5.0 + i)) for i in range(4)]
        )
        assert correlation_structure(maps_a, maps_b) > 0.99
        shuffled = maps_b[torch.randperm(4, generator=torch.Generator().manual_seed(3))]
        assert correlation_structure(maps_a, shuffled) < 0.9

    def test_invalid_shapes(self):
        grid_a = _map(12.0, 0.3, (5.0, 7.0))[None]
        peaks = torch.tensor([[10.0, 12.0], [20.0, 25.0]])
        with pytest.raises(ValueError, match="peaks"):
            grid_at_place(grid_a, grid_a, peaks, peaks[:1])
        with pytest.raises(ValueError, match="scales"):
            min_dist(grid_a, grid_a, peaks, peaks, torch.tensor([1.0, 2.0]))
        with pytest.raises(ValueError, match="equal shape"):
            preserved_correlation(torch.ones(2, 3), torch.ones(3, 2))
        with pytest.raises(ValueError, match="n_permutations"):
            permutation_null(grid_a, grid_a, peaks, peaks, n_permutations=0)
        with pytest.raises(ValueError, match="measure"):
            permutation_null(grid_a, grid_a, peaks, peaks, measure="bogus")
        with pytest.raises(ValueError, match="variant"):
            permutation_null(grid_a, grid_a, peaks, peaks, variant="bogus")
        with pytest.raises(ValueError, match="scales is required"):
            permutation_null(grid_a, grid_a, peaks, peaks, measure="min_dist")
        with pytest.raises(ValueError, match="border_fraction"):
            permutation_null(grid_a, grid_a, peaks, peaks, variant="random", border_fraction=0.9)
        with pytest.raises(ValueError, match="peaks"):
            border_mask(peaks, peaks[:1], (6, 6))
        with pytest.raises(ValueError, match="fraction"):
            border_mask(peaks, peaks, (6, 6), fraction=0.6)
        with pytest.raises(ValueError, match="maps must be"):
            place_peaks(torch.ones(4, 4))
        with pytest.raises(ValueError, match="at least two cells"):
            correlation_structure(grid_a, grid_a)
        with pytest.raises(ValueError, match="at least 4x4"):
            grid_geometry(torch.ones(3, 3))
        with pytest.raises(ValueError, match="no finite"):
            grid_geometry(torch.full((10, 10), float("nan")))
        y, x = torch.meshgrid(
            torch.arange(48, dtype=torch.float64),
            torch.arange(48, dtype=torch.float64),
            indexing="ij",
        )
        bump = torch.exp(-((x - 20.0) ** 2 + (y - 15.0) ** 2) / 8.0)
        with pytest.raises(ValueError, match="first-ring"):
            grid_geometry(bump)


def test_nan_place_peak_is_not_sampled():
    grid = torch.arange(16, dtype=torch.float64).reshape(1, 4, 4) + 1
    peaks = torch.tensor([[float("nan"), float("nan")], [1.0, 2.0]], dtype=torch.float64)
    x, y = remapping.grid_at_place(grid, grid, peaks, peaks)
    assert torch.isnan(x[0, 0])
    assert torch.isnan(y[0, 0])
    assert x[0, 1] == 10
    assert y[0, 1] == 10


def test_border_mask_is_symmetric():
    peaks = torch.tensor([[v, 20.0] for v in (4.0, 5.0, 34.0, 35.0)], dtype=torch.float64)
    mask = remapping.border_mask(peaks, peaks, (40, 40), fraction=0.1)
    assert mask.tolist() == [False, True, True, False]


def test_random_null_draws_only_peaks_the_border_mask_accepts(monkeypatch):
    seen = []
    real = remapping.grid_at_place

    def spy(grid_a, grid_b, peaks_a, peaks_b):
        seen.append(peaks_b.clone())
        return real(grid_a, grid_b, peaks_a, peaks_b)

    monkeypatch.setattr(remapping, "grid_at_place", spy)
    grid = torch.rand(2, 40, 40, generator=torch.Generator().manual_seed(0))
    peaks = torch.full((8, 2), 20.0, dtype=torch.float64)
    remapping.permutation_null(
        grid, grid, peaks, peaks, variant="random", n_permutations=200, border_fraction=0.1
    )
    drawn = torch.cat(seen)
    assert drawn.min() == 5
    assert drawn.max() == 34


def test_other_cell_null_never_keeps_a_cells_own_peak(monkeypatch):
    seen = []
    real = remapping.grid_at_place

    def spy(grid_a, grid_b, peaks_a, peaks_b):
        seen.append(peaks_b.clone())
        return real(grid_a, grid_b, peaks_a, peaks_b)

    monkeypatch.setattr(remapping, "grid_at_place", spy)
    grid = torch.rand(2, 8, 8, generator=torch.Generator().manual_seed(0))
    peaks = torch.tensor([[1.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=torch.float64)
    remapping.permutation_null(grid, grid, peaks, peaks, variant="other_cell", n_permutations=60)
    assert not any((drawn == peaks).all(1).any() for drawn in seen)
    with pytest.raises(ValueError, match="at least 2"):
        remapping.permutation_null(grid, grid, peaks[:1], peaks[:1], variant="other_cell")


def test_first_ring_ignores_weak_local_maxima():
    sac = torch.full((9, 9), -0.5, dtype=torch.float64)
    sac[4, 4] = 1.0
    sac[1, 4] = sac[7, 4] = sac[4, 1] = -0.1
    dist, _ = remapping._sac_first_ring(sac, 5, 5)
    assert dist.numel() == 0
    sac[1, 4] = 1e-6
    assert remapping._sac_first_ring(sac, 5, 5)[0].numel() == 0
    sac[1, 4] = 0.4
    dist, _ = remapping._sac_first_ring(sac, 5, 5)
    assert dist.tolist() == [3.0]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_measures_accept_mps_tensors():
    maps = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(0))
    peaks = torch.tensor([[3.0, 4.0], [8.0, 9.0]])
    m, p, scales = maps.to("mps"), peaks.to("mps"), torch.ones(3, device="mps")
    assert torch.equal(remapping.place_peaks(m), remapping.place_peaks(maps))
    assert torch.equal(remapping.grid_peaks(m[0]), remapping.grid_peaks(maps[0]))
    assert torch.equal(remapping.border_mask(p, p, (16, 16)), border_mask(peaks, peaks, (16, 16)))
    for got, want in zip(
        remapping.min_dist(m, m, p, p, scales),
        remapping.min_dist(maps, maps, peaks, peaks, torch.ones(3)),
        strict=True,
    ):
        assert torch.allclose(got, want, equal_nan=True)
    assert remapping.correlation_structure(m, m) == remapping.correlation_structure(maps, maps)
    got_null = remapping.permutation_null(m, m, p, p, n_permutations=3)
    want_null = remapping.permutation_null(maps, maps, peaks, peaks, n_permutations=3)
    assert torch.allclose(got_null, want_null, equal_nan=True)
