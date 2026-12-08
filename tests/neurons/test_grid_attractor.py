"""Tests for the periodic continuous-attractor grid-cell network.

The pure functions are checked against hand-computed values, a direct
(non-FFT) sum on a tiny lattice, and numbers computed once from a read-only
numpy prototype of the paper's equations. The prototype numbers below were
obtained by running that prototype on the fixed state
``state[y, x] = 0.01 * ((y * 8 + x) % 5 + 1)`` (n = 8) and recording the
output at the listed indices; this test does not import numpy or the
prototype.
"""

from __future__ import annotations

import math

import pytest
import torch

from neurosush import checkpoint
from neurosush.core.network import Network, NeuronGroup
from neurosush.neurons import grid_attractor as ga


def _wrap(z: int, n: int) -> int:
    half = n // 2
    return ((z + half) % n) - half


def _dense_paper_recurrent(state: torch.Tensor, n: int, shift: int, kernel: torch.Tensor):
    """Direct (non-FFT) sum of the paper recurrent input.

    ``rec[i] = sum_j kernel[wrap(i - j - shift * e_j)] * s_j`` where ``e_j`` is
    the presynaptic preferred direction.
    """
    ex, ey = ga.direction_labels(n)
    out = torch.zeros_like(state)
    for iy in range(n):
        for ix in range(n):
            acc = 0.0
            for jy in range(n):
                for jx in range(n):
                    s = state[jy, jx].item()
                    if s == 0.0:
                        continue
                    dy = _wrap(iy - jy - shift * ey[jy, jx].item(), n)
                    dx = _wrap(ix - jx - shift * ex[jy, jx].item(), n)
                    acc += kernel[dy, dx].item() * s
            out[iy, ix] = acc
    return out


def _proto_state(n: int = 8) -> torch.Tensor:
    """The fixed state used to record the prototype reference numbers."""
    state = torch.zeros((n, n), dtype=torch.float64)
    for y in range(n):
        for x in range(n):
            state[y, x] = 0.01 * ((y * n + x) % 5 + 1)
    return state


class TestDirectionLabels:
    def test_tiling(self):
        ex, ey = ga.direction_labels(4)
        assert ex[0:2, 0:2].tolist() == [[1, 0], [-1, 0]]  # E, W
        assert ey[0:2, 0:2].tolist() == [[0, 1], [0, -1]]  # N, S
        # every neuron has exactly one cardinal direction
        assert ((ex.abs() + ey.abs()) == 1).all()

    def test_invalid(self):
        with pytest.raises(ValueError, match="n must be an even int"):
            ga.direction_labels(3)


class TestKernel:
    def test_self_connection_is_zero(self):
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        assert kernel[0, 0].item() == 0.0
        assert (kernel <= 0).all()

    def test_hand_computed(self):
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        beta = 3.0 / 13.0**2
        # kernel[0, 1] = exp(-1.05 * beta * 1) - exp(-beta * 1)
        assert kernel[0, 1].item() == pytest.approx(
            math.exp(-1.05 * beta) - math.exp(-beta), abs=1e-15
        )

    def test_invalid(self):
        with pytest.raises(ValueError, match="lambda_net"):
            ga.center_surround_kernel(8, 0.0, 1.05)
        with pytest.raises(ValueError, match="gamma_ratio"):
            ga.center_surround_kernel(8, 13.0, 0.5)


class TestRecurrent:
    def test_fft_matches_direct_sum(self):
        n = 6
        state = torch.rand((n, n), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        got = ga.recurrent_input(state, n, 2, kernel)
        want = _dense_paper_recurrent(state, n, 2, kernel)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)

    def test_single_source_peaks_at_shifted_position(self):
        n = 8
        state = torch.zeros((n, n), dtype=torch.float64)
        state[0, 0] = 1.0  # an E neuron (even/even)
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        got = ga.recurrent_input(state, n, 2, kernel)
        # the E source shifts by +2 in x, so the peak is at (0, 2)
        assert divmod(int(torch.argmax(got)), got.shape[1]) == (0, 2)

    def test_invalid(self):
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        with pytest.raises(ValueError, match="trailing shape"):
            ga.recurrent_input(torch.zeros((7, 8), dtype=torch.float64), 8, 2, kernel)
        with pytest.raises(ValueError, match="kernel must have shape"):
            ga.recurrent_input(torch.zeros((8, 8), dtype=torch.float64), 8, 2, kernel[:4, :4])


class TestStep:
    def test_matches_prototype_paper(self):
        # Numbers recorded once from a numpy prototype of the paper's equations
        # on the fixed state state[y, x] = 0.01 * ((y * 8 + x) % 5 + 1), n = 8,
        # v = (0.3, -0.2).
        state = _proto_state()
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        got = ga.can_step(state, 8, 2, kernel, 0.10315, 0.3, -0.2, 10.0, 0.5)
        ref = {
            (0, 0): 0.06032849815530766,
            (1, 1): 0.09781055429008458,
            (5, 2): 0.07627879909250543,
            (7, 7): 0.0883312739836255,
        }
        for (y, x), value in ref.items():
            assert got[y, x].item() == pytest.approx(value, abs=1e-12)

    def test_recurrent_matches_prototype(self):
        state = _proto_state()
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        got = ga.recurrent_input(state, 8, 2, kernel)
        assert got[0, 0].item() == pytest.approx(-0.014375036893846971, abs=1e-12)

    def test_invalid(self):
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        neg = torch.zeros((8, 8), dtype=torch.float64)
        neg[0, 0] = -1e-9
        with pytest.raises(ValueError, match="nonnegative"):
            ga.can_step(neg, 8, 2, kernel, 0.1, 0.0, 0.0, 10.0, 0.5)
        with pytest.raises(ValueError, match="dt must be <= tau_ms"):
            ga.can_step(
                torch.zeros((8, 8), dtype=torch.float64),
                8,
                2,
                kernel,
                0.1,
                0.0,
                0.0,
                10.0,
                11.0,
            )
        with pytest.raises(ValueError, match="vx must be finite"):
            ga.can_step(
                torch.zeros((8, 8), dtype=torch.float64),
                8,
                2,
                kernel,
                0.1,
                float("nan"),
                0.0,
                10.0,
                0.5,
            )


class TestEquivariance:
    @pytest.mark.parametrize(("dy", "dx"), [(2, 0), (0, 2), (2, 2), (-2, 2)])
    def test_recurrent_is_translation_equivariant(self, dy, dx):
        # Even rolls only: the 2x2 direction tiling has period 2, so an odd roll
        # changes the labels and breaks equivariance.
        n = 8
        state = torch.rand((n, n), generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        rec = ga.recurrent_input(state, n, 2, kernel)
        rec_rolled = ga.recurrent_input(torch.roll(state, (dy, dx), (0, 1)), n, 2, kernel)
        torch.testing.assert_close(
            rec_rolled, torch.roll(rec, (dy, dx), (0, 1)), rtol=0, atol=1e-13
        )

    def test_step_is_translation_equivariant(self):
        n = 8
        state = torch.rand((n, n), generator=torch.Generator().manual_seed(6), dtype=torch.float64)
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        s1 = ga.can_step(state, n, 2, kernel, 0.10315, 0.3, -0.2, 10.0, 0.5)
        s2 = ga.can_step(
            torch.roll(state, (2, 0), (0, 1)), n, 2, kernel, 0.10315, 0.3, -0.2, 10.0, 0.5
        )
        torch.testing.assert_close(s2, torch.roll(s1, (2, 0), (0, 1)), rtol=0, atol=1e-13)


class TestRectification:
    def test_negative_field_is_clamped(self):
        # A uniform state large enough that recurrent + drive < 0 everywhere, so the
        # rectification f(x) = max(x, 0) is active at every neuron.
        n = 8
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        s = 2.0 / abs(kernel.sum().item())
        state = torch.full((n, n), s, dtype=torch.float64)
        rec = ga.recurrent_input(state, n, 2, kernel)
        drive = ga.velocity_drive(n, 0.10315, 0.0, 0.0)
        field = rec + drive
        assert (field < 0).all()
        h = 0.5 / 10.0
        got = ga.can_step(state, n, 2, kernel, 0.10315, 0.0, 0.0, 10.0, 0.5)
        manual = (1 - h) * state + h * torch.clamp(field, min=0.0)
        assert torch.equal(got, manual)
        assert (got >= 0).all()
        # the clamp actually changes the result relative to an unclamped field
        assert not torch.equal(got, (1 - h) * state + h * field)


class TestDeterminism:
    def test_same_seed_is_bit_identical(self):
        def run(seed):
            net = Network(dt=0.5, dtype=torch.float64, seed=seed)
            group = NeuronGroup(net, (1, 8, 8), [ga.GridAttractor(ga.PAPER, initial=0.05)])
            net.initialize()
            for _ in range(50):
                group.velocity.copy_(torch.tensor([0.2, 0.1], dtype=torch.float64))
                net.step()
            return group.activity.clone()

        assert torch.equal(run(0), run(0))


class TestBumpDisplacement:
    def test_recovers_a_known_shift(self):
        n = 8
        yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        a = torch.exp(-((yy - n // 2) ** 2 + (xx - n // 2) ** 2) / 8.0)
        for dy, dx in [(0, 0), (2, 0), (0, 3), (-2, 1), (3, -4)]:
            b = torch.roll(a, (dy, dx), (0, 1))
            assert ga.bump_displacement(a, b, n) == (dy, dx)

    def test_invalid(self):
        a = torch.zeros((8, 8), dtype=torch.float64)
        with pytest.raises(ValueError, match="a must have shape"):
            ga.bump_displacement(torch.zeros((7, 8), dtype=torch.float64), a, 8)
        with pytest.raises(ValueError, match="finite"):
            ga.bump_displacement(torch.full((8, 8), float("nan"), dtype=torch.float64), a, 8)


def _form_shift1(n: int = 64, seed: int = 0, steps: int = 1500) -> torch.Tensor:
    """Run PAPER_SHIFT1 at zero velocity from a seeded small random activity.

    The initial activity is uniform on [0, 0.1) (mean 0.05, sd 0.029). After
    ``steps`` steps at shift 1 the state develops a spatial pattern: the sd
    grows to about 0.083 (roughly 2.9x the initial sd) and the contrast
    (max-min)/(max+min) reaches 1.0.
    """
    gen = torch.Generator().manual_seed(seed)
    state = (torch.rand(n * n, generator=gen, dtype=torch.float64) * 0.1).reshape(n, n)
    kernel = ga.center_surround_kernel(n, 13.0, 1.05)
    for _ in range(steps):
        state = ga.can_step(state, n, 1, kernel, 0.10315, 0.0, 0.0, 10.0, 0.5)
    return state


class TestPatternFormation:
    def test_shift1_forms_a_pattern(self):
        # (a) From a seeded small random activity, PAPER_SHIFT1 at n = 64 develops
        # a spatial pattern. Measured: initial sd 0.029 -> formed sd 0.083
        # (2.9x) and contrast 1.0 after 1500 steps at zero velocity.
        n = 64
        gen = torch.Generator().manual_seed(0)
        ic = (torch.rand(n * n, generator=gen, dtype=torch.float64) * 0.1).reshape(n, n)
        ic_sd = ic.std().item()
        formed = _form_shift1(n, seed=0, steps=1500)
        formed_sd = formed.std().item()
        contrast = (formed.max() - formed.min()).item() / (formed.max() + formed.min()).item()
        # the pattern is clearly more structured than the initial noise
        assert formed_sd > 2.0 * ic_sd
        assert formed_sd == pytest.approx(0.0834, abs=0.01)
        assert contrast == pytest.approx(1.0, abs=0.01)

    def test_shift2_does_not_form_a_pattern(self):
        # The paper's shift 2 is the stable case: the same initial activity stays
        # near-uniform (no pattern) after the same number of steps.
        n = 64
        gen = torch.Generator().manual_seed(0)
        ic = (torch.rand(n * n, generator=gen, dtype=torch.float64) * 0.1).reshape(n, n)
        ic_sd = ic.std().item()
        kernel = ga.center_surround_kernel(n, 13.0, 1.05)
        state = ic
        for _ in range(1500):
            state = ga.can_step(state, n, 2, kernel, 0.10315, 0.0, 0.0, 10.0, 0.5)
        # the sd does not grow to the patterned level (it stays within ~1.5x)
        assert state.std().item() < 1.5 * ic_sd


class TestFlow:
    def test_velocity_moves_the_pattern(self):
        # (b) After forming a pattern at v = 0, a constant velocity moves the
        # pattern in the matching direction (measured by bump_displacement).
        # Measured at 300 steps: v=(+1,0) -> (0,+2), v=(-1,0) -> (0,-2),
        # v=(0,+1) -> (+2,0), v=(0,-1) -> (-2,0).
        base = _form_shift1()
        for vx, vy, (dy, dx) in [
            (1.0, 0.0, (0, 2)),
            (-1.0, 0.0, (0, -2)),
            (0.0, 1.0, (2, 0)),
            (0.0, -1.0, (-2, 0)),
        ]:
            s = base.clone()
            kernel = ga.center_surround_kernel(64, 13.0, 1.05)
            for _ in range(300):
                s = ga.can_step(s, 64, 1, kernel, 0.10315, vx, vy, 10.0, 0.5)
            assert ga.bump_displacement(base, s, 64) == (dy, dx)

    def test_zero_velocity_does_not_translate(self):
        # At v = 0 the pattern does not translate: the displacement stays (0, 0).
        # (The amplitude keeps relaxing, but the bump does not move.)
        base = _form_shift1()
        s = base.clone()
        kernel = ga.center_surround_kernel(64, 13.0, 1.05)
        for _ in range(300):
            s = ga.can_step(s, 64, 1, kernel, 0.10315, 0.0, 0.0, 10.0, 0.5)
        assert ga.bump_displacement(base, s, 64) == (0, 0)


class TestGraphSafety:
    def test_forward_does_not_sync_to_host(self, monkeypatch):
        # forward must not call Tensor.item or Tensor.__bool__ (host
        # synchronisation). Monkeypatch both to raise, then run one forward step.
        def raise_item(self):
            raise AssertionError("Tensor.item called in forward")

        def raise_bool(self):
            raise AssertionError("Tensor.__bool__ called in forward")

        monkeypatch.setattr(torch.Tensor, "item", raise_item)
        monkeypatch.setattr(torch.Tensor, "__bool__", raise_bool)
        _net, group = _build(ga.PAPER)
        group.velocity.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
        group.behaviors[0].forward(group)  # must not raise


def _build(params, initial=0.05, batch_size=None):
    net = Network(dt=0.5, dtype=torch.float64, batch_size=batch_size)
    group = NeuronGroup(net, (1, 8, 8), [ga.GridAttractor(params, initial=initial)])
    net.initialize()
    return net, group


class TestGridAttractor:
    def test_step_equals_pure_function(self):
        net, group = _build(ga.PAPER)
        group.activity.copy_(torch.full((64,), 0.05, dtype=torch.float64))
        group.velocity.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
        net.step()
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        want = ga.can_step(
            torch.full((8, 8), 0.05, dtype=torch.float64),
            8,
            2,
            kernel,
            0.10315,
            0.3,
            -0.2,
            10.0,
            0.5,
        )
        assert torch.equal(group.activity.reshape(8, 8), want)

    def test_batched_velocity_matches_unbatched(self):
        net, group = _build(ga.PAPER, batch_size=2)
        group.activity.copy_(torch.full((2, 64), 0.05, dtype=torch.float64))
        group.velocity.copy_(torch.tensor([[0.3, -0.2], [0.1, 0.4]], dtype=torch.float64))
        net.step()
        kernel = ga.center_surround_kernel(8, 13.0, 1.05)
        for b, (vx, vy) in enumerate([(0.3, -0.2), (0.1, 0.4)]):
            want = ga.can_step(
                torch.full((8, 8), 0.05, dtype=torch.float64),
                8,
                2,
                kernel,
                0.10315,
                vx,
                vy,
                10.0,
                0.5,
            )
            assert torch.equal(group.activity[b].reshape(8, 8), want)

    def test_reset_state_restores_initial(self):
        net, group = _build(ga.PAPER, initial=0.05)
        group.velocity.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
        net.run(5)
        net.reset_state()
        assert torch.equal(group.activity, torch.full((64,), 0.05, dtype=torch.float64))

    def test_checkpoint_resume_is_bit_exact(self):
        reference, refg = _build(ga.PAPER)
        for step in range(60):
            refg.velocity.copy_(
                torch.tensor([0.1 * (step % 3), -0.05 * (step % 2)], dtype=torch.float64)
            )
            reference.step()

        first, fg = _build(ga.PAPER)
        for step in range(25):
            fg.velocity.copy_(
                torch.tensor([0.1 * (step % 3), -0.05 * (step % 2)], dtype=torch.float64)
            )
            first.step()
        state = checkpoint.state_dict(first)

        resumed, rg = _build(ga.PAPER)
        checkpoint.load_state_dict(resumed, state)
        for step in range(25, 60):
            rg.velocity.copy_(
                torch.tensor([0.1 * (step % 3), -0.05 * (step % 2)], dtype=torch.float64)
            )
            resumed.step()

        assert resumed.iteration == 60
        assert torch.equal(rg.activity, refg.activity)
        assert torch.equal(rg.velocity, refg.velocity)

    def test_refuses_a_non_square_group(self):
        net = Network(dt=0.5, dtype=torch.float64)
        NeuronGroup(net, (1, 4, 8), [ga.GridAttractor(ga.PAPER)])
        with pytest.raises(ValueError, match="square of an even n"):
            net.initialize()

    def test_refuses_dt_above_tau(self):
        net = Network(dt=20.0, dtype=torch.float64)
        NeuronGroup(net, (1, 8, 8), [ga.GridAttractor(ga.PAPER)])
        with pytest.raises(ValueError, match="dt must be <= tau_ms"):
            net.initialize()


class TestPresets:
    def test_paper_preset(self):
        assert ga.PAPER.shift == 2
        assert ga.PAPER.alpha == pytest.approx(0.10315)
        assert ga.PAPER.lambda_net == 13.0
        assert ga.PAPER.gamma_ratio == 1.05
        assert ga.PAPER.tau_ms == 10.0

    def test_paper_shift1_preset(self):
        # PAPER_SHIFT1 is PAPER with only the shift changed to 1.
        assert ga.PAPER_SHIFT1.shift == 1
        assert ga.PAPER_SHIFT1.alpha == ga.PAPER.alpha
        assert ga.PAPER_SHIFT1.lambda_net == ga.PAPER.lambda_net
        assert ga.PAPER_SHIFT1.gamma_ratio == ga.PAPER.gamma_ratio
        assert ga.PAPER_SHIFT1.tau_ms == ga.PAPER.tau_ms

    def test_invalid_params(self):
        with pytest.raises(ValueError, match="shift must be nonnegative"):
            ga.CANParams(shift=-1, alpha=1.0, lambda_net=13.0, gamma_ratio=1.05, tau_ms=10.0)
        with pytest.raises(TypeError, match="shift must be an int"):
            ga.CANParams(shift=1.5, alpha=1.0, lambda_net=13.0, gamma_ratio=1.05, tau_ms=10.0)
        with pytest.raises(ValueError, match="alpha must be finite and >= 0"):
            ga.CANParams(shift=2, alpha=-1.0, lambda_net=13.0, gamma_ratio=1.05, tau_ms=10.0)
        with pytest.raises(ValueError, match="lambda_net must be finite and positive"):
            ga.CANParams(shift=2, alpha=1.0, lambda_net=0.0, gamma_ratio=1.05, tau_ms=10.0)
        with pytest.raises(ValueError, match="gamma_ratio must be finite and >= 1"):
            ga.CANParams(shift=2, alpha=1.0, lambda_net=13.0, gamma_ratio=0.5, tau_ms=10.0)
        with pytest.raises(ValueError, match="tau_ms must be finite and positive"):
            ga.CANParams(shift=2, alpha=1.0, lambda_net=13.0, gamma_ratio=1.05, tau_ms=0.0)


class TestVelocityDrive:
    def test_drive_values(self):
        # v = (1, 0): E (+1), W (-1), N/S (0)
        b = ga.velocity_drive(4, 0.10315, 1.0, 0.0)
        assert b[0, 0].item() == pytest.approx(1.10315)  # E
        assert b[0, 1].item() == pytest.approx(1.0)  # N
        assert b[1, 0].item() == pytest.approx(0.89685)  # W
        assert b[1, 1].item() == pytest.approx(1.0)  # S

    def test_invalid_velocity(self):
        with pytest.raises(ValueError, match="vy must be finite"):
            ga.velocity_drive(4, 0.1, 0.0, float("nan"))


@pytest.mark.parametrize("shape", [(64,), (2, 64)])
def test_batched_initial_tensor(shape):
    initial = torch.rand(shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    _, group = _build(ga.PAPER, batch_size=2, initial=initial)
    assert torch.equal(group.activity, initial.expand(2, 64))


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


@mps
@pytest.mark.parametrize("tensor_velocity", [False, True])
def test_can_step_on_mps_matches_cpu(tensor_velocity):
    state = torch.rand(8, 8, generator=torch.Generator().manual_seed(0))
    kernel = ga.center_surround_kernel(8, 13.0, 1.05).float()
    cpu = ga.can_step(state, 8, 1, kernel, 0.1, 0.3, -0.2, 10.0, 0.5)
    vx, vy = (0.3, -0.2)
    if tensor_velocity:
        vx, vy = torch.tensor(vx, device="mps"), torch.tensor(vy, device="mps")
    got = ga.can_step(state.to("mps"), 8, 1, kernel.to("mps"), 0.1, vx, vy, 10.0, 0.5)
    assert torch.allclose(got.cpu(), cpu, atol=1e-4)
