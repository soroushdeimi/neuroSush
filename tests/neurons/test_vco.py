"""Tests for the velocity-controlled oscillator (Burgess, Barry, O'Keefe 2007)."""

from __future__ import annotations

import math

import pytest
import torch

from neurosush.checkpoint import load_state_dict, state_dict
from neurosush.core.network import Network, NeuronGroup
from neurosush.core.order import Order
from neurosush.neurons.vco import (
    VelocityControlledOscillator,
    dendritic_frequency,
    envelope_period,
    interference_rate,
    phase_step,
)
from neurosush.spatial.gridness import gridness


class TestDendriticFrequency:
    def test_hand_value(self):
        # f_s=1, k=2, velocity=3, heading=0, preferred=0 -> 1 + 2*3*cos(0) = 7
        f = dendritic_frequency(1.0, 2.0, torch.tensor([3.0]), torch.tensor([0.0]), 0.0)
        assert float(f[0]) == pytest.approx(7.0)

    def test_heading_offset(self):
        # heading=pi/2, preferred=0 -> cos(pi/2)=0 -> f = f_s
        f = dendritic_frequency(1.0, 2.0, torch.tensor([3.0]), torch.tensor([math.pi / 2]), 0.0)
        assert float(f[0]) == pytest.approx(1.0)

    def test_invalid(self):
        with pytest.raises(ValueError, match="f_s must be finite"):
            dendritic_frequency(float("nan"), 1.0, torch.tensor([1.0]), torch.tensor([0.0]), 0.0)
        with pytest.raises(ValueError, match="k must be finite"):
            dendritic_frequency(1.0, float("inf"), torch.tensor([1.0]), torch.tensor([0.0]), 0.0)
        with pytest.raises(ValueError, match="nonnegative"):
            dendritic_frequency(1.0, 1.0, torch.tensor([-1.0]), torch.tensor([0.0]), 0.0)
        with pytest.raises(ValueError, match="same shape"):
            dendritic_frequency(1.0, 1.0, torch.tensor([1.0, 2.0]), torch.tensor([0.0]), 0.0)


class TestPhaseStep:
    def test_hand_value(self):
        # phase=0, f=1 Hz, dt=0.25 -> 2*pi*1*0.25 = pi/2
        p = phase_step(torch.tensor([0.0]), torch.tensor([1.0]), 0.25)
        assert float(p[0]) == pytest.approx(math.pi / 2)

    def test_keeps_dtype_and_device(self):
        phase = torch.tensor([0.0], dtype=torch.float32)
        freq = torch.tensor([1.0], dtype=torch.float32)
        p = phase_step(phase, freq, 0.25)
        assert p.dtype == torch.float32
        assert p.device == phase.device

    def test_invalid_dt(self):
        with pytest.raises(ValueError, match="dt must be positive"):
            phase_step(torch.tensor([0.0]), torch.tensor([1.0]), 0.0)


class TestInterferenceRate:
    def test_hand_value_single_direction(self):
        # one direction: rate = max(0, cos(s) + cos(d))
        # s=0, d=0 -> cos0+cos0 = 2 -> rate 2
        rate = interference_rate(torch.tensor([0.0]), torch.tensor([[0.0]]))
        assert float(rate[0]) == pytest.approx(2.0)
        # s=0, d=pi -> cos0+cos(pi) = 1-1 = 0 -> rate 0
        rate = interference_rate(torch.tensor([0.0]), torch.tensor([[math.pi]]))
        assert float(rate[0]) == pytest.approx(0.0)

    def test_product_over_directions(self):
        # two directions: rate = max(0, (cos s + cos d0) * (cos s + cos d1))
        # s=0, d0=0, d1=pi -> (1+1)*(1-1) = 0
        rate = interference_rate(torch.tensor([0.0]), torch.tensor([[0.0, math.pi]]))
        assert float(rate[0]) == pytest.approx(0.0)
        # s=0, d0=0, d1=0 -> (1+1)*(1+1) = 4
        rate = interference_rate(torch.tensor([0.0]), torch.tensor([[0.0, 0.0]]))
        assert float(rate[0]) == pytest.approx(4.0)

    def test_invalid_shape(self):
        with pytest.raises(ValueError, match="dendritic_phase"):
            interference_rate(torch.tensor([0.0]), torch.tensor([0.0]))
        with pytest.raises(ValueError, match="dendritic_phase"):
            interference_rate(torch.tensor([0.0, 0.0]), torch.tensor([[0.0]]))


class TestEnvelopePeriod:
    def test_matches_analytic_value(self):
        # f_s=8, k=1, velocity=1, heading=0, preferred=0 -> f_d=9, |f_s-f_d|=1 -> period 1.0 s
        assert envelope_period(8.0, 1.0, 1.0, 0.0, 0.0) == pytest.approx(1.0)
        # heading=pi/2 -> f_d=8, |f_s-f_d|=0 -> error (no envelope)
        with pytest.raises(ValueError, match="differ"):
            envelope_period(8.0, 1.0, 1.0, math.pi / 2, 0.0)
        # velocity=2, heading=0 -> f_d=10, |8-10|=2 -> period 0.5 s
        assert envelope_period(8.0, 1.0, 2.0, 0.0, 0.0) == pytest.approx(0.5)

    def test_invalid(self):
        with pytest.raises(ValueError, match="nonnegative"):
            envelope_period(8.0, 1.0, -1.0, 0.0, 0.0)


class TestEnvelopePeriodMatchesSimulation:
    def test_simulated_envelope_period(self):
        # With constant velocity the interference term cos(phi_s)+cos(phi_d) has an envelope
        # that repeats with the analytic period 1/|f_s - f_d|. Simulate the two phases and
        # measure the term's dominant period from its autocorrelation.
        f_s, k = 8.0, 1.0
        velocity, heading, preferred = 1.0, 0.0, 0.0
        expected = envelope_period(f_s, k, velocity, heading, preferred)
        dt = 0.001
        n = 8000
        som = torch.zeros(1)
        dend = torch.zeros(1)
        f_dend = torch.tensor([f_s + k * velocity * math.cos(heading - preferred)])
        f_som = torch.tensor([f_s])
        terms = []
        for _ in range(n):
            som = phase_step(som, f_som, dt)
            dend = phase_step(dend, f_dend, dt)
            terms.append(float(torch.cos(som)[0] + torch.cos(dend)[0]))
        terms = torch.tensor(terms)
        # the term is a carrier (period 2/(f_s+f_d)) modulated by the envelope (period
        # 1/|f_s-f_d|); measure the envelope as a windowed max of |term| over one carrier
        f_d = f_s + k * velocity * math.cos(heading - preferred)
        carrier = 2.0 / (f_s + f_d)
        w = max(1, int(carrier / dt))
        abs_t = terms.abs()
        env = torch.empty(n)
        for i in range(n):
            lo = max(0, i - w // 2)
            hi = min(n, i + w // 2)
            env[i] = abs_t[lo:hi].max()
        # full autocorrelation of the envelope; the first strong peak after zero lag is the
        # envelope period
        r = env - env.mean()
        denom = float(r @ r)
        ac = torch.empty(n)
        for lag in range(n):
            ac[lag] = float(r[: n - lag] @ r[lag:]) / denom
        start = int(0.25 * expected / dt)
        end = int(1.5 * expected / dt)
        peak_lag = start + int(ac[start:end].argmax())
        measured = peak_lag * dt
        assert measured == pytest.approx(expected, rel=0.05)


class TestPathIndependence:
    def test_same_position_same_phase_difference(self):
        # The dendritic-minus-somatic phase is 2*pi*k*(x cos p + y sin p), which depends
        # only on the endpoint position, not on the route or the duration. Two routes with
        # different durations and paths that end at the same position give the same
        # dendritic-minus-somatic phase.
        f_s, k, preferred = 8.0, 1.0, 0.0
        dt = 0.1
        # route A: 2 steps, +x then +y, ending at (0.2, 0.2)
        route_a = [(2.0, 0.0), (2.0, math.pi / 2)]
        # route B: 3 steps, +x, +y, +x-then-back (net +x), ending at (0.2, 0.2)
        # step 1: +x at speed 2 -> (0.2, 0); step 2: +y at speed 2 -> (0.2, 0.2);
        # step 3: +x at speed 1 then we need to end at (0.2,0.2), so use a zero-net move.
        # Instead: route B = +x(2), +y(2), then a step with velocity 0 (stay) -> (0.2, 0.2).
        route_b = [(2.0, 0.0), (2.0, math.pi / 2), (0.0, 0.0)]

        def run(route):
            som = torch.zeros(1)
            dend = torch.zeros(1)
            pos = torch.zeros(2)
            for v, h in route:
                f_dend = dendritic_frequency(
                    f_s, k, torch.tensor([v]), torch.tensor([h]), preferred
                )
                f_som = torch.tensor([f_s])
                som = phase_step(som, f_som, dt)
                dend = phase_step(dend, f_dend, dt)
                pos += torch.tensor([v * math.cos(h), v * math.sin(h)]) * dt
            return pos, (dend - som)

        pos_a, diff_a = run(route_a)
        pos_b, diff_b = run(route_b)
        torch.testing.assert_close(pos_a, pos_b)  # same endpoint
        assert len(route_a) != len(route_b)  # different durations
        torch.testing.assert_close(diff_a, diff_b)


class TestHexagonalArrangement:
    def test_three_directions_60_apart_form_hexagonal_map(self):
        # Build a rate map by running the VCO functions: three preferred directions 60
        # degrees apart, with the closed-form phase from position. The hexagonal
        # arrangement is imposed by construction (the directions are chosen), not emergent.
        axis = torch.arange(49, dtype=torch.float64)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        k = 0.1
        preferred = [0.0, math.pi / 3, 2.0 * math.pi / 3]
        # closed-form phase: phi_s = 2*pi*f_s*t, phi_d(p) = 2*pi*(f_s*t + k*(x cos p + y sin p))
        # the time terms do NOT cancel (cos s + cos(s+d) = 2 cos(s+d/2) cos(d/2)); this is a
        # snapshot at somatic phase 0 (t=0), which is enough to score the spatial pattern
        somatic = torch.zeros_like(x)
        dendritic = (
            torch.stack([k * (x * math.cos(p) + y * math.sin(p)) for p in preferred], -1)
            * 2.0
            * math.pi
        )
        rate = interference_rate(somatic, dendritic)
        score = gridness(rate, annulus=(5, 15))
        assert score.hexagonal > score.square
        assert score.hexagonal > 0.0


class TestBehavior:
    def test_runs_in_network_and_resets(self):
        # dt is in ms; 100 ms = 0.1 s
        net = Network(dt=100.0, dtype=torch.float64)
        vco = VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0])
        group = NeuronGroup(net, 2, [vco])
        net.initialize()
        group.velocity = torch.tensor([1.0, 1.0])
        group.heading = torch.tensor([0.0, 0.0])
        net.step()
        # after one step (0.1 s): somatic = 2*pi*8*0.1; dendritic = 2*pi*9*0.1 (f_d=8+1*1*1)
        assert float(group.vco_somatic_phase[0]) == pytest.approx(2 * math.pi * 8 * 0.1)
        assert float(group.vco_dendritic_phase[0, 0]) == pytest.approx(2 * math.pi * 9 * 0.1)
        expected_rate = interference_rate(group.vco_somatic_phase, group.vco_dendritic_phase)
        torch.testing.assert_close(group.vco_rate, expected_rate)
        net.reset_state()
        assert float(group.vco_somatic_phase[0]) == 0.0
        assert float(group.vco_dendritic_phase[0, 0]) == 0.0
        assert float(group.vco_rate[0]) == 0.0

    def test_somatic_phase_unit(self):
        # dt=1 ms, f_s=8 Hz: after 125 steps the somatic phase advances 8*125*0.001 = 1
        # cycle, i.e. 2*pi, which wraps to 0. With the old code (dt used as seconds) the
        # phase would advance 1000 times too fast and this would fail.
        net = Network(dt=1.0, dtype=torch.float64)
        vco = VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0])
        group = NeuronGroup(net, 1, [vco])
        net.initialize()
        group.velocity = torch.tensor([0.0])
        group.heading = torch.tensor([0.0])
        for _ in range(125):
            net.step()
        # one full cycle wraps to ~0; the residual is accumulated float error from the wraps.
        # The round-1 code (dt in seconds, no wrap) would leave the phase at 2000*pi here.
        assert float(group.vco_somatic_phase[0]) == pytest.approx(0.0, abs=1e-5)

    def test_long_run_stays_bounded(self):
        # the stored phases are wrapped modulo 2*pi each step, so a long run stays bounded
        net = Network(dt=1.0, dtype=torch.float32)
        vco = VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0, math.pi / 3])
        group = NeuronGroup(net, 1, [vco])
        net.initialize()
        group.velocity = torch.tensor([1.0])
        group.heading = torch.tensor([0.0])
        for _ in range(20000):
            net.step()
            assert (group.vco_somatic_phase >= 0).all()
            assert (group.vco_somatic_phase < 2 * math.pi).all()
            assert (group.vco_dendritic_phase >= 0).all()
            assert (group.vco_dendritic_phase < 2 * math.pi).all()

    def test_path_independence_through_behavior(self):
        # two routes with different durations and paths ending at the same position give
        # the same (wrapped) dendritic-minus-somatic phase
        f_s, k, preferred = 8.0, 1.0, [0.0]
        dt_ms = 100.0
        route_a = [(2.0, 0.0), (2.0, math.pi / 2)]  # 2 steps, ends at (0.2, 0.2)
        route_b = [(2.0, 0.0), (2.0, math.pi / 2), (0.0, 0.0)]  # 3 steps, same endpoint

        def run(route):
            net = Network(dt=dt_ms, dtype=torch.float64)
            vco = VelocityControlledOscillator(f_s=f_s, k=k, preferred=preferred)
            group = NeuronGroup(net, 1, [vco])
            net.initialize()
            pos = torch.zeros(2)
            for v, h in route:
                group.velocity = torch.tensor([v])
                group.heading = torch.tensor([h])
                net.step()
                pos += torch.tensor([v * math.cos(h), v * math.sin(h)]) * (dt_ms / 1000.0)
            diff = (group.vco_dendritic_phase - group.vco_somatic_phase) % (2 * math.pi)
            return pos, float(diff[0, 0])

        pos_a, diff_a = run(route_a)
        pos_b, diff_b = run(route_b)
        torch.testing.assert_close(pos_a, pos_b)
        assert len(route_a) != len(route_b)
        assert diff_a == pytest.approx(diff_b, abs=1e-9)

    def test_multiple_directions(self):
        net = Network(dt=100.0, dtype=torch.float64)
        vco = VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0, math.pi / 3])
        group = NeuronGroup(net, 1, [vco])
        net.initialize()
        assert group.vco_dendritic_phase.shape == (1, 2)
        group.velocity = torch.tensor([1.0])
        group.heading = torch.tensor([0.0])
        net.step()
        # f_d for dir 0 = 8+1*1*cos(0)=9; for dir pi/3 = 8+1*1*cos(-pi/3)=8.5
        assert float(group.vco_dendritic_phase[0, 0]) == pytest.approx(2 * math.pi * 9 * 0.1)
        assert float(group.vco_dendritic_phase[0, 1]) == pytest.approx(2 * math.pi * 8.5 * 0.1)

    def test_order_is_noise(self):
        assert VelocityControlledOscillator.order == Order.NOISE

    def test_missing_velocity_raises(self):
        net = Network(dt=100.0, dtype=torch.float64)
        NeuronGroup(net, 1, [VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0])])
        net.initialize()
        with pytest.raises(RuntimeError, match=r"needs group\.velocity"):
            net.step()

    def test_invalid_arguments(self):
        with pytest.raises(ValueError, match="f_s must be positive"):
            VelocityControlledOscillator(f_s=0.0, k=1.0, preferred=[0.0])
        with pytest.raises(ValueError, match="k must be finite"):
            VelocityControlledOscillator(f_s=8.0, k=float("inf"), preferred=[0.0])
        with pytest.raises(ValueError, match="at least one direction"):
            VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[])
        with pytest.raises(ValueError, match="preferred must be finite"):
            VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[float("nan")])


class TestCheckpoint:
    def test_save_resume_bit_exact_batched(self):
        def build():
            net = Network(dt=100.0, dtype=torch.float64, batch_size=2, seed=7)
            vco = VelocityControlledOscillator(f_s=8.0, k=1.0, preferred=[0.0, math.pi / 3])
            group = NeuronGroup(net, 3, [vco])
            net.initialize()
            return net, group

        net_a, group_a = build()
        # drive with a fixed, deterministic velocity/heading schedule
        for step in range(5):
            group_a.velocity = torch.full((2, 3), 1.0 + 0.1 * step)
            group_a.heading = torch.full((2, 3), 0.1 * step)
            net_a.step()
        saved = state_dict(net_a)

        net_b, group_b = build()
        # velocity/heading are caller-set tensors on the group, so the checkpoint carries
        # them; set placeholders so the strict key check matches before the load overwrites
        group_b.velocity = torch.zeros(2, 3)
        group_b.heading = torch.zeros(2, 3)
        load_state_dict(net_b, saved)
        # after load, the state matches bit-exactly
        torch.testing.assert_close(group_b.vco_somatic_phase, group_a.vco_somatic_phase)
        torch.testing.assert_close(group_b.vco_dendritic_phase, group_a.vco_dendritic_phase)
        torch.testing.assert_close(group_b.vco_rate, group_a.vco_rate)
        assert net_b.iteration == net_a.iteration
        # continue both with the same inputs; they stay bit-identical
        for step in range(5, 8):
            group_a.velocity = torch.full((2, 3), 1.0 + 0.1 * step)
            group_a.heading = torch.full((2, 3), 0.1 * step)
            group_b.velocity = torch.full((2, 3), 1.0 + 0.1 * step)
            group_b.heading = torch.full((2, 3), 0.1 * step)
            net_a.step()
            net_b.step()
            torch.testing.assert_close(group_b.vco_somatic_phase, group_a.vco_somatic_phase)
            torch.testing.assert_close(group_b.vco_dendritic_phase, group_a.vco_dendritic_phase)
            torch.testing.assert_close(group_b.vco_rate, group_a.vco_rate)
