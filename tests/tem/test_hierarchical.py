from dataclasses import replace

import pytest
import torch

from neurosush.tem.hierarchical import (
    HierarchicalTEM,
    HierarchicalTEMConfig,
    accuracy,
    hierarchical_loss,
    train,
)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def small_config():
    return HierarchicalTEMConfig(
        sensory=4,
        compressed=4,
        modules=(4, 3),
        project=(2, 2),
        hidden=6,
        batch=2,
        bptt=10,
        walk_len=40,
        widths=(2,),
        decay_ramp=2,
        rate_ramp=4,
        latent_ramp=4,
    )


def small_model(seed=0):
    return HierarchicalTEM(small_config(), generator=gen(seed))


def test_shapes_and_reset():
    model = small_model()
    state = model.reset(3)
    assert state.g.shape == (3, 7)
    assert state.x.shape == (3, 2, 4)
    assert state.gen.shape == state.inf.shape == (3, 16, 16)
    assert torch.count_nonzero(state.gen) == 0
    assert torch.count_nonzero(state.x) == 0
    output, after = model(torch.tensor([0, 1, 2]), torch.tensor([4, 4, 4]), state)
    assert output.logits_gen.shape == output.logits_g.shape == output.logits_p.shape == (3, 4)
    assert output.g_prior.shape == output.g_inf.shape == (3, 7)
    assert output.p_gen.shape == output.p_inf.shape == output.p_memory.shape == (3, 16)
    assert after.gen.shape == (3, 16, 16)


def test_reset_rejects_bad_batch():
    model = small_model()
    with pytest.raises(ValueError, match="batch"):
        model.reset(0)


def test_invalid_observation_action_and_batch():
    model = small_model()
    state = model.reset(1)
    with pytest.raises(ValueError, match="-1"):
        model(torch.tensor([-1]), torch.tensor([0]), state)
    with pytest.raises(ValueError, match="4"):
        model(torch.tensor([4]), torch.tensor([0]), state)
    with pytest.raises(ValueError, match="5"):
        model(torch.tensor([0]), torch.tensor([5]), state)
    with pytest.raises(ValueError, match="int64"):
        model(torch.tensor([0]), torch.tensor([0.0]), state)


def test_generative_prediction_cannot_read_target():
    model = small_model()
    state = model.reset(2)
    _, state = model(torch.tensor([0, 1]), None, state)
    a, _ = model(torch.tensor([0, 0]), torch.tensor([1, 2]), state)
    b, _ = model(torch.tensor([2, 3]), torch.tensor([1, 2]), state)
    assert torch.equal(a.logits_gen, b.logits_gen)
    assert not torch.equal(a.p_inf, b.p_inf)


def test_decode_uses_stream_zero_only():
    # Stream 1 (index 0) predicts the raw sensory input (2020 PDF p.23 point 4):
    # perturbing the other streams' place cells must not change the logits.
    model = small_model()
    state = model.reset(1)
    out, _ = model(torch.tensor([0]), None, state)
    p = out.p_inf.clone()
    # Stream 0 occupies the first p_sizes[0] units; perturb the rest.
    p[0, model.p_sizes[0] :] += 0.5
    logits = model._decode(p)
    assert torch.equal(logits, out.logits_p)
    # Perturbing stream 0's own chunk does change the logits.
    p0 = out.p_inf.clone()
    p0[0, : model.p_sizes[0]] += 0.5
    assert not torch.equal(model._decode(p0), out.logits_p)


def test_inferred_g_is_per_stream():
    # Each stream's g depends only on its own prior and pooled memory, not on
    # another stream's (2020 PDF p.23).
    model = small_model()
    state = model.reset(1)
    out, _ = model(torch.tensor([0]), None, state)
    # Perturb stream 1's (index 1) prior slice; stream 0's g must be unchanged.
    state2 = model.reset(1)
    with torch.no_grad():
        state2.g[0, 4:] = state.g[0, 4:] + 0.7
    out2, _ = model(torch.tensor([0]), None, state2)
    assert torch.equal(out.g_inf[0, :4], out2.g_inf[0, :4])
    # And stream 1's own g does change, so the perturbation is real.
    assert not torch.equal(out.g_inf[0, 4:], out2.g_inf[0, 4:])


def test_action_none_means_no_transition():
    # With n_actions=6, action 5 is a real move, not "stay". The first
    # observation must use action=None so the prior equals state.g.
    config = HierarchicalTEMConfig(
        sensory=4,
        compressed=4,
        modules=(4, 3),
        project=(2, 2),
        hidden=6,
        batch=1,
        bptt=10,
        walk_len=40,
        widths=(2,),
        n_actions=6,
        decay_ramp=2,
        rate_ramp=4,
        latent_ramp=4,
    )
    model = HierarchicalTEM(config, generator=gen(0))
    with torch.no_grad():
        # Give the transition a nonzero weight so an action actually moves g.
        model.transition.last.weight[0].fill_(0.5)
    state = model.reset(1)
    out, _ = model(torch.tensor([0]), None, state)
    # No transition: the prior equals the (clamped) initial g.
    assert torch.equal(out.g_prior, state.g)
    # A real action (index 5) is accepted and changes the prior.
    out_act, _ = model(torch.tensor([0]), torch.tensor([5]), state)
    assert not torch.equal(out_act.g_prior, state.g)


def test_generative_memory_stays_masked_after_update():
    # The generative memory is block upper triangular: the lower-triangular
    # blocks (stream 1 -> stream 0) must stay exactly zero after a write.
    model = small_model()
    state = model.reset(1)
    with torch.no_grad():
        state.gen[0] = model.gen_mask * torch.randn(16, 16, generator=gen(5))
    _, after = model(torch.tensor([0]), torch.tensor([4]), state)
    forbidden = 1.0 - model.gen_mask
    assert torch.equal(after.gen[0] * forbidden, torch.zeros(16, 16))


def test_model_generative_retrieval_uses_per_stream_iterations():
    # The model's generative retrieval must match a manual attractor run where
    # each stream runs exactly n_streams - f iterations (2020 PDF p.24).
    import torch.nn.functional as F

    from neurosush.tem.hierarchy import stream_slices

    model = small_model()
    state = model.reset(1)
    with torch.no_grad():
        # Scale the memory down so values stay below the cap and the iteration
        # count is observable (otherwise the cap saturates both streams to 1.0).
        identity = 0.1 * torch.eye(16)
        state.gen[0] = identity * model.gen_mask
    cue = torch.ones(1, 16)
    got = model._retrieve_gen(cue, state.gen)
    # Manual: each stream f runs (2 - f) iterations with the configured retention.
    retention = model.config.retention
    h = cue.clone()
    for r in range(2):
        for f, (start, stop) in enumerate(stream_slices(model.p_sizes)):
            if (2 - f) > r:
                h_f = h[:, start:stop]
                drive = retention * h_f + (state.gen[0, start:stop, :] @ h.unsqueeze(-1)).squeeze(
                    -1
                )
                h = torch.cat(
                    (h[:, :start], F.leaky_relu(drive.clamp(-1, 1), 0.01), h[:, stop:]), -1
                )
    assert torch.allclose(got, h)


def test_determinism_and_global_rng_unchanged():
    global_before = torch.random.get_rng_state().clone()
    a, b = small_model(7), small_model(7)
    assert torch.equal(global_before, torch.random.get_rng_state())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    sa, sb = a.reset(2), b.reset(2)
    for _ in range(3):
        oa, sa = a(torch.tensor([0, 1]), torch.tensor([1, 2]), sa)
        ob, sb = b(torch.tensor([0, 1]), torch.tensor([1, 2]), sb)
        assert torch.equal(oa.logits_gen, ob.logits_gen)
        assert torch.equal(sa.gen, sb.gen)
    assert torch.equal(global_before, torch.random.get_rng_state())


def test_paper_sizes():
    config = HierarchicalTEMConfig.paper()
    assert config.sensory == 45
    assert config.compressed == 10
    assert config.modules == (30, 30, 24, 18, 18)
    assert config.project == (10, 10, 8, 6, 6)
    assert config.bptt == 25
    assert config.memory_decay == 0.9999
    assert config.memory_rate == 0.5
    model = HierarchicalTEM(config, generator=gen(0))
    state = model.reset(1)
    assert state.g.shape == (1, 120)
    assert state.gen.shape == (1, 400, 400)


def test_config_validation():
    with pytest.raises(ValueError, match="project"):
        HierarchicalTEMConfig(modules=(4, 3), project=(2,))
    with pytest.raises(ValueError, match="project"):
        HierarchicalTEMConfig(modules=(4,), project=(5,))
    with pytest.raises(ValueError, match="compressed"):
        HierarchicalTEMConfig(sensory=8, compressed=4)


def test_training_learns_to_predict_from_memory():
    # Only the generative path counts: decoding the inferred p just autoencodes the input.
    # Without memory writes L_x_gen stays at ln(10) and accuracy below the baseline.
    config = HierarchicalTEMConfig(
        sensory=10,
        compressed=5,
        modules=(10, 10, 8),
        project=(4, 4, 3),
        hidden=20,
        batch=16,
        bptt=20,
        walk_len=200,
        widths=(4,),
        lr_max=3e-3,
        rate_ramp=200,
        decay_ramp=50,
        latent_ramp=200,
        correction_ramp=200,
    )
    model, history = train(config, steps=300 * config.bptt, seed=0)
    assert sum(row["L_x_gen"] for row in history[-20:]) / 20 < 2.1
    scores = accuracy(model, config, steps=200, seed=987654)
    assert scores["accuracy"] > scores["frequency"]


def test_training_determinism():
    config = small_config()
    _, first = train(config, steps=40, seed=3)
    _, second = train(config, steps=40, seed=3)
    assert first == second


def test_accuracy_is_valid_and_deterministic():
    config = small_config()
    model, _ = train(config, steps=400, seed=7)
    first = accuracy(model, config, steps=30, seed=99)
    second = accuracy(model, config, steps=30, seed=99)
    assert first == second
    assert first["events"] > 0
    assert 0.0 <= first["accuracy"] <= 1.0
    assert 0.0 <= first["frequency"] <= 1.0


def test_accuracy_rejects_short_steps():
    model = small_model()
    with pytest.raises(ValueError, match="steps"):
        accuracy(model, small_config(), steps=5, seed=1)


def test_loss_terms_and_mask():
    model = small_model()
    state = model.reset(2)
    output, _ = model(torch.tensor([0, 1]), torch.tensor([4, 4]), state)
    loss, terms = hierarchical_loss(output, torch.tensor([0, 1]), small_config(), iteration=1)
    assert set(terms) == {
        "L_x_gen",
        "L_x_g",
        "L_x_p",
        "L_p",
        "L_g",
        "reg_g",
        "reg_p",
        "L_p_x",
    }
    expected = 0.5 * (output.p_inf - output.p_memory).square().sum(-1).mean()
    assert torch.allclose(terms["L_p_x"], expected)
    assert torch.isfinite(loss)
    masked, _ = hierarchical_loss(
        output, torch.tensor([0, 1]), small_config(), iteration=1, mask=torch.tensor([True, False])
    )
    assert torch.isfinite(masked)


@pytest.mark.parametrize("retrieve", ["_retrieve_gen", "_retrieve_inf"])
def test_retrieval_is_bounded(retrieve):
    # A strongly inhibitory memory must not drive activity without limit.
    model = small_model()
    memory = -torch.ones(1, 16, 16)
    out = getattr(model, retrieve)(torch.full((1, 16), 5.0), memory)
    assert out.min() >= -0.01
    assert out.max() <= 1.0


def test_empty_memory_keeps_the_path_integrated_prior():
    model = small_model()
    out, state = model(torch.tensor([0]), None, model.reset(1))
    assert torch.equal(out.g_inf, out.g_prior)
    # With a written memory the correction moves g off the prior.
    after, _ = model(torch.tensor([1]), torch.tensor([1]), state)
    assert not torch.equal(after.g_inf, after.g_prior)


def test_plain_fusion_still_runs():
    config = replace(
        small_config(),
        inference_memory_loss=False,
        calibrated_reductions=False,
        reliable_fusion=False,
    )
    model, history = train(config, steps=40, seed=3)
    assert "L_p_x" not in history[-1]
    assert not hasattr(model, "path_sigmas")
