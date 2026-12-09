import pytest
import torch

from neurosush.tem.hierarchy import (
    bind_subsampled,
    block_mask,
    hierarchical_attractor,
    stream_iterations,
    stream_iterations_all,
    stream_slices,
    subsample_first,
)


def test_block_mask_hand_value():
    # Stream 0 (rows 0-1) receives from both streams; stream 1 (rows 2-3) only from itself.
    expected = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 0, 1, 1],
            [0, 0, 1, 1],
        ],
        dtype=torch.float,
    )
    assert torch.equal(block_mask((2, 2)), expected)
    # Three streams of one unit each: upper triangular including the diagonal.
    assert torch.equal(
        block_mask((1, 1, 1)),
        torch.tensor([[1, 1, 1], [0, 1, 1], [0, 0, 1]], dtype=torch.float),
    )


def test_block_mask_rejects_bad_sizes():
    with pytest.raises(ValueError, match="sizes"):
        block_mask((2, 0))
    with pytest.raises(ValueError, match="sizes"):
        block_mask(())


def test_stream_iterations_hand_values():
    assert stream_iterations_all(5) == (5, 4, 3, 2, 1)
    assert stream_iterations(5, 0) == 5
    assert stream_iterations(5, 4) == 1
    assert stream_iterations(3, 2) == 1
    with pytest.raises(ValueError, match="stream"):
        stream_iterations(3, 3)
    with pytest.raises(ValueError, match="n_streams"):
        stream_iterations(0, 0)


def test_stream_slices_hand_value():
    assert stream_slices((4, 3, 3)) == [(0, 4), (4, 7), (7, 10)]
    with pytest.raises(ValueError, match="sizes"):
        stream_slices((2, -1))


def test_subsample_first_hand_value():
    g = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert torch.equal(subsample_first(g, 2), torch.tensor([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="p"):
        subsample_first(g, 5)
    with pytest.raises(ValueError, match="p"):
        subsample_first(g, 0)


def test_bind_subsampled_hand_value():
    # First 2 of g bind to x: leaky_relu(outer) with positive values is the outer product.
    g = torch.tensor([[1.0, 0.5, 9.0]])
    x = torch.tensor([[0.2, 0.4]])
    assert torch.equal(bind_subsampled(g, x, 2), torch.tensor([[0.2, 0.4, 0.1, 0.2]]))


def test_hierarchical_attractor_is_synchronous_and_counts_iterations():
    # Two 1-unit streams. memory[1, 0] = 1 makes stream 1 read stream 0's value,
    # which is what separates a synchronous step from a sequential one.
    # retention 0.5, leaky_relu is the identity here (all drives positive), cap 10.
    memory = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    cue = torch.ones(2)
    result = hierarchical_attractor(cue, memory, (1, 1), retention=0.5, cap=10.0)
    # Synchronous: r=0 updates both from h=[1,1] -> [0.5, 1.5]; r=1 updates only
    # stream 0 (stream 1 runs 1 iteration) -> [0.25, 1.5]. A sequential update of
    # stream 1 would read stream 0's already-updated 0.5 and give [0.25, 1.0].
    assert torch.allclose(result, torch.tensor([0.25, 1.5]))


def test_hierarchical_attractor_higher_stream_ignores_lower_stream():
    # A masked memory: stream 1 (rows 2-3) only reads its own columns, so its output
    # must not depend on stream 0's cue.
    mask = block_mask((2, 2))
    memory = torch.tensor(
        [
            [0.3, 0.1, 0.2, 0.4],
            [0.2, 0.5, 0.1, 0.3],
            [0.0, 0.0, 0.6, 0.2],
            [0.0, 0.0, 0.1, 0.7],
        ]
    )
    assert torch.equal(memory, memory * mask)
    cue_a = torch.tensor([1.0, 1.0, 0.5, 0.5])
    cue_b = torch.tensor([9.0, 9.0, 0.5, 0.5])
    out_a = hierarchical_attractor(cue_a, memory, (2, 2), retention=0.5, cap=10.0)
    out_b = hierarchical_attractor(cue_b, memory, (2, 2), retention=0.5, cap=10.0)
    assert torch.equal(out_a[2:], out_b[2:])
    assert not torch.equal(out_a[:2], out_b[:2])


def test_hierarchical_attractor_rejects_mismatched_dims():
    with pytest.raises(ValueError, match="cue dim"):
        hierarchical_attractor(torch.ones(3), torch.eye(4), (2, 2))
    with pytest.raises(ValueError, match="sum"):
        hierarchical_attractor(torch.ones(4), torch.eye(4), (2, 1))
