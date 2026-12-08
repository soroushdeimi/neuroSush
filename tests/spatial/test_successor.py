"""Tests for the successor representation (Dayan 1993; Stachenfeld et al. 2017)."""

from __future__ import annotations

import itertools

import pytest
import torch

from neurosush.spatial import successor
from neurosush.spatial.graph_world import GraphWorld
from neurosush.spatial.successor import (
    sr_td_update,
    successor_eigenvectors,
    successor_matrix,
    successor_value,
    transition_matrix,
    transition_matrix_from_walks,
    transition_table,
    truncated_series,
    value_iteration,
)


class TestTransitionTable:
    def test_table_matches_world_step(self):
        world = GraphWorld(5, seed=1)
        table = transition_table(world)
        assert table.shape == (world.size, len(world.deltas))
        for i in range(world.size):
            for a in range(len(world.deltas)):
                assert int(table[i, a]) == world.step(i, a)

    def test_track_table(self):
        world = GraphWorld(40, track=True, seed=0)
        table = transition_table(world)
        assert table.shape == (40, 3)
        # middle node, right action moves +1
        assert int(table[10, 0]) == 11
        assert int(table[10, 1]) == 9
        assert int(table[10, 2]) == 10


class TestTransitionMatrix:
    def test_rows_sum_to_one_and_match_table(self):
        world = GraphWorld(6, seed=3)
        transition = transition_matrix(transition_table(world))
        assert transition.shape == (world.size, world.size)
        torch.testing.assert_close(transition.sum(1), torch.ones(world.size, dtype=torch.float64))
        # node 0 (corner): right->1, left rejected->0, up->6, down rejected->0, stay->0
        # destinations {1,0,6,0,0} -> transition[0,0]=0.6, transition[0,1]=0.2, transition[0,6]=0.2
        assert float(transition[0, 0]) == pytest.approx(0.6)
        assert float(transition[0, 1]) == pytest.approx(0.2)
        assert float(transition[0, 6]) == pytest.approx(0.2)

    def test_minus_one_is_not_allowed(self):
        # 3 nodes. node 0: action 0 -> 1, action 1 not allowed (-1), action 2 -> 2
        # uniform over the two allowed actions: transition[0,1]=0.5, transition[0,2]=0.5
        table = torch.tensor([[1, -1, 2], [0, 1, 2], [0, 1, 2]], dtype=torch.long)
        transition = transition_matrix(table)
        assert float(transition[0, 1]) == pytest.approx(0.5)
        assert float(transition[0, 2]) == pytest.approx(0.5)
        assert float(transition[0, 0]) == pytest.approx(0.0)
        # node 1: all three allowed, uniform
        torch.testing.assert_close(transition[1], torch.full((3,), 1.0 / 3.0, dtype=torch.float64))

    def test_node_with_no_allowed_action_is_an_error(self):
        table = torch.tensor([[-1, -1], [0, 1]], dtype=torch.long)
        with pytest.raises(ValueError, match="no allowed action"):
            transition_matrix(table)

    def test_invalid_table(self):
        with pytest.raises(ValueError, match="2-D"):
            transition_matrix(torch.zeros(4))
        with pytest.raises(ValueError, match="at least one action"):
            transition_matrix(torch.zeros(3, 0, dtype=torch.long))
        with pytest.raises(ValueError, match="destinations"):
            transition_matrix(torch.tensor([[0, 5]], dtype=torch.long))
        with pytest.raises(ValueError, match="destinations"):
            transition_matrix(torch.tensor([[0, -2]], dtype=torch.long))

    def test_stays_on_device_and_dtype(self):
        table = torch.tensor([[1, 0], [0, 1]], dtype=torch.long)
        transition = transition_matrix(table)
        assert transition.dtype == torch.float64
        assert transition.device == table.device


class TestTransitionMatrixFromWalks:
    def test_hand_value(self):
        # departures: 0->1, 1->0, 0->2, 2->1, 1->1
        # from 0: {1,2} -> transition[0,1]=0.5, transition[0,2]=0.5
        # from 1: {0,1} -> transition[1,0]=0.5, transition[1,1]=0.5
        # from 2: {1}   -> transition[2,1]=1.0
        walks = [torch.tensor([0, 1, 0, 2, 1, 1])]
        transition = transition_matrix_from_walks(walks)
        assert transition.shape == (3, 3)
        assert float(transition[0, 1]) == pytest.approx(0.5)
        assert float(transition[0, 2]) == pytest.approx(0.5)
        assert float(transition[1, 0]) == pytest.approx(0.5)
        assert float(transition[1, 1]) == pytest.approx(0.5)
        assert float(transition[2, 1]) == pytest.approx(1.0)

    def test_never_departed_row_is_zero(self):
        walks = [torch.tensor([0, 1])]
        transition = transition_matrix_from_walks(walks)
        assert float(transition[0, 1]) == pytest.approx(1.0)
        # node 1 is only ever arrived at, never departed from: zero row
        assert transition[1].sum() == 0.0

    def test_invalid_walks(self):
        with pytest.raises(ValueError, match="non-empty"):
            transition_matrix_from_walks([])
        with pytest.raises(ValueError, match="1-D"):
            transition_matrix_from_walks([torch.zeros(2, 2, dtype=torch.long)])
        with pytest.raises(ValueError, match="nonnegative"):
            transition_matrix_from_walks([torch.tensor([0, -1])])


class TestSuccessorMatrix:
    def test_one_node_hand_value(self):
        # matrix = 1 / (1 - gamma * t); t=0.5, gamma=0.8 -> 1/0.6
        transition = torch.tensor([[0.5]])
        matrix = successor_matrix(transition, 0.8)
        assert float(matrix[0, 0]) == pytest.approx(1.0 / 0.6)

    def test_chain_closed_form_hand_value(self):
        # chain 0->1->2->2, gamma=0.5, reward only at node 2: matrix @ r = [0.5, 1, 2]
        transition = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        matrix = successor_matrix(transition, 0.5)
        r = torch.tensor([0.0, 0.0, 1.0])
        torch.testing.assert_close(successor_value(matrix, r), torch.tensor([0.5, 1.0, 2.0]))

    def test_closed_form_equals_truncated_series(self):
        transition = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64)
        gamma = 0.6
        matrix = successor_matrix(transition, gamma)
        approx = truncated_series(transition, gamma, terms=200)
        torch.testing.assert_close(approx, matrix, rtol=1e-9, atol=1e-9)

    def test_keeps_dtype_and_device(self):
        transition = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float32)
        matrix = successor_matrix(transition, 0.5)
        assert matrix.dtype == torch.float32
        assert matrix.device == transition.device

    def test_invalid(self):
        with pytest.raises(ValueError, match="square"):
            successor_matrix(torch.zeros(2, 3), 0.5)
        with pytest.raises(ValueError, match="gamma"):
            successor_matrix(torch.eye(2), 1.0)
        with pytest.raises(ValueError, match="gamma"):
            successor_matrix(torch.eye(2), -0.1)


class TestSuccessorValue:
    def test_hand_value(self):
        matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        r = torch.tensor([1.0, -1.0])
        torch.testing.assert_close(successor_value(matrix, r), torch.tensor([-1.0, -1.0]))

    def test_shape_mismatch(self):
        with pytest.raises(ValueError, match="r must have shape"):
            successor_value(torch.eye(2), torch.zeros(3))


class TestEigenvectors:
    def test_symmetric_eigenvalue_equation_and_sorting(self):
        transition = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64)
        matrix = successor_matrix(transition, 0.5)
        result = successor_eigenvectors(matrix)
        lam = result.eigenvalues
        vecs = result.eigenvectors
        # eigenvalues sorted by descending magnitude
        assert float(lam[0].abs()) >= float(lam[1].abs())
        # eigenvalue equation matrix @ v = lam * v for each column
        matrix_c = matrix.to(torch.complex128)
        for j in range(2):
            torch.testing.assert_close(
                matrix_c @ vecs[:, j], lam[j] * vecs[:, j], rtol=1e-8, atol=1e-8
            )
        # phase fix: the largest-magnitude entry of each column is real and nonnegative
        for j in range(2):
            pivot = int(vecs[:, j].abs().argmax())
            entry = vecs[pivot, j]
            assert float(entry.imag) == pytest.approx(0.0, abs=1e-8)
            assert float(entry.real) >= 0.0

    def test_deterministic_across_calls(self):
        transition = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        matrix = successor_matrix(transition, 0.5)
        a = successor_eigenvectors(matrix)
        b = successor_eigenvectors(matrix)
        torch.testing.assert_close(a.eigenvalues, b.eigenvalues)
        torch.testing.assert_close(a.eigenvectors, b.eigenvectors)

    def test_invalid(self):
        with pytest.raises(ValueError, match="square"):
            successor_eigenvectors(torch.zeros(2, 3))


class TestValueIteration:
    def test_converges_to_closed_form_on_chain(self):
        transition = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        gamma = 0.5
        r = torch.tensor([0.0, 0.0, 1.0])
        x = torch.zeros(3)
        for _ in range(400):
            x = value_iteration(x, r, transition, gamma, alpha=0.5)
        torch.testing.assert_close(x, torch.tensor([0.5, 1.0, 2.0]), rtol=1e-6, atol=1e-6)

    def test_single_step_hand_value(self):
        # x=0, r=[1,0], transition=[[0,1],[0,0]], gamma=0.5, alpha=0.5
        # target = r + 0.5*transition@0 = [1,0]; x' = 0 + 0.5*([1,0]-0) = [0.5, 0]
        transition = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
        x = value_iteration(torch.zeros(2), torch.tensor([1.0, 0.0]), transition, 0.5, alpha=0.5)
        torch.testing.assert_close(x, torch.tensor([0.5, 0.0]))

    def test_invalid(self):
        transition = torch.eye(2)
        with pytest.raises(ValueError, match="shape"):
            value_iteration(torch.zeros(3), torch.zeros(2), transition, 0.5, 0.5)
        with pytest.raises(ValueError, match="gamma"):
            value_iteration(torch.zeros(2), torch.zeros(2), transition, 1.0, 0.5)
        with pytest.raises(ValueError, match="alpha"):
            value_iteration(torch.zeros(2), torch.zeros(2), transition, 0.5, 0.0)


class TestSrTdUpdate:
    def test_single_step_hand_value(self):
        # M = I, state=0, next=1, gamma=0.5, alpha=0.5
        # M[0] += 0.5 * (onehot(0) + 0.5*M[1] - M[0]) = e0 + 0.5*(e0 + 0.5*e1 - e0)
        #      = e0 + 0.5*(0.5*e1) = e0 + 0.25*e1
        matrix = torch.eye(2)
        result = sr_td_update(matrix, 0, 1, 0.5, 0.5)
        torch.testing.assert_close(result[0], torch.tensor([1.0, 0.25]))
        # row 1 is untouched
        torch.testing.assert_close(result[1], torch.tensor([0.0, 1.0]))
        # input is not mutated
        torch.testing.assert_close(matrix, torch.eye(2))

    def test_converges_to_closed_form_on_deterministic_cycle(self):
        # deterministic cycle 0->1->2->0, gamma=0.5. Repeated TD updates along the cycle
        # converge to successor_matrix of the cycle's transition matrix.
        cycle = [0, 1, 2, 0, 1, 2]
        transition = torch.zeros(3, 3)
        for s, s_next in itertools.pairwise(cycle):
            transition[s, s_next] = 1.0
        gamma = 0.5
        target = successor_matrix(transition, gamma)
        matrix = torch.zeros(3, 3)
        for _ in range(200):  # many passes over the cycle
            for s, s_next in itertools.pairwise(cycle):
                matrix = sr_td_update(matrix, s, s_next, gamma, alpha=0.5)
        torch.testing.assert_close(matrix, target, rtol=1e-4, atol=1e-4)

    def test_invalid(self):
        matrix = torch.eye(2)
        with pytest.raises(ValueError, match="square"):
            sr_td_update(torch.zeros(2, 3), 0, 1, 0.5, 0.5)
        with pytest.raises(ValueError, match="in \\[0, 2\\)"):
            sr_td_update(matrix, 2, 0, 0.5, 0.5)
        with pytest.raises(ValueError, match="gamma"):
            sr_td_update(matrix, 0, 1, 1.0, 0.5)
        with pytest.raises(ValueError, match="alpha"):
            sr_td_update(matrix, 0, 1, 0.5, 0.0)


class TestTruncatedSeries:
    def test_first_term_is_identity(self):
        transition = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        torch.testing.assert_close(truncated_series(transition, 0.6, terms=1), torch.eye(2))

    def test_invalid(self):
        with pytest.raises(ValueError, match="square"):
            truncated_series(torch.zeros(2, 3), 0.5, 5)
        with pytest.raises(ValueError, match="gamma"):
            truncated_series(torch.eye(2), 1.0, 5)
        with pytest.raises(ValueError, match="terms"):
            truncated_series(torch.eye(2), 0.5, 0)


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


@mps
def test_successor_functions_run_on_mps():
    table = torch.tensor([[1, 0], [0, 1]], device="mps")
    transition = successor.transition_matrix(table)
    assert transition.device.type == "mps"
    assert transition.sum(1).tolist() == [1.0, 1.0]
    walks = successor.transition_matrix_from_walks([torch.tensor([0, 1, 0], device="mps")])
    assert walks.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    values = successor.successor_eigenvectors(walks).eigenvalues
    assert values.device.type == "mps"
    assert values.abs().tolist() == pytest.approx([1.0, 1.0])
