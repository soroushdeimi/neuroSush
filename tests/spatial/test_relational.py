"""Checks for the other TEM graph worlds (neurosush.spatial.relational)."""

from __future__ import annotations

import pytest
import torch

from neurosush.spatial.relational import (
    RelationalWorld,
    action_weights,
    batched_relational_walks,
    family_tree_world,
    hex_world,
    line_world,
    loop_world,
    shiny_indicator,
    square_world,
)


class TestSquare:
    def test_counts_and_inverse(self):
        for width in (8, 9, 10, 11):
            w = square_world(width, sensory=10, seed=1)
            assert w.n_nodes == width * width
            assert w.n_actions == 4
            # every interior node has 4 legal actions, corners 2, edges 3
            deg = w.degree.tolist()
            assert deg[0] == 2  # corner
            assert deg[width // 2] == 3  # edge
            assert deg[(width // 2) * width + width // 2] == 4  # interior
            # right/left and up/down are exact inverses
            for i in range(w.n_nodes):
                if 0 in w.legal_actions(i):
                    assert w.step(w.step(i, 0), 1) == i
                if 2 in w.legal_actions(i):
                    assert w.step(w.step(i, 2), 3) == i

    def test_invalid_width(self):
        with pytest.raises(ValueError, match="width"):
            square_world(1)
        with pytest.raises(ValueError, match="width"):
            square_world(17)


class TestHex:
    def test_counts(self):
        for side, expected in ((5, 61), (6, 91), (7, 127)):
            w = hex_world(side, sensory=10, seed=1)
            assert w.n_nodes == expected
            assert w.n_actions == 6

    def test_neighbours_hand_counted(self):
        # side 2 is a 7-cell hexagon: centre has 6 neighbours, the 6 corners have 3.
        w = hex_world(2, sensory=10, seed=1)
        assert w.n_nodes == 7
        deg = w.degree.tolist()
        assert sorted(deg) == [3, 3, 3, 3, 3, 3, 6]
        centre = deg.index(6)
        # each of the 6 directions from the centre is a distinct neighbour
        assert len({w.step(centre, a) for a in range(6)}) == 6
        # inverse directions: east/west, north-east/south-west, north-west/south-east
        inverse = {0: 1, 1: 0, 2: 5, 5: 2, 3: 4, 4: 3}
        for i in range(w.n_nodes):
            for a in w.legal_actions(i):
                j = w.step(i, a)
                assert w.step(j, inverse[a]) == i

    def test_invalid_side(self):
        with pytest.raises(ValueError, match="side"):
            hex_world(1)


class TestLine:
    def test_counts_and_inverse(self):
        for length in (4, 5, 6):
            w = line_world(length, sensory=10, seed=1)
            assert w.n_nodes == length
            assert w.n_actions == 2 * (length - 1)
            # fully connected: every node reaches every other node
            for i in range(length):
                assert len(w.legal_actions(i)) == length - 1
            # "higher by m" / "lower by m" are inverses
            for i in range(length):
                for m in range(1, length):
                    if i + m < length:
                        assert w.step(w.step(i, 2 * (m - 1)), 2 * (m - 1) + 1) == i
                    if i - m >= 0:
                        assert w.step(w.step(i, 2 * (m - 1) + 1), 2 * (m - 1)) == i

    def test_invalid_length(self):
        with pytest.raises(ValueError, match="length"):
            line_world(1)


class TestFamilyTree:
    def test_counts(self):
        for levels, expected in ((3, 15), (4, 31)):
            w = family_tree_world(levels, sensory=10, seed=1)
            assert w.n_nodes == expected
            assert w.n_actions == 10

    def test_hand_written_rows(self):
        # 15-node tree (levels 3), node i: parent (i-1)//2, children 2i+1, 2i+2.
        # Relation order: parent, child 1, child 2, sibling, grand parent,
        # uncle/aunt, niece/nephew 1, niece/nephew 2, cousin 1, cousin 2.
        w = family_tree_world(3, sensory=10, seed=1)
        expected = {
            0: [-1, 1, 2, -1, -1, -1, -1, -1, -1, -1],
            1: [0, 3, 4, 2, -1, -1, 5, 6, -1, -1],
            4: [1, 9, 10, 3, 0, 2, 7, 8, 5, 6],
            7: [3, -1, -1, 8, 1, 4, -1, -1, 9, 10],
        }
        for i, row in expected.items():
            assert w.transitions[i].tolist() == row

    def test_parent_child_inverse(self):
        w = family_tree_world(4, sensory=10, seed=1)
        n = w.n_nodes
        internal = n - 2**4
        for i in range(internal):
            c1 = w.step(i, 1)
            c2 = w.step(i, 2)
            assert w.step(c1, 0) == i
            assert w.step(c2, 0) == i
            # siblings of each other
            assert w.step(c1, 3) == c2
            assert w.step(c2, 3) == c1

    def test_invalid_levels(self):
        with pytest.raises(ValueError, match="levels"):
            family_tree_world(0)


class TestLoop:
    def test_counts_and_reward(self):
        w = loop_world(8, 4, sensory=10, seed=1)
        assert w.n_nodes == 32
        assert w.n_actions == 1  # forward-only
        # node 0 carries the unique reward label
        assert w.labels[0] == 9  # reserved label sensory - 1
        # nodes at the same position share a lap label; position 0 on later
        # laps keeps the shared label (not the reward)
        for p in range(1, 8):
            assert len({int(w.labels[lap * 8 + p]) for lap in range(4)}) == 1
        pos0 = {int(w.labels[lap * 8]) for lap in range(1, 4)}
        assert len(pos0) == 1
        assert 9 not in pos0
        # the forward action advances one node, wrapping at the end
        for i in range(w.n_nodes):
            assert w.step(i, 0) == (i + 1) % w.n_nodes

    def test_invalid(self):
        with pytest.raises(ValueError, match="positions"):
            loop_world(1, 4)
        with pytest.raises(ValueError, match="sensory"):
            loop_world(8, 4, sensory=1)


class TestWalk:
    def test_fields_brute_force(self):
        w = hex_world(5, sensory=15, seed=7)
        walk = w.random_walk(300, start=0)
        assert walk.nodes.shape == (301,)
        assert walk.actions.shape == (300,)
        assert walk.observations.shape == (301,)
        assert torch.equal(walk.observations, w.labels[walk.nodes])
        assert torch.equal(walk.executed_actions, walk.actions)
        seen: set[int] = {int(walk.nodes[0])}
        edges: set[tuple[int, int]] = set()
        for t in range(300):
            src = int(walk.nodes[t])
            dst = int(walk.nodes[t + 1])
            act = int(walk.actions[t])
            assert w.step(src, act) == dst
            expected = dst in seen and (src, dst) not in edges
            assert bool(walk.novel_edge_to_seen[t]) == expected
            assert float(walk.fraction_seen[t]) == pytest.approx(len(seen) / w.n_nodes)
            seen.add(dst)
            edges.add((src, dst))

    def test_determinism(self):
        a = hex_world(5, sensory=15, seed=3).random_walk(120, start=2)
        b = hex_world(5, sensory=15, seed=3).random_walk(120, start=2)
        torch.testing.assert_close(a.nodes, b.nodes)
        torch.testing.assert_close(a.actions, b.actions)
        c = hex_world(5, sensory=15, seed=4).random_walk(120, start=2)
        assert not torch.equal(a.nodes, c.nodes)

    def test_biases_change_selection(self):
        base = square_world(8, sensory=10, seed=5).random_walk(400, start=0)
        straight = square_world(8, sensory=10, seed=5).random_walk(400, start=0, straight=5.0)

        # a strong straight bias should produce more repeated actions
        def repeats(walk: torch.Tensor) -> int:
            return int((walk[1:] == walk[:-1]).sum())

        assert repeats(straight.actions) > repeats(base.actions)

    def test_shiny_indicator(self):
        w = square_world(4, sensory=10, seed=5)
        shiny = torch.zeros(w.n_nodes, dtype=torch.bool)
        shiny[0] = True
        walk = w.random_walk(200, start=3, shiny=shiny, shiny_strength=100.0)
        # with an overwhelming shiny weight the walk should visit node 0
        assert 0 in walk.nodes.tolist()
        # the per-step indicator marks exactly the steps at a shiny node
        indicator = shiny_indicator(walk, shiny)
        assert indicator.shape == walk.nodes.shape
        assert torch.equal(indicator, shiny[walk.nodes])
        assert int(indicator.sum()) == int((walk.nodes == 0).sum())

    def test_invalid_walk_args(self):
        w = square_world(4, sensory=10, seed=5)
        with pytest.raises(ValueError, match="steps"):
            w.random_walk(-1)
        with pytest.raises(ValueError, match="start"):
            w.random_walk(10, start=99)
        with pytest.raises(ValueError, match="shiny"):
            w.random_walk(10, shiny=torch.zeros(3, dtype=torch.bool))
        with pytest.raises(ValueError, match="nonnegative"):
            w.random_walk(10, straight=-1.0)

    def test_step_invalid(self):
        w = square_world(4, sensory=10, seed=5)
        with pytest.raises(ValueError, match=r"node|action"):
            w.step(0, 9)
        with pytest.raises(ValueError, match="not allowed"):
            w.step(0, 1)  # left from the left edge


class TestActionWeights:
    def test_uniform_when_no_bias(self):
        w = square_world(4, sensory=10, seed=5)
        weights = action_weights(w, 5, None)
        legal = w.legal_actions(5)
        assert all(weights[a] == 1.0 for a in legal)
        assert all(weights[a] == 0.0 for a in range(w.n_actions) if a not in legal)

    def test_straight_boosts_repeat(self):
        w = square_world(4, sensory=10, seed=5)
        weights = action_weights(w, 5, 0, straight=2.0)
        assert weights[0] == 3.0
        assert weights[1] == 1.0

    def test_boundary_boosts_along_wall(self):
        # node 1 (top edge, degree 3) moving right to node 2 (degree 3): the
        # destination is on the boundary (degree < max_degree 4) even though it
        # is not fewer than the current node, so the boundary bias must apply.
        w = square_world(4, sensory=10, seed=5)
        assert w.max_degree == 4
        assert int(w.degree[1]) == 3
        assert int(w.degree[2]) == 3
        weights = action_weights(w, 1, None, boundary=2.0)
        assert weights[0] == 3.0  # right, toward the boundary

    def test_invalid_strengths(self):
        w = square_world(4, sensory=10, seed=5)
        with pytest.raises(ValueError, match="nonnegative"):
            action_weights(w, 5, None, boundary=-1.0)


class TestBatch:
    def test_shapes_and_determinism(self):
        worlds = [hex_world(5, sensory=10, seed=100 + i) for i in range(3)]
        bw = batched_relational_walks(worlds, 40)
        assert bw.batch_size == 3
        assert bw.steps == 40
        assert bw.nodes.shape == (3, 41)
        assert bw.actions.shape == (3, 40)
        assert bw.novel_edge_to_seen.dtype == torch.bool
        assert bw.fraction_seen.dtype == torch.float32
        again = batched_relational_walks(
            [hex_world(5, sensory=10, seed=100 + i) for i in range(3)], 40
        )
        torch.testing.assert_close(bw.nodes, again.nodes)

    def test_row_matches_single(self):
        seeds = (11, 12, 13)
        worlds = [hex_world(5, sensory=10, seed=s) for s in seeds]
        bw = batched_relational_walks(worlds, 25)
        for i, s in enumerate(seeds):
            single = hex_world(5, sensory=10, seed=s).random_walk(25)
            torch.testing.assert_close(bw.nodes[i], single.nodes)
            torch.testing.assert_close(bw.actions[i], single.actions)

    def test_mismatched_actions_rejected(self):
        with pytest.raises(ValueError, match="n_actions"):
            batched_relational_walks([square_world(4, seed=1), hex_world(2, seed=1)], 10)

    def test_empty_and_steps(self):
        with pytest.raises(ValueError, match="worlds"):
            batched_relational_walks([], 10)
        with pytest.raises(ValueError, match="steps"):
            batched_relational_walks([square_world(4, seed=1)], 0)


class TestBase:
    def test_invalid_transitions(self):
        bad = torch.tensor([[0, 5], [1, -1]], dtype=torch.long)
        with pytest.raises(ValueError, match="transitions"):
            RelationalWorld(bad, sensory=10, seed=0)
        with pytest.raises(ValueError, match="sensory"):
            RelationalWorld(torch.tensor([[0, 1], [1, 0]]), sensory=0, seed=0)
        with pytest.raises(ValueError, match="labels"):
            RelationalWorld(
                torch.tensor([[0, 1], [1, 0]]),
                sensory=10,
                seed=0,
                labels=torch.tensor([0, 99]),
            )
