"""The other TEM graph worlds: square, hexagonal, transitive line, family tree, loop.

Each world is a directed transition table over a fixed action set; a random walk
draws legal actions only and reuses the shared :class:`~neurosush.spatial.graph_world.Walk`.

Deviations:
    Square widths 8--11, hex side 5--7 (61/91/127 states), line length 4--6 and
    family-tree levels 3--4 (15/31 states) follow the 2020 PDF p.18; smaller sizes
    are accepted for tests.
    The four-lap loop uses 8 positions per lap and 4 laps (2020 PDF p.18); the
    first state of the loop (node 0) carries the unique reward observation,
    reserving label ``sensory - 1``.
    Behaviour biases (straight, boundary, shiny) are described qualitatively on
    2020 PDF p.26 with no numeric strengths; the strengths are free parameters.
    The transitive-inference action is one index per (direction, magnitude)
    pair, while 2020 PDF p.26 describes a two-element action (direction and
    magnitude as separate components).
    The loop is forward-only (a single action), our choice: the animals run one
    way around the track.
    There is no stay action: every action is legal and always moves, so
    ``executed_actions`` equals ``actions``.
    Observations are sampled with replacement and may alias different nodes.
"""

from __future__ import annotations

import torch

from neurosush.spatial.batch import BatchedWalk
from neurosush.spatial.graph_world import Walk


def action_weights(
    world: RelationalWorld,
    node: int,
    prev_action: int | None,
    *,
    straight: float = 0.0,
    boundary: float = 0.0,
    shiny: torch.Tensor | None = None,
    shiny_strength: float = 0.0,
) -> list[float]:
    """Return per-action selection weights for one step (2020 PDF p.26, no values given).

    Every legal action starts at weight 1. ``straight`` adds to the action that
    repeats ``prev_action``; ``boundary`` adds to actions whose destination has
    fewer legal actions than the world's maximum (so moves toward and along a
    boundary are favoured); ``shiny_strength`` adds to actions whose destination
    is marked shiny. Illegal actions keep weight 0.
    """
    if straight < 0 or boundary < 0 or shiny_strength < 0:
        raise ValueError(
            f"bias strengths must be nonnegative, got straight={straight}, "
            f"boundary={boundary}, shiny_strength={shiny_strength}"
        )
    weights = [0.0] * world.n_actions
    for a in world.legal_actions(node):
        weights[a] = 1.0
        dest = int(world.transitions[node, a])
        if prev_action is not None and a == prev_action:
            weights[a] += straight
        if int(world.degree[dest]) < world.max_degree:
            weights[a] += boundary
        if shiny is not None and bool(shiny[dest]):
            weights[a] += shiny_strength
    return weights


def shiny_indicator(walk: Walk, shiny: torch.Tensor) -> torch.Tensor:
    """Return a boolean mask of shape ``(T+1,)``: whether each visited node is shiny.

    This is the per-step ``s_t`` indicator of 2020 PDF p.26 (whether the agent is
    at a 'shiny' state), derived from a walk's node sequence and a node mask.
    """
    if shiny.dim() != 1:
        raise ValueError(f"shiny must be 1-D, got shape {tuple(shiny.shape)}")
    return shiny[walk.nodes]


class RelationalWorld:
    """A graph world defined by a transition table and per-node observation labels.

    ``transitions`` has shape ``(n_nodes, n_actions)``; entry ``(i, a)`` is the
    destination node of action ``a`` from node ``i``, or ``-1`` when the action is
    not allowed there. Observation labels are in ``[0, sensory)``.
    """

    def __init__(
        self,
        transitions: torch.Tensor,
        *,
        sensory: int,
        seed: int,
        labels: torch.Tensor | None = None,
    ) -> None:
        if sensory < 1:
            raise ValueError(f"sensory must be positive, got {sensory}")
        if transitions.dim() != 2:
            raise ValueError(f"transitions must be 2-D, got shape {tuple(transitions.shape)}")
        n_nodes, n_actions = transitions.shape
        if n_nodes < 1 or n_actions < 1:
            raise ValueError(f"transitions must be nonempty, got shape {tuple(transitions.shape)}")
        if (transitions < -1).any() or (transitions >= n_nodes).any():
            raise ValueError(f"transitions entries must lie in [-1, {n_nodes - 1}]")
        self.transitions: torch.Tensor = transitions
        self.n_nodes: int = n_nodes
        self.n_actions: int = n_actions
        self.sensory: int = sensory
        self.generator: torch.Generator = torch.Generator().manual_seed(seed)
        if labels is None:
            labels = torch.randint(sensory, (n_nodes,), generator=self.generator)
        else:
            if labels.shape != (n_nodes,):
                raise ValueError(f"labels must have shape ({n_nodes},), got {tuple(labels.shape)}")
            if (labels < 0).any() or (labels >= sensory).any():
                raise ValueError(f"labels must lie in [0, {sensory - 1}]")
        self.labels: torch.Tensor = labels
        self.degree: torch.Tensor = (transitions >= 0).sum(dim=1)
        self.max_degree: int = int(self.degree.max())

    def step(self, node: int, action: int) -> int:
        """Return the destination of ``action`` from ``node``; raise if not allowed."""
        if not 0 <= node < self.n_nodes or not 0 <= action < self.n_actions:
            raise ValueError(f"invalid node={node} or action={action}")
        dest = int(self.transitions[node, action])
        if dest < 0:
            raise ValueError(f"action={action} is not allowed at node={node}")
        return dest

    def legal_actions(self, node: int) -> list[int]:
        """Return the actions allowed at ``node``, in action-index order."""
        if not 0 <= node < self.n_nodes:
            raise ValueError(f"invalid node={node}")
        return [a for a in range(self.n_actions) if int(self.transitions[node, a]) >= 0]

    def random_walk(
        self,
        steps: int,
        *,
        start: int | None = None,
        straight: float = 0.0,
        boundary: float = 0.0,
        shiny: torch.Tensor | None = None,
        shiny_strength: float = 0.0,
    ) -> Walk:
        """Sample a walk over legal actions, optionally biased by straight/boundary/shiny.

        ``straight``/``boundary``/``shiny_strength`` are nonnegative weight boosts
        (2020 PDF p.26, no numeric values given). ``shiny`` is a boolean mask of
        shape ``(n_nodes,)`` marking shiny destination nodes. A novel edge is
        directed, must change node, and its destination must have been visited
        before the transition; the fraction is measured before the transition.
        """
        if steps < 0:
            raise ValueError(f"steps must be nonnegative, got {steps}")
        if straight < 0 or boundary < 0 or shiny_strength < 0:
            raise ValueError(
                f"bias strengths must be nonnegative, got straight={straight}, "
                f"boundary={boundary}, shiny_strength={shiny_strength}"
            )
        if shiny is not None and shiny.shape != (self.n_nodes,):
            raise ValueError(f"shiny must have shape ({self.n_nodes},), got {tuple(shiny.shape)}")
        node = (
            int(torch.randint(self.n_nodes, (), generator=self.generator))
            if start is None
            else start
        )
        if not 0 <= node < self.n_nodes:
            raise ValueError(f"invalid start={node}")
        actions: list[int] = []
        nodes: list[int] = [node]
        novel: list[bool] = []
        fractions: list[float] = []
        visited: set[int] = {node}
        edges: set[tuple[int, int]] = set()
        prev_action: int | None = None
        for _ in range(steps):
            weights = action_weights(
                self,
                node,
                prev_action,
                straight=straight,
                boundary=boundary,
                shiny=shiny,
                shiny_strength=shiny_strength,
            )
            legal = [a for a in range(self.n_actions) if weights[a] > 0]
            probs = torch.tensor([weights[a] for a in legal], dtype=torch.float32)
            pick = int(torch.multinomial(probs, 1, generator=self.generator).item())
            action = legal[pick]
            dest = int(self.transitions[node, action])
            actions.append(action)
            novel.append(dest in visited and (node, dest) not in edges)
            fractions.append(len(visited) / self.n_nodes)
            edges.add((node, dest))
            visited.add(dest)
            node = dest
            nodes.append(node)
            prev_action = action
        ids = torch.tensor(nodes, dtype=torch.long)
        acts = torch.tensor(actions, dtype=torch.long)
        return Walk(
            nodes=ids,
            observations=self.labels[ids],
            actions=acts,
            novel_edge_to_seen=torch.tensor(novel, dtype=torch.bool),
            fraction_seen=torch.tensor(fractions, dtype=torch.float32),
            executed_actions=acts,
        )


def square_world(width: int, *, sensory: int = 20, seed: int = 0) -> RelationalWorld:
    """Build a 4-connected square world of ``width`` x ``width`` nodes (2020 PDF p.18).

    Node ``i`` is row ``i // width``, column ``i % width``. Actions are
    right, left, up, down; moves off the edge are not allowed.
    """
    if not 2 <= width <= 16:
        raise ValueError(f"invalid width={width}")
    n = width * width
    trans = torch.full((n, 4), -1, dtype=torch.long)
    for y in range(width):
        for x in range(width):
            i = y * width + x
            if x + 1 < width:
                trans[i, 0] = y * width + (x + 1)
            if x - 1 >= 0:
                trans[i, 1] = y * width + (x - 1)
            if y - 1 >= 0:
                trans[i, 2] = (y - 1) * width + x
            if y + 1 < width:
                trans[i, 3] = (y + 1) * width + x
    return RelationalWorld(trans, sensory=sensory, seed=seed)


def line_world(length: int, *, sensory: int = 20, seed: int = 0) -> RelationalWorld:
    """Build a fully connected ordered line of ``length`` nodes (2020 PDF p.18).

    Nodes are ordered 0..length-1. From any node, every other node is reachable;
    the action encodes direction and magnitude: for each magnitude ``m`` in
    1..length-1 there is a "higher by m" action (index ``2 * (m - 1)``) and a
    "lower by m" action (index ``2 * (m - 1) + 1``).
    """
    if not 2 <= length <= 16:
        raise ValueError(f"invalid length={length}")
    n = length
    n_actions = 2 * (length - 1)
    trans = torch.full((n, n_actions), -1, dtype=torch.long)
    for i in range(n):
        for m in range(1, length):
            if i + m < n:
                trans[i, 2 * (m - 1)] = i + m
            if i - m >= 0:
                trans[i, 2 * (m - 1) + 1] = i - m
    return RelationalWorld(trans, sensory=sensory, seed=seed)


def _family_targets(i: int, n: int) -> list[int]:
    """Return the 10 relation targets for node ``i``; ``-1`` when the relative is absent.

    Node ``i`` has parent ``(i - 1) // 2`` and children ``2 * i + 1`` (child 1)
    and ``2 * i + 2`` (child 2). The relation order is our own choice:
    parent, child 1, child 2, sibling, grand parent, uncle/aunt, niece/nephew 1,
    niece/nephew 2, cousin 1, cousin 2.
    """

    def parent(x: int) -> int:
        return (x - 1) // 2

    def child1(x: int) -> int:
        return 2 * x + 1

    def child2(x: int) -> int:
        return 2 * x + 2

    def ok(x: int | None) -> int:
        return x if x is not None and 0 <= x < n else -1

    def sibling_of(x: int) -> int | None:
        if x == 0:
            return None
        p = parent(x)
        s = child2(p) if x == child1(p) else child1(p)
        return s if 0 <= s < n else None

    p = parent(i) if i > 0 else None
    s = sibling_of(i)
    gp = parent(p) if p is not None and p > 0 else None
    au = sibling_of(p) if p is not None else None
    return [
        ok(p),
        ok(child1(i)),
        ok(child2(i)),
        ok(s),
        ok(gp),
        ok(au),
        ok(child1(s)) if s is not None else -1,
        ok(child2(s)) if s is not None else -1,
        ok(child1(au)) if au is not None else -1,
        ok(child2(au)) if au is not None else -1,
    ]


def family_tree_world(levels: int, *, sensory: int = 20, seed: int = 0) -> RelationalWorld:
    """Build a binary family tree of ``levels`` levels (2020 PDF p.18).

    Node ``i`` has parent ``(i - 1) // 2`` and children ``2 * i + 1`` and
    ``2 * i + 2``. There are ``2 ** (levels + 1) - 1`` nodes (15, 31 for levels
    3, 4). The 10 actions are the relations of :func:`_family_targets`; an
    action is allowed at a node only when that relative exists.
    """
    if not 1 <= levels <= 8:
        raise ValueError(f"invalid levels={levels}")
    n = 2 ** (levels + 1) - 1
    trans = torch.full((n, 10), -1, dtype=torch.long)
    for i in range(n):
        for a, j in enumerate(_family_targets(i, n)):
            if j >= 0:
                trans[i, a] = j
    return RelationalWorld(trans, sensory=sensory, seed=seed)


def loop_world(
    positions: int = 8,
    laps: int = 4,
    *,
    sensory: int = 20,
    seed: int = 0,
) -> RelationalWorld:
    """Build a circular track of ``positions`` nodes repeated for ``laps`` laps.

    The task set-up of Sun et al. (2020) as described on 2020 PDF p.18: the true
    state space is ``positions * laps`` nodes, and the sensory observations are
    identical on each lap except that the first state of the loop (node 0)
    carries a unique reward observation. There is a single forward action.
    """
    if not 2 <= positions <= 40:
        raise ValueError(f"invalid positions={positions}")
    if not 1 <= laps <= 16:
        raise ValueError(f"invalid laps={laps}")
    if sensory < 2:
        raise ValueError(f"sensory must be at least 2 for the reward label, got {sensory}")
    n = positions * laps
    trans = torch.full((n, 1), -1, dtype=torch.long)
    for i in range(n):
        trans[i, 0] = (i + 1) % n
    # draw the shared lap labels first, then overwrite node 0 with the reward
    labels = torch.randint(sensory - 1, (positions,), generator=torch.Generator().manual_seed(seed))
    labels = labels.repeat(laps)
    labels[0] = sensory - 1
    return RelationalWorld(trans, sensory=sensory, seed=seed, labels=labels)


def hex_world(side: int, *, sensory: int = 20, seed: int = 0) -> RelationalWorld:
    """Build a 6-connected hexagonal world of side length ``side`` (2020 PDF p.18).

    Cells are axial coordinates ``(q, r)`` with ``|q|, |r|, |q + r| <= side - 1``
    (a hexagon of side ``side``), giving ``3 * side * (side - 1) + 1`` nodes:
    61, 91, 127 for side 5, 6, 7. Actions are the six directions
    east, west, north-east, north-west, south-east, south-west.
    """
    if not 2 <= side <= 10:
        raise ValueError(f"invalid side={side}")
    cells: list[tuple[int, int]] = []
    for r in range(-(side - 1), side):
        for q in range(max(-(side - 1), -(r + side - 1)), min(side - 1, (side - 1) - r) + 1):
            cells.append((q, r))
    index = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    # axial cube directions: (dq, dr)
    dirs = ((1, 0), (-1, 0), (1, -1), (0, -1), (0, 1), (-1, 1))
    trans = torch.full((n, 6), -1, dtype=torch.long)
    for i, (q, r) in enumerate(cells):
        for a, (dq, dr) in enumerate(dirs):
            j = index.get((q + dq, r + dr))
            if j is not None:
                trans[i, a] = j
    return RelationalWorld(trans, sensory=sensory, seed=seed)


def batched_relational_walks(
    worlds: list[RelationalWorld],
    steps: int,
    *,
    straight: float = 0.0,
    boundary: float = 0.0,
    shiny: torch.Tensor | None = None,
    shiny_strength: float = 0.0,
) -> BatchedWalk:
    """Generate batched walks from several relational worlds with equal ``n_actions``.

    Each batch row is an independent world; node IDs are only comparable within a
    row. ``shiny`` is a single mask applied to every world, so all worlds must
    share ``n_nodes`` as well as ``n_actions``.
    """
    if not worlds:
        raise ValueError(f"worlds list cannot be empty, got {worlds}")
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    n_actions = worlds[0].n_actions
    n_nodes = worlds[0].n_nodes
    for w in worlds:
        if w.n_actions != n_actions:
            raise ValueError(f"all worlds must share n_actions={n_actions}, got {w.n_actions}")
        if w.n_nodes != n_nodes:
            raise ValueError(f"all worlds must share n_nodes={n_nodes}, got {w.n_nodes}")
    walks = [
        w.random_walk(
            steps,
            straight=straight,
            boundary=boundary,
            shiny=shiny,
            shiny_strength=shiny_strength,
        )
        for w in worlds
    ]
    executed = [w.executed_actions if w.executed_actions is not None else w.actions for w in walks]
    return BatchedWalk(
        nodes=torch.stack([w.nodes for w in walks]),
        observations=torch.stack([w.observations for w in walks]),
        actions=torch.stack([w.actions for w in walks]),
        executed_actions=torch.stack(executed),
        novel_edge_to_seen=torch.stack([w.novel_edge_to_seen for w in walks]),
        fraction_seen=torch.stack([w.fraction_seen for w in walks]),
    )
