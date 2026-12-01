"""Four same-model selection-rule adaptations for the recent-baseline study.

These are not reproductions of the cited authors' complete systems or their
approximation guarantees. All policies use the repository's deterministic
candidate-omission model and exact answer-certification condition.
"""

from __future__ import annotations

from functools import lru_cache
import math


def _binary_entropy(positive: int, total: int) -> float:
    if not 0 < positive < total:
        return 0.0
    p = positive / total
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


class FiniteSelection:
    """Finite-world query-label rules with common full-feedback partitions."""

    def __init__(self, worlds, labels, costs, rule):
        from solver import Solver

        if rule not in ("qgr_greedy", "asrn_greedy"):
            raise ValueError(rule)
        self.engine = Solver(worlds, labels, costs)
        self.rule = rule
        self.query_masks = []
        for query in range(len(labels[0])):
            mask = 0
            for index, answer in enumerate(labels):
                if answer[query]:
                    mask |= 1 << index
            self.query_masks.append(mask)
        self.select = lru_cache(None)(self._select)
        self.worst = lru_cache(None)(self._worst)

    def _score(self, state, action, children):
        n = state.bit_count()
        if self.rule == "qgr_greedy":
            gain = 0.0
            for mask in self.query_masks:
                positive = (state & mask).bit_count()
                if not 0 < positive < n:
                    continue
                before = _binary_entropy(positive, n)
                after = sum(
                    child.bit_count() / n
                    * _binary_entropy((child & mask).bit_count(), child.bit_count())
                    for child in children
                )
                gain += before - after
        else:
            # For each binary query, opposite-label pairs are unresolved.
            # Score the worst feedback's normalized decrease in those pairs.
            per_feedback = []
            for child in children:
                reduction = 0.0
                for mask in self.query_masks:
                    before_pos = (state & mask).bit_count()
                    before_pairs = before_pos * (n - before_pos)
                    if before_pairs == 0:
                        continue
                    child_pos = (child & mask).bit_count()
                    child_pairs = child_pos * (child.bit_count() - child_pos)
                    reduction += 1 - child_pairs / before_pairs
                per_feedback.append(reduction)
            gain = min(per_feedback)
        return gain / self.engine.costs[action]

    def _select(self, state):
        if self.engine.pure(state):
            return -1
        choices = self.engine.actions(state)
        return max(choices, key=lambda ac: (
            round(self._score(state, ac[0], ac[1]), 12),
            -self.engine.costs[ac[0]], -ac[0]))[0]

    def _worst(self, state):
        if self.engine.pure(state):
            return 0
        action = self.select(state)
        return self.engine.costs[action] + max(
            self.worst(child) for child in self.engine.parts(state, action))

    def first_action(self):
        return self.select(self.engine.full)

    def worst_cost(self):
        return self.worst(self.engine.full)

    def reference_path(self, truth):
        state = self.engine.full
        paid = inspected = 0
        while not self.engine.pure(state):
            action = self.select(state)
            feedback = truth[action]
            next_state = None
            for child in self.engine.parts(state, action):
                representative = next(self.engine.indices(child))
                if self.engine.worlds[representative][action] == feedback:
                    next_state = child
                    break
            if next_state is None:
                return {"status": "model_violation", "ref_cost": paid,
                        "inspections": inspected, "answer": None}
            paid += self.engine.costs[action]
            inspected += 1
            state = next_state
        representative = next(self.engine.indices(state))
        return {"status": "completed", "ref_cost": paid,
                "inspections": inspected,
                "answer": self.engine.labels[representative]}


class BoundSelection:
    """Record-wise exact count bounds with non-enumerating action rules."""

    def __init__(self, domains, costs, omega, thresholds, radius, rule):
        if rule not in ("three_r", "mes_risk"):
            raise ValueError(rule)
        self.domains = tuple(tuple(sorted(d)) for d in domains)
        self.costs = tuple(costs)
        self.omega = tuple(tuple(v) for v in omega)
        self.thresholds = tuple(thresholds)
        self.radius = radius
        self.rule = rule
        self.n = len(domains)
        self.j = len(thresholds)
        assert self.n and len(self.costs) == self.n and all(c > 0 for c in costs)
        self.global_min = tuple(min(v[j] for v in self.omega) for j in range(self.j))
        self.global_max = tuple(max(v[j] for v in self.omega) for j in range(self.j))
        self.ext = []
        for domain in self.domains:
            assert domain and all(0 <= o < len(self.omega) for o in domain)
            self.ext.append(tuple(
                (min(self.omega[o][j] for o in domain),
                 max(self.omega[o][j] for o in domain),
                 int(min(self.omega[o][j] for o in domain) > self.global_min[j]),
                 int(max(self.omega[o][j] for o in domain) < self.global_max[j]))
                for j in range(self.j)))
        self.start = ((1 << self.n) - 1, (0,) * self.j, radius, (0, 0, 0))
        self._aggregate = lru_cache(maxsize=None)(self._aggregate)
        self.worst = lru_cache(maxsize=None)(self._worst)

    @staticmethod
    def _indices(mask):
        while mask:
            low = mask & -mask
            yield low.bit_length() - 1
            mask ^= low

    def _aggregate(self, mask):
        totals = [[0, 0, 0, 0] for _ in range(self.j)]
        for i in self._indices(mask):
            for j in range(self.j):
                for q in range(4):
                    totals[j][q] += self.ext[i][j][q]
        return tuple(tuple(row) for row in totals)

    def bounds(self, state):
        mask, known, radius, _ = state
        result = []
        for j, (lo, hi, down, up) in enumerate(self._aggregate(mask)):
            result.append((known[j] + lo - min(radius, down),
                           known[j] + hi + min(radius, up)))
        return tuple(result)

    def answers(self, state):
        return tuple(1 if lo >= threshold else 0 if hi < threshold else None
                     for (lo, hi), threshold in zip(self.bounds(state), self.thresholds))

    def _three_r_action(self, state, answers):
        mask, _, _, spent = state
        active = tuple(j for j, answer in enumerate(answers) if answer is None)
        probabilities = {}
        for i in self._indices(mask):
            p = sum(self.omega[o][j] for o in self.domains[i] for j in active)
            p /= len(self.domains[i]) * len(active)
            probabilities[i] = min(.95, max(.05, p))
        queues = (
            min(probabilities, key=lambda i: (self.costs[i] / probabilities[i], i)),
            min(probabilities, key=lambda i: (self.costs[i] / (1 - probabilities[i]), i)),
            min(probabilities, key=lambda i: (self.costs[i], i)),
        )
        queue_index = min(range(3), key=lambda q: (spent[q], q))
        return queues[queue_index], queue_index

    def _mes_action(self, state, answers):
        mask, known, radius, _ = state
        active = tuple(j for j, answer in enumerate(answers) if answer is None)
        before = self.bounds(state)
        totals = self._aggregate(mask)
        best = None
        selected = None
        for i in self._indices(mask):
            outcomes = range(len(self.omega)) if radius else self.domains[i]
            impact = 0.0
            for o in outcomes:
                extra = int(o not in self.domains[i])
                next_radius = radius - extra
                if next_radius < 0:
                    continue
                score = 0.0
                for j in active:
                    lo, hi, down, up = totals[j]
                    a, b, d, u = self.ext[i][j]
                    next_lo = known[j] + self.omega[o][j] + lo - a - min(next_radius, down - d)
                    next_hi = known[j] + self.omega[o][j] + hi - b + min(next_radius, up - u)
                    old_lo, old_hi = before[j]
                    closed = int(next_lo >= self.thresholds[j] or next_hi < self.thresholds[j])
                    score += closed + (old_hi - old_lo - (next_hi - next_lo)) / max(1, old_hi - old_lo)
                impact = max(impact, score)
            rank = (round(impact / self.costs[i], 12), -self.costs[i], -i)
            if best is None or rank > best:
                best, selected = rank, i
        return selected, None

    def choose(self, state):
        answers = self.answers(state)
        if all(answer is not None for answer in answers):
            return -1, None
        if self.rule == "three_r":
            return self._three_r_action(state, answers)
        return self._mes_action(state, answers)

    def transition(self, state, index, outcome, queue_index):
        mask, known, radius, spent = state
        extra = int(outcome not in self.domains[index])
        if extra > radius:
            return None
        next_spent = list(spent)
        if queue_index is not None:
            next_spent[queue_index] += self.costs[index]
        return (mask & ~(1 << index),
                tuple(min(k, known[j] + self.omega[outcome][j])
                      for j, k in enumerate(self.thresholds)),
                radius - extra, tuple(next_spent))

    def first_action(self):
        return self.choose(self.start)[0]

    def _worst(self, state):
        index, queue_index = self.choose(state)
        if index < 0:
            return 0
        outcomes = range(len(self.omega)) if state[2] else self.domains[index]
        return self.costs[index] + max(
            self.worst(self.transition(state, index, o, queue_index))
            for o in outcomes)

    def worst_cost(self):
        return self.worst(self.start)

    def reference_path(self, truth):
        state = self.start
        paid = inspected = 0
        while True:
            answers = self.answers(state)
            if all(answer is not None for answer in answers):
                return {"status": "completed", "ref_cost": paid,
                        "inspections": inspected, "answer": answers}
            index, queue_index = self.choose(state)
            next_state = self.transition(state, index, truth[index], queue_index)
            if next_state is None:
                return {"status": "model_violation", "ref_cost": paid,
                        "inspections": inspected, "answer": answers}
            paid += self.costs[index]
            inspected += 1
            state = next_state
