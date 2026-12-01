"""Incremental count bounds and exact candidate type deduplication."""

from collections import defaultdict

from recent_policies import BoundSelection


class IncrementalBoundSelection(BoundSelection):
    def __init__(self, domains, costs, omega, thresholds, radius, rule):
        super().__init__(domains, costs, omega, thresholds, radius, rule)
        type_masks = defaultdict(int)
        for i, kind in enumerate(zip(self.domains, self.costs)):
            type_masks[kind] |= 1 << i
        self.type_masks = tuple(type_masks.values())
        self.totals = {}

    def _indices(self, mask):
        # Candidates in a type have identical scores. The original tie rule
        # selects the lowest remaining record index within that type.
        for type_mask in self.type_masks:
            live = mask & type_mask
            if live:
                yield (live & -live).bit_length() - 1

    def _aggregate(self, mask):
        if mask not in self.totals:
            actual = tuple(BoundSelection._indices(mask))
            self.totals[mask] = tuple(
                tuple(sum(self.ext[i][j][q] for i in actual) for q in range(4))
                for j in range(self.j))
        return self.totals[mask]

    def transition(self, state, index, outcome, queue_index):
        next_state = super().transition(state, index, outcome, queue_index)
        if next_state is not None and next_state[0] not in self.totals:
            parent = self._aggregate(state[0])
            self.totals[next_state[0]] = tuple(
                tuple(a - b for a, b in zip(total, delta))
                for total, delta in zip(parent, self.ext[index]))
        return next_state


def verify_equivalence():
    """Compare each reachable decision in both policies on five fixed batches."""
    from expN1_nonuniform_worst import fixed_batches, thresholds_for

    batches = fixed_batches()
    pilot = batches[:2] + [next(batch for batch in batches if batch[0]["dataset"] == name)
                          for name in ("assets", "hospital", "beers")]
    cases = comparisons = 0
    for _, omega, records in pilot:
        for mode in ("half", "biased"):
            thresholds = thresholds_for(omega, mode)
            domains = [r["domain"] for r in records]
            for costs, radius in (([r["cost_h"] for r in records], 1), ([1] * 8, 2)):
                for rule in ("three_r", "mes_risk"):
                    base = BoundSelection(domains, costs, omega, thresholds, radius, rule)
                    fast = IncrementalBoundSelection(domains, costs, omega, thresholds, radius, rule)
                    seen = set()
                    pending = [base.start]
                    while pending:
                        state = pending.pop()
                        if state in seen:
                            continue
                        seen.add(state)
                        assert base.bounds(state) == fast.bounds(state)
                        action = base.choose(state)
                        assert action == fast.choose(state)
                        i, q = action
                        comparisons += 1
                        if i < 0:
                            continue
                        outcomes = range(len(omega)) if state[2] else domains[i]
                        for outcome in outcomes:
                            child = base.transition(state, i, outcome, q)
                            assert child == fast.transition(state, i, outcome, q)
                            pending.append(child)
                    cases += 1
    return {"batches": len(pilot), "policy_conditions": cases,
            "states_checked": comparisons, "matched": comparisons}


if __name__ == "__main__":
    import json
    print(json.dumps(verify_equivalence(), indent=2))
