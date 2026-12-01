"""RBG with per-decision caches and shared aggregate counts for full Stock."""

from stock_common import inputs
from residual_bound_greedy import ResidualBoundGreedy


class StockRBG(ResidualBoundGreedy):
    """Use the same transitions, normalization, scores and action tie rules."""

    def __init__(self, domains, costs, omega, thresholds, radius):
        self.aggregate = {}
        super().__init__(domains, costs, omega, thresholds, radius)

    def totals(self, counts):
        cached = self.aggregate.get(counts)
        if cached is None:
            rows = [[0, 0, 0, 0] for _ in range(self.J)]
            for typ, n in enumerate(counts):
                if n:
                    for j, (lo, hi, down, up) in enumerate(self.ext[typ]):
                        row = rows[j]
                        row[0] += n * lo
                        row[1] += n * hi
                        row[2] += n * down
                        row[3] += n * up
            cached = tuple(tuple(row) for row in rows)
            self.aggregate[counts] = cached
        return cached

    def bounds(self, state):
        counts, known, radius = state
        return tuple(
            (z + lo - min(radius, down), z + hi + min(radius, up)) if z >= 0 else (0, 0)
            for z, (lo, hi, down, up) in zip(known, self.totals(counts))
        )

    def children(self, state, typ):
        counts = state[0]
        child_counts = counts[:typ] + (counts[typ] - 1,) + counts[typ + 1:]
        if child_counts not in self.aggregate:
            self.aggregate[child_counts] = tuple(
                tuple(a - b for a, b in zip(aggregate, delta))
                for aggregate, delta in zip(self.totals(counts), self.ext[typ])
            )
        return super().children(state, typ)

    def _unchanged_query_scores(self, canonical, typ, active):
        counts, known, radius = canonical
        outcomes = self.signature(typ, active, radius > 0)[1]
        remaining = sum(counts) - 1
        totals = self.totals(counts)
        offset = self.ext[typ]
        aggregate = [
            (j, known[j] + totals[j][0] - offset[j][0],
             known[j] + totals[j][1] - offset[j][1],
             totals[j][2] - offset[j][2], totals[j][3] - offset[j][3], self.k[j])
            for j in active
        ]
        values = []
        for projection, delta in outcomes:
            child_radius = radius - delta
            # If no query is retired, normalization preserves the count bounds.
            # In a given radius regime it adds the same deterministic totals
            # to every projected outcome. Distinct radii stay distinct unless
            # clipped, so distinct feedbacks cannot collapse here.
            if child_radius > remaining:
                return None
            potential = 0
            for bit, (_, lo, hi, down, up, threshold) in zip(projection, aggregate):
                lower = lo + bit - min(child_radius, down)
                upper = hi + bit + min(child_radius, up)
                if not lower < threshold <= upper:
                    return None
                potential += (threshold - lower) * (upper - threshold + 1)
            values.append(potential)
        return values

    def _choose(self, state):
        try:
            canonical = self.normalize(state)
            if self.certain(canonical):
                return -1
            self.choices += 1
            active = tuple(j for j, z in enumerate(canonical[1]) if z >= 0)
            before = self.potential(canonical)
            best = None
            selected = None
            for typ, count in enumerate(canonical[0]):
                if not count:
                    continue
                self.score_calls += 1
                residual = self._unchanged_query_scores(canonical, typ, active)
                if residual is None:
                    residual = [self.potential(child) for child in self.children(canonical, typ)]
                cost = self.types[typ][1]
                rank = (round((before - max(residual)) / cost, 12),
                        round((before - sum(residual) / len(residual)) / cost, 12),
                        -cost, -typ)
                if best is None or rank > best:
                    best, selected = rank, typ
            return selected
        finally:
            self.bounds.cache_clear()
            self.normalize.cache_clear()
            self.potential.cache_clear()
            self.aggregate.clear()


def verify_equivalence():
    from stock_common import PILOT_INDICES, batches

    checks = shortcuts = 0
    for index, omega, records in batches(8):
        if index not in PILOT_INDICES:
            continue
        for radius in (0, 1, 2):
            for cost in ("unit", "cost_h"):
                for mode in ("half", "biased"):
                    domains, costs, truth, thresholds = inputs(omega, records, cost, mode)
                    ref = ResidualBoundGreedy(domains, costs, omega, thresholds, radius)
                    fast = StockRBG(domains, costs, omega, thresholds, radius)
                    records_left = set(range(len(truth)))
                    state = ref.start
                    while True:
                        assert ref.bounds(state) == fast.bounds(state)
                        canonical = ref.normalize(state)
                        assert canonical == fast.normalize(state)
                        active = tuple(j for j, z in enumerate(canonical[1]) if z >= 0)
                        for t, n in enumerate(canonical[0]):
                            if n:
                                scores = fast._unchanged_query_scores(canonical, t, active)
                                if scores is not None:
                                    assert sorted(scores) == sorted(ref.potential(c) for c in ref.children(canonical, t))
                                    shortcuts += 1
                        a = ref.choose(state)
                        assert a == fast.choose(state)
                        checks += 1
                        if a == -1:
                            break
                        signature = ref.signature(a, active, canonical[2] > 0)
                        i = min(i for i in records_left if
                                ref.signature(ref.record_types[i], active, canonical[2] > 0) == signature)
                        counts, known, budget = state
                        t = ref.record_types[i]
                        counts = counts[:t] + (counts[t] - 1,) + counts[t + 1:]
                        value = truth[i]
                        known = tuple(min(k, z + v) for k, z, v in zip(ref.k, known, omega[value]))
                        state = (counts, known, budget - int(value not in domains[i]))
                        records_left.remove(i)
    return {"batches": len(PILOT_INDICES), "reference_paths": 60, "matched_states": checks,
            "candidate_shortcuts_checked": shortcuts}


if __name__ == "__main__":
    import json
    print(json.dumps(verify_equivalence(), indent=2))
