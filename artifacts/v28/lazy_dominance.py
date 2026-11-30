"""No-op-aware residual normalization for a matched implementation check."""

from dominance import Dominance


class LazyDominance(Dominance):
    def normalize(self, state):
        ns, z, radius = state
        if radius > 0 and radius <= sum(ns) and all(value >= 0 for value in z):
            if all(low < threshold <= high
                   for (low, high), threshold in zip(self.bounds(state), self.k)):
                return state
        self.normalizations += 1
        ns, z = list(ns), list(z)
        while True:
            before = (tuple(ns), tuple(z), radius)
            radius = min(radius, sum(ns))
            for j, (low, high) in enumerate(self.bounds((tuple(ns), tuple(z), radius))):
                if z[j] >= 0 and (low >= self.k[j] or high < self.k[j]):
                    z[j] = -1
            active = tuple(j for j, value in enumerate(z) if value >= 0)
            if not active:
                return ((0,) * len(ns), (-1,) * self.J, 0)
            representatives = self.representatives(active, radius > 0)
            if any(count and representatives[t] != t for t, count in enumerate(ns)):
                merged = [0] * len(ns)
                for t, count in enumerate(ns):
                    merged[representatives[t]] += count
                ns = merged
            if radius == 0:
                for t, count in enumerate(ns):
                    if not count:
                        continue
                    pairs = self.signature(t, active, False)[1]
                    if len(pairs) == 1:
                        for j, value in zip(active, pairs[0][0]):
                            z[j] = min(self.k[j], z[j] + count * value)
                        ns[t] = 0
            result = (tuple(ns), tuple(z), radius)
            if result == before:
                return result
