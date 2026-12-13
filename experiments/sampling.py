import numpy as np


def bloom_bits(keys,mask):
    x=np.asarray(keys,dtype=np.uint64)
    one=x*np.uint64(11400714819323198485)
    two=(x^(x>>np.uint64(32)))*np.uint64(14029467366897019727)
    return one&np.uint64(mask),two&np.uint64(mask)


class NoCandidates(ValueError):
    pass


class VectorNegativeSampler:
    """Same validated semantics as Step 5, vectorized for one negative per event."""
    def __init__(self, n_items, pair_keys, pair_first_seen, candidate_order, first_seen_sorted,bloom=None):
        self.ni = int(n_items)
        self.keys = pair_keys
        self.pair_times = pair_first_seen
        self.order = candidate_order
        self.item_times = first_seen_sorted
        self.bloom=bloom

    def _pair_lookup(self, users, items):
        query = np.asarray(users, dtype=np.int64) * self.ni + items
        selected=np.arange(len(query))
        if self.bloom is not None:
            a,b=bloom_bits(query,len(self.bloom)*8-1)
            maybe=((self.bloom[(a>>np.uint64(3)).astype(np.int64)] & (np.uint8(1)<<(a&np.uint64(7)).astype(np.uint8)))!=0)
            maybe&=((self.bloom[(b>>np.uint64(3)).astype(np.int64)] & (np.uint8(1)<<(b&np.uint64(7)).astype(np.uint8)))!=0)
            selected=np.flatnonzero(maybe)
        position = np.searchsorted(self.keys, query[selected])
        safe = np.minimum(position, len(self.keys)-1)
        found=np.zeros(len(query),dtype=bool);first=np.zeros(len(query),dtype=np.int64)
        found[selected] = (position < len(self.keys)) & (self.keys[safe] == query[selected])
        first[selected]=self.pair_times[safe]
        return found,first

    def static(self, users, rng):
        users = np.asarray(users, dtype=np.int64)
        result = rng.integers(0, self.ni, size=len(users), dtype=np.int64)
        for _ in range(100):
            bad, _ = self._pair_lookup(users, result)
            if not bad.any():
                return result
            result[bad] = rng.integers(0, self.ni, size=int(bad.sum()))
        raise NoCandidates("Static rejection sampler exhausted")

    def temporal(self, users, positives, timestamp, rng):
        users = np.asarray(users, dtype=np.int64)
        positives = np.asarray(positives, dtype=np.int64)
        count = int(np.searchsorted(self.item_times, timestamp, side="left"))
        if count == 0:
            return np.zeros(len(users), dtype=np.int64), np.zeros(len(users), dtype=bool)
        result = np.asarray(self.order[rng.integers(0, count, size=len(users))], dtype=np.int64).copy()
        unresolved = np.ones(len(users), dtype=bool)
        valid = np.ones(len(users), dtype=bool)
        for _ in range(32):
            found, first = self._pair_lookup(users, result)
            bad = (result == positives) | (found & (first < timestamp))
            unresolved = bad
            if not bad.any():
                return result, valid
            result[bad] = self.order[rng.integers(0, count, size=int(bad.sum()))]
        # Rare dense prefixes: enumerate the exact allowed set, never draw future items.
        for row in np.flatnonzero(unresolved):
            candidates = np.asarray(self.order[:count], dtype=np.int64)
            found, first = self._pair_lookup(np.full(count, users[row]), candidates)
            allowed = candidates[(candidates != positives[row]) & ~(found & (first < timestamp))]
            if not len(allowed):
                valid[row] = False
            else:
                result[row] = allowed[rng.integers(0, len(allowed))]
        return result, valid
