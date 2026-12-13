"""EV-aware heuristic v6.

Among discards with the same shanten, if the best ukeire is within `margin`
of the maximum, choose by `fan_potential * ukeire` instead of pure ukeire.
This implements the "high fan with only slightly fewer tiles" rule.

Fan potential is estimated from the hand right after the discard:
  - chiitoi (closed, >=6 pairs): 3, or 4 with a quad
  - chinitsu (one suit, no honors, >=11/13 tiles): 3, +1 with >=3 pungs
  - honitsu (one suit + honors, >=11/13): 2, +1 with >=3 pungs
  - pungs (>=3 triplets/open melds, mixed suits): 2
Only used when it does not lose shanten and the ukeire gap is <= margin.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)


class HeuristicV6Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v6', margin=2, min_pot=2,
                 allow_slow=False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.margin = margin
        self.min_pot = min_pot
        self.allow_slow = allow_slow

    def _fan_potential(self, counts, len_div3):
        melds = ND_MAX - int(len_div3)
        suits = [0, 0, 0]
        honors = 0
        for t, c in enumerate(counts):
            if c <= 0:
                continue
            if t < 27:
                suits[t // 9] += int(c)
            else:
                honors += int(c)
        best = max(suits)
        triplets = sum(1 for c in counts if c >= 3)
        pairs = sum(1 for c in counts if c >= 2)
        quad = any(c >= 4 for c in counts)
        pungs = triplets + melds
        total = 13

        pot = 1
        if melds == 0 and pairs >= 6:
            pot = max(pot, 4 if quad else 3)
        if honors == 0 and best >= total - 2:
            pot = max(pot, 4 if pungs >= 3 else 3)
        elif best + honors >= total - 2:
            pot = max(pot, 3 if pungs >= 3 else 2)
        elif pungs >= 3:
            pot = max(pot, 2)
        return pot

    def _choose(self, obs, mask):
        obs = np.asarray(obs)
        mask = np.asarray(mask).astype(bool)
        if mask[43]:
            return 43

        if obs[494, 0] > 0.5:
            for i in range(34):
                if mask[i]:
                    return i
            return 45

        counts = _hand_counts(obs)
        seen = _seen_counts(obs)
        len_div3 = ND_MAX - max(0, 14 - int(counts.sum())) // 3
        legal = mask[:34].tolist()

        if self.use_calls and self.use_kan and mask[42]:
            if not any(legal):
                self.kan_calls['daiminkan'] += 1
            elif any(int(c) == 4 for c in counts):
                self.kan_calls['ankan'] += 1
            else:
                self.kan_calls['kakan'] += 1
            return 42

        if any(legal):
            cands = []
            for t in range(34):
                if not legal[t] or counts[t] == 0:
                    continue
                c2 = counts.copy()
                c2[t] -= 1
                s = shanten(c2.tolist(), len_div3)
                ukeire = 0
                for u in range(34):
                    rem = 4 - int(seen[u])
                    if rem <= 0:
                        continue
                    c3 = c2.copy()
                    c3[u] += 1
                    if shanten(c3.tolist(), len_div3) < s:
                        ukeire += rem
                pot = self._fan_potential(c2, len_div3)
                cands.append((s, ukeire, pot, _keep_score(counts, t), t))
            if cands:
                min_s = min(c[0] for c in cands)
                pool = [c for c in cands if c[0] == min_s]
                max_uk = max(c[1] for c in pool)
                near = [c for c in pool if c[1] >= max_uk - self.margin]
                fan_cands = [c for c in near if c[2] >= self.min_pot]
                if fan_cands:
                    # fan * ukeire, tie-break by higher fan then ukeire
                    best = max(fan_cands, key=lambda c: (c[2] * c[1], c[2], c[1], -c[3]))
                    return best[4]
                best = max(pool, key=lambda c: (c[1], c[2], -c[3]))
                return best[4]

        if self.use_calls:
            if mask[41] and _should_pon(counts, len_div3, obs, seen, legal):
                return 41

        if mask[45]:
            return 45

        for i in range(46):
            if mask[i]:
                return i
        return 45
