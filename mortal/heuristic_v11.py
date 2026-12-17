"""v11: v2 + shape/improvement-aware tie-break.

Only changes discards that have the same (shanten, live ukeire) as the best
candidate.  Among those, prefer the discard whose resulting 13-tile hand has
the better shape potential (ryanmen > kanchan/penchan, pairs/triplets kept,
connected tiles over isolated ones).
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)


def shape_score(c):
    """c: 13-tile counts list. Higher = better shape potential."""
    score = 0.0
    for suit in range(3):
        base = suit * 9
        s = c[base:base + 9]
        for r in range(9):
            n = s[r]
            if n >= 2:
                score += 1.0 if n == 2 else (2.2 if n == 3 else 3.2)
            if r <= 7 and s[r] > 0 and s[r + 1] > 0:
                score += 0.4 if r in (0, 7) else 1.8   # penchan vs ryanmen
            if r <= 6 and s[r] > 0 and s[r + 2] > 0:
                score += 0.8                            # kanchan
    # honors: pairs/triplets still have value
    for t in range(27, 34):
        n = c[t]
        if n >= 2:
            score += 1.0 if n == 2 else (2.2 if n == 3 else 3.2)
    return score


def best_discard_v11(counts, len_div3, legal, seen):
    cands = []
    for t in range(34):
        if not legal[t] or counts[t] == 0:
            continue
        c2 = counts.copy(); c2[t] -= 1
        s = shanten(c2.tolist(), len_div3)
        u = 0
        for x in range(34):
            rem = 4 - int(seen[x])
            if rem <= 0:
                continue
            c3 = c2.copy(); c3[x] += 1
            if shanten(c3.tolist(), len_div3) < s:
                u += rem
        cands.append((s, u, shape_score(c2.tolist()), _keep_score(counts, t), t))
    if not cands:
        return -1
    ms = min(c[0] for c in cands)
    mu = max(c[1] for c in cands if c[0] == ms)
    tied = [c for c in cands if c[0] == ms and c[1] == mu]
    best = max(tied, key=lambda c: (c[2], -c[3], -c[4]))
    return best[4]


class HeuristicV11Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v11', **kwargs):
        super().__init__(name=name, **kwargs)
        self.diffs = 0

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
            tile = best_discard_v11(counts, len_div3, legal, seen)
            if tile >= 0:
                return tile
        if self.use_calls:
            if mask[41] and _should_pon(counts, len_div3, obs, seen, legal):
                return 41
        if mask[45]:
            return 45
        for i in range(46):
            if mask[i]:
                return i
        return 45
