"""Fan-aware heuristic (v4): v2 speed logic + a hand-value potential term.

Discards are still ranked by shanten first, then by

    ukeire + beta * fan_potential

where fan_potential is a crude estimate of how close the hand is to
honitsu/chinitsu/pungs/chiitoi. beta = 0 reproduces heuristic_v2 exactly.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)


def _potential(counts, len_div3):
    total = int(counts.sum())
    if total == 0:
        return 0.0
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
    pot = 0.0
    if honors == 0 and best >= total * 0.9:
        pot += 2.0
    elif best + honors >= total * 0.9:
        pot += 1.0
    triplets = sum(1 for c in counts if c >= 3)
    pairs = sum(1 for c in counts if c >= 2)
    pot += 1.5 * min(4, triplets) / 4
    melds = 4 - int(len_div3)
    if melds == 0 and pairs >= 5:
        pot += 1.0
    return pot


class HeuristicV4Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v4', beta=8.0, **kwargs):
        super().__init__(name=name, **kwargs)
        self.beta = float(beta)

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
            best = None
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
                score = ukeire + self.beta * _potential(c2, len_div3)
                key = (s, -score, _keep_score(counts, t), t)
                if best is None or key < best[0]:
                    best = (key, t)
            if best is not None:
                return best[1]

        if self.use_calls:
            if mask[41] and _should_pon(counts, len_div3, obs, seen, legal):
                return 41

        if mask[45]:
            return 45

        for i in range(46):
            if mask[i]:
                return i
        return 45
