"""v8: v2 + a better tie-break for isolated honors/terminals.

Only changes the order among discards with the same shanten and the same
live-tile ukeire.  Previously the final tie-break used tile id, which could
discard an isolated middle tile before an isolated honor.  v8 prefers:

    isolated honor  >  isolated terminal  >  isolated middle

Connected tiles keep their existing _keep_score bonus.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)


def _keep_score_v8(counts, t):
    c = int(counts[t])
    base = _keep_score(counts, t)
    if c == 1:
        if t >= 27:          # isolated honor: discard first
            base -= 6
        elif t % 9 in (0, 8):  # isolated terminal
            base -= 3
        else:                # isolated middle: keep over honor/terminal
            base += 1
    return base


def best_discard_v8(counts, len_div3, legal, seen):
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
        key = (s, -ukeire, _keep_score_v8(counts, t), t)
        if best is None or key < best[0]:
            best = (key, t)
    return -1 if best is None else best[1]


class HeuristicV8Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v8', **kwargs):
        super().__init__(name=name, **kwargs)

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
            tile = best_discard_v8(counts, len_div3, legal, seen)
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
