"""Fan-seeking heuristic v5: v2 speed logic + a honitsu/chinitsu plan.

When the hand is close to one suit (+ honors), discards of off-suit tiles are
penalized among equal-shanten candidates. This is a conservative way to raise
2-fan (honitsu) / 3-fan (chinitsu) without sacrificing shanten.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)


class HeuristicV5Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v5', honitsu_min=9, penalty=100.0,
                 chinitsu_min=11, allow_slow=False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.honitsu_min = honitsu_min
        self.penalty = penalty
        self.chinitsu_min = chinitsu_min
        self.allow_slow = allow_slow

    def _plan(self, counts):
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
        if best == 0:
            return None
        suit = suits.index(best)
        if honors == 0 and best >= self.chinitsu_min:
            return suit
        if best >= 7 and best + honors >= self.honitsu_min:
            # 混一色潜力：目标花色 + 字牌
            return suit
        return None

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
        plan = self._plan(counts)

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
                score = float(ukeire)
                if plan is not None and t < 27 and t // 9 != plan:
                    score -= self.penalty
                cands.append((s, -score, _keep_score(counts, t), t))
            if cands:
                if self.allow_slow and plan is not None:
                    in_plan = [c for c in cands if not (c[3] < 27 and c[3] // 9 != plan)]
                    if in_plan:
                        return min(in_plan, key=lambda x: (x[0], x[1], x[2], x[3]))[3]
                return min(cands)[3]

        if self.use_calls:
            if mask[41]:
                p = int(np.argmax(obs[495]))
                off_plan = plan is not None and p < 27 and p // 9 != plan
                if not off_plan and _should_pon(counts, len_div3, obs, seen, legal):
                    return 41

        if mask[45]:
            return 45

        for i in range(46):
            if mask[i]:
                return i
        return 45
