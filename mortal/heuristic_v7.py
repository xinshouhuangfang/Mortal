"""Kan-aware heuristic v7: v2 speed + kan defense.

- ankan is always taken (safe, +6);
- kakan is avoided late (draws_left <= late_draws) because it can be robbed;
- daiminkan is still taken (cannot be robbed), but discards that could feed an
  opponent's daiminkan (tile has <= 1 visible copy) get a small penalty late.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon,
)

TILES_LEFT_ROW = 354


class HeuristicV7Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v7', late_draws=8, kan_penalty=0.0,
                 avoid_kakan=True, **kwargs):
        super().__init__(name=name, **kwargs)
        self.late_draws = late_draws
        self.kan_penalty = kan_penalty
        self.avoid_kakan = avoid_kakan
        self.kakan_avoided = 0
        self.risk_decisions = 0
        self.risk_chosen = 0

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
        draws_left = int(round(float(obs[TILES_LEFT_ROW, 0]) * 84))
        len_div3 = ND_MAX - max(0, 14 - int(counts.sum())) // 3
        legal = mask[:34].tolist()

        if self.use_calls and self.use_kan and mask[42]:
            if not any(legal):
                self.kan_calls['daiminkan'] += 1
                return 42
            is_ankan = any(int(c) == 4 for c in counts)
            if is_ankan:
                self.kan_calls['ankan'] += 1
                return 42
            # kakan: risky when opponents may be tenpai
            if not (self.avoid_kakan and draws_left <= self.late_draws):
                self.kan_calls['kakan'] += 1
                return 42
            self.kakan_avoided += 1

        if any(legal):
            best = None
            any_risky = False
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
                risky = self.kan_penalty > 0 and draws_left <= self.late_draws \
                    and int(seen[t]) <= 1
                # feeding a daiminkan is possible only if <=1 copy is visible
                if risky:
                    any_risky = True
                    score -= self.kan_penalty
                key = (s, -score, _keep_score(counts, t), t)
                if best is None or key < best[0]:
                    best = (key, t)
            if best is not None:
                if any_risky:
                    self.risk_decisions += 1
                    if int(seen[best[1]]) <= 1:
                        self.risk_chosen += 1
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
