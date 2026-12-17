"""v13: v2 + exact fan-weighted wait selection at tenpai.

Only changes tenpai discards: among discards that keep tenpai, choose the one
maximizing sum_v remaining(v) * fan(hand + v), using the exact local-rules
fan counter (fuuro/ankan decoded from the observation).  Non-tenpai and
call/kan decisions follow v2.
"""

import numpy as np

from libriichi.algo import shanten, fan
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon, best_discard_v2,
)

FU = 383  # fuuro_overview start row (own block is rows 383..402)
ANK = 463


def _own_melds(obs):
    fuuro = []
    for m in range(4):
        base = FU + m * 5
        tiles = []
        for s in range(4):
            row = obs[base + s]
            t = int(np.argmax(row))
            if row[t] > 0.5:
                tiles.append(t)
        if tiles:
            fuuro.append(tiles)
    ankan = [t for t in range(34) if obs[ANK, t] > 0.5]
    return fuuro, ankan


class HeuristicV13Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v13', **kwargs):
        super().__init__(name=name, **kwargs)
        self.fan_diffs = 0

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
            # determine best shanten among legal discards
            best_s = 9
            for t in range(34):
                if legal[t] and counts[t] > 0:
                    c2 = counts.copy(); c2[t] -= 1
                    s = shanten(c2.tolist(), len_div3)
                    if s < best_s:
                        best_s = s
            if best_s == 0:
                fuuro, ankan = _own_melds(obs)
                best = None
                for d in range(34):
                    if not legal[d] or counts[d] == 0:
                        continue
                    c2 = counts.copy(); c2[d] -= 1
                    if shanten(c2.tolist(), len_div3) != 0:
                        continue
                    ev = 0; cnt = 0
                    for v in range(34):
                        rem = 4 - int(seen[v])
                        if rem <= 0:
                            continue
                        c3 = c2.copy(); c3[v] += 1
                        if shanten(c3.tolist(), len_div3) == -1:
                            fv = fan(c3.tolist(), fuuro, ankan)
                            ev += rem * fv; cnt += rem
                    key = (ev, cnt, -_keep_score(counts, d), -d)
                    if best is None or key > best[0]:
                        best = (key, d)
                if best is not None:
                    v2t = best_discard_v2(counts, len_div3, legal, seen)
                    if v2t >= 0 and best[1] != v2t:
                        self.fan_diffs += 1
                    return best[1]
            tile = best_discard_v2(counts, len_div3, legal, seen)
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
