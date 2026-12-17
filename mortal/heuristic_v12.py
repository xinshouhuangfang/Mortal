"""v12: v2 + two-step improvement evaluation at 1-shanten.

Discards with the minimum shanten are scored by
  sum_u rem[u] * best_tenpai_wait_count(hand_after_draw_u)
for draws u that reach tenpai, using Rust `libriichi.algo.best_discard_2step`.
All other decisions (pon/kan, non-1-shanten discards) follow v2.
"""

import numpy as np

from libriichi.algo import best_discard_2step
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _should_pon, best_discard_v2,
)


class HeuristicV12Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v12', **kwargs):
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
            tile = best_discard_2step(counts.tolist(), len_div3, legal, seen.tolist())
            if tile < 0:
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
