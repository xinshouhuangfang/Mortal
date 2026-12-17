"""v9: v2, but do not break a tenpai with a daiminkan.

v2 takes every daiminkan.  Sometimes the three concealed copies are part of a
pair+singleton decomposition rather than a completed triplet; turning them
into a kan then drops the hand from tenpai to 1-shanten.  v9 passes on those
daiminkan opportunities and keeps the wait.

Only daiminkan is affected; ankan/kakan keep v2's behaviour.
"""

import numpy as np

from libriichi.algo import shanten
from heuristic_v2 import (
    HeuristicV2Engine, ND_MAX, _hand_counts, _seen_counts,
    _keep_score, _should_pon, best_discard_v2, PASS_TILE_ROW,
)


class HeuristicV9Engine(HeuristicV2Engine):
    def __init__(self, name='heuristic_v9', **kwargs):
        super().__init__(name=name, **kwargs)
        self.kan_breaks_passed = 0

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
                # daiminkan: the kan tile is the last kawa tile
                x = int(np.argmax(obs[PASS_TILE_ROW]))
                if 0 <= x < 34 and counts[x] >= 3:
                    s0 = shanten(counts.tolist(), len_div3)
                    c2 = counts.copy(); c2[x] -= 3
                    if s0 == 0 and shanten(c2.tolist(), len_div3 - 1) > 0:
                        self.kan_breaks_passed += 1
                        if mask[45]:
                            return 45
                self.kan_calls['daiminkan'] += 1
            elif any(int(c) == 4 for c in counts):
                self.kan_calls['ankan'] += 1
            else:
                self.kan_calls['kakan'] += 1
            return 42

        if any(legal):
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
