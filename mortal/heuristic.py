"""Simple rule-based engine for the local ruleset.

The local rules are: single kyoku, tsumo only, fixed +6000/-2000 scoring,
no dora/riichi/chi, and any completed hand is valid. Defense is therefore
pointless, and the only objective is to complete a hand as fast as possible.

This engine picks the discard that minimizes shanten, breaking ties by the
largest ukeire, and takes pon / daiminkan whenever available. It is meant as a
fast, deterministic reference opponent for evaluation and for generating
training data. Actions follow the same 46-slot action space as MortalEngine.
"""

import numpy as np

from libriichi.algo import best_discard
from libriichi.consts import ACTION_SPACE
from obs_layout import OBS_VERSION


class HeuristicEngine:
    engine_type = 'mortal'
    is_oracle = False
    version = OBS_VERSION
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, name='heuristic', use_calls=True, use_kan=True):
        self.name = name
        self.use_calls = use_calls
        self.use_kan = use_kan

    def _choose(self, obs, mask):
        mask = np.asarray(mask).astype(bool)
        if mask[43]:
            return 43

        counts = np.rint(np.asarray(obs)[:4].sum(axis=0)).astype(int).tolist()
        legal = mask[:34].tolist()
        if any(legal):
            len_div3 = 4 - max(0, 14 - sum(counts)) // 3
            tile = best_discard(counts, len_div3, legal)
            if tile >= 0:
                return tile

        if self.use_calls:
            if self.use_kan and mask[42]:
                return 42  # daiminkan
            if mask[41]:
                return 41  # pon

        if mask[45]:
            return 45  # pass

        for i in range(ACTION_SPACE):
            if mask[i]:
                return i
        return ACTION_SPACE - 1

    def react_batch(self, obs, masks, invisible_obs=None):
        actions = []
        q_values = []
        is_greedy = []
        for o, m in zip(obs, masks):
            a = self._choose(o, m)
            q = [0.0] * len(m)
            q[a] = 1.0
            actions.append(a)
            q_values.append(q)
            is_greedy.append(False)
        return actions, q_values, [list(m) for m in masks], is_greedy


def build_engine(name='heuristic', use_calls=True):
    return HeuristicEngine(name=name, use_calls=use_calls)
