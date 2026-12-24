"""ukeire v3: win-probability proxy instead of greedy (shanten, ukeire).

For each candidate discard it estimates

    p ~= 1 - (1 - ukeire / unseen) ** (draws_left / (shanten + 1))

where ukeire is weighted by live tiles (`4 - tiles_seen`). This lets a
1-shanten hand with a wide shape compete with a low-ukeire tenpai, and gives
dead waits (ukeire == 0) a probability of zero. Pon is accepted only if the
simulated post-pon win probability exceeds the current one.

Assumptions unchanged from v2: no riichi/chi, daiminkan is always taken
(optional), ankan/kakan handled through the extra kan-select row.
"""

import numpy as np

from libriichi.algo import shanten
from libriichi.consts import ACTION_SPACE
from obs_layout import (
    KAN_SELECT_ROW, OBS_VERSION, PASS_TILE_ROW, TILES_LEFT_ROW, TILES_SEEN_ROW,
)

ND_MAX = 4
TOTAL_TILES = 136


def _keep_score(counts, t):
    c = int(counts[t])
    if t >= 27:
        return c * 4
    suit = t // 9
    nb = 0
    for d in (-2, -1, 1, 2):
        u = t + d
        if 0 <= u < 27 and u // 9 == suit:
            nb += int(counts[u])
    return c * 4 + nb


def _hand_counts(obs):
    return np.rint(np.asarray(obs)[:4].sum(axis=0)).astype(int)


def _seen_counts(obs):
    return np.rint(np.asarray(obs)[TILES_SEEN_ROW] * 4).astype(int)


def _draws_left(obs):
    return int(round(float(np.asarray(obs)[TILES_LEFT_ROW, 0]) * 84))


def _p_win(s, ukeire, draws_left, unseen):
    """Approximate win probability within `draws_left` draws.

    P_0(r) = 1 - (1-q)^r, P_s(r) = 1 - (1-q*P_{s-1}(r-1))^r, q = ukeire/unseen.
    The same ukeire is assumed at every shanten layer.
    """
    if draws_left <= 0 or unseen <= 0 or ukeire <= 0:
        return 0.0
    q = min(1.0, ukeire / unseen)
    prev = [1.0 - (1.0 - q) ** t for t in range(draws_left + 1)]
    for _ in range(s):
        cur = [0.0] * (draws_left + 1)
        for t in range(1, draws_left + 1):
            cur[t] = 1.0 - (1.0 - q * prev[t - 1]) ** t
        prev = cur
    return prev[draws_left]


def _ukeire_of(counts, len_div3, seen):
    """Ukeire of a hand that is about to draw (3n+1 tiles)."""
    s = shanten(counts.tolist(), len_div3)
    total = 0
    for u in range(34):
        left = 4 - int(seen[u])
        if left <= 0:
            continue
        c = counts.copy()
        c[u] += 1
        if shanten(c.tolist(), len_div3) < s:
            total += left
    return s, total


def _p_hand(counts, len_div3, seen, draws_left, unseen):
    s, uk = _ukeire_of(counts, len_div3, seen)
    return _p_win(s, uk, draws_left, unseen)


def best_discard_v3(counts, len_div3, legal, seen, draws_left, unseen, mode='safe'):
    cands = []
    for t in range(34):
        if not legal[t] or counts[t] == 0:
            continue
        c2 = counts.copy()
        c2[t] -= 1
        s = shanten(c2.tolist(), len_div3)
        ukeire = 0
        for u in range(34):
            left = 4 - int(seen[u])
            if left <= 0:
                continue
            c3 = c2.copy()
            c3[u] += 1
            if shanten(c3.tolist(), len_div3) < s:
                ukeire += left
        p = _p_win(s, ukeire, draws_left, unseen)
        cands.append((s, ukeire, p, t))
    if not cands:
        return -1
    if mode == 'prob':
        key = lambda c: (-c[2], c[0], -c[1], _keep_score(counts, c[3]), c[3])
        return min(cands, key=key)[3]

    min_s = min(c[0] for c in cands)
    pool = [c for c in cands if c[0] == min_s]
    # Dead wait: a tenpai with no live winning tile is worth less than a live
    # 1-shanten when there are still draws left.
    if min_s == 0 and max(c[1] for c in pool) == 0 and draws_left > 3:
        higher = [c for c in cands if c[0] == min_s + 1]
        if higher:
            pool = higher
    return min(pool, key=lambda c: (c[0], -c[1], _keep_score(counts, c[3]), c[3]))[3]


def _should_pon(counts, len_div3, obs, seen, legal, draws_left, unseen):
    p = int(np.argmax(np.asarray(obs)[PASS_TILE_ROW]))
    if counts[p] < 2:
        return False
    p_now = _p_hand(counts, len_div3, seen, draws_left, unseen)
    h = counts.copy()
    h[p] -= 2
    legal2 = [1 if h[t] > 0 else 0 for t in range(34)]
    t = best_discard_v3(h, len_div3 - 1, legal2, seen, draws_left, unseen)
    if t < 0:
        return False
    c = h.copy()
    c[t] -= 1
    p_pon = _p_hand(c, len_div3 - 1, seen, draws_left, unseen)
    return p_pon > p_now


class HeuristicV3Engine:
    engine_type = 'mortal'
    is_oracle = False
    version = OBS_VERSION
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, name='heuristic_v3', use_calls=True, use_kan=True):
        self.name = name
        self.use_calls = use_calls
        self.use_kan = use_kan
        self.kan_calls = {'daiminkan': 0, 'ankan': 0, 'kakan': 0}

    def _choose(self, obs, mask):
        obs = np.asarray(obs)
        mask = np.asarray(mask).astype(bool)
        if mask[43]:
            return 43

        # Engine-asked row for choosing which tile to kan.
        if obs[KAN_SELECT_ROW, 0] > 0.5:
            for i in range(34):
                if mask[i]:
                    return i
            return 45

        counts = _hand_counts(obs)
        seen = _seen_counts(obs)
        draws_left = _draws_left(obs)
        unseen = TOTAL_TILES - int(seen.sum())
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
            tile = best_discard_v3(counts, len_div3, legal, seen, draws_left, unseen)
            if tile >= 0:
                return tile

        if self.use_calls:
            if mask[41] and _should_pon(counts, len_div3, obs, seen, legal,
                                        draws_left, unseen):
                return 41

        if mask[45]:
            return 45

        for i in range(ACTION_SPACE):
            if mask[i]:
                return i
        return ACTION_SPACE - 1

    def react_batch(self, obs, masks, invisible_obs=None):
        actions, q_values, is_greedy = [], [], []
        for o, m in zip(obs, masks):
            a = self._choose(o, m)
            q = [0.0] * len(m)
            q[a] = 1.0
            actions.append(a)
            q_values.append(q)
            is_greedy.append(False)
        return actions, q_values, [list(m) for m in masks], is_greedy
