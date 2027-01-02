import json
import traceback
import torch
import numpy as np
from torch.distributions import Categorical
from typing import *
from obs_layout import (
    ANKAN_ROW, FAN_WAITS_ROW, FUURO_ROW, KAN_SELECT_ROW, LIVE_WAITS_ROW,
    PASS_TILE_ROW, SHANTEN_ROW, TILES_SEEN_ROW, V2_DISCARD_ROW,
)

# 本地规则下每个花色内 1<->9 / 2<->8 ... 完全对称（顺子、七对、混/清一色、
# 买马命中集合 {1,5,9} 均保持不变）。模型因 Conv1d 的固定牌序存在位置偏差，
# greedy 推理时对原局面与秩反射局面做概率平均，再套 wait guard。
_REFLECT_PERM = np.array(
    [s * 9 + (8 - r) for s in range(3) for r in range(9)] + list(range(27, 34)),
    dtype=np.int64,
)

class MortalEngine:
    def __init__(
        self,
        brain,
        dqn,
        is_oracle,
        version,
        device = None,
        enable_amp = False,
        enable_quick_eval = True,
        enable_rule_based_agari_guard = False,
        name = 'NoName',
        explore_rate = 0,
        enable_wait_guard = True,
        enable_reflection_tta = True,
        enable_pon_guard = True,
        enable_fan_guard = True,
        enable_hand_dp = True,
    ):
        self.engine_type = 'mortal'
        self.device = device or torch.device('cpu')
        assert isinstance(self.device, torch.device)
        self.brain = brain.to(self.device).eval()
        self.dqn = dqn.to(self.device).eval()   # 
        self.is_oracle = is_oracle
        self.version = version

        self.enable_amp = enable_amp
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard
        self.name = name
        self.explore_rate = explore_rate
        self.enable_wait_guard = enable_wait_guard
        self.enable_reflection_tta = enable_reflection_tta
        self.enable_pon_guard = enable_pon_guard
        self.enable_fan_guard = enable_fan_guard
        self.enable_hand_dp = enable_hand_dp
        # (budgets by shanten, node limit) for the Rust hand DP guard.
        self.hand_dp = ([1, 1, 1, 0], 30000) if enable_hand_dp else None

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with (
                torch.autocast(self.device.type, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                if self.enable_reflection_tta and self.explore_rate == 0:
                    actions, q_out, masks_out, is_greedy = self._react_batch_reflection(obs, masks, invisible_obs)
                else:
                    actions, q_out, masks_out, is_greedy = self._react_batch(obs, masks, invisible_obs)
            if self.enable_wait_guard and self.explore_rate == 0:
                self._apply_wait_guard(obs, masks, actions)
            if self.enable_pon_guard and self.explore_rate == 0:
                self._apply_pon_guard(obs, masks, actions, margin=1)
            if self.enable_fan_guard and self.explore_rate == 0:
                self._apply_fan_guard(obs, masks, actions)
            return actions, q_out, masks_out, is_greedy
        except Exception as ex:
            raise Exception(f'{ex}\n{traceback.format_exc()}')

    def _react_batch_reflection(self, obs, masks, invisible_obs):
        obs_arr = np.stack(obs, axis=0)
        masks_arr = np.stack(masks, axis=0)
        bsz = obs_arr.shape[0]
        obs_refl = obs_arr[:, :, _REFLECT_PERM]
        masks_refl = masks_arr.copy()
        masks_refl[:, :34] = masks_arr[:, _REFLECT_PERM]
        combined_obs = np.concatenate((obs_arr, obs_refl), axis=0)
        combined_masks = np.concatenate((masks_arr, masks_refl), axis=0)
        if invisible_obs is not None:
            inv_arr = np.stack(invisible_obs, axis=0)
            inv_refl = inv_arr[:, :, _REFLECT_PERM]
            combined_inv = list(np.concatenate((inv_arr, inv_refl), axis=0))
        else:
            combined_inv = None
        _, q_out, masks_out, is_greedy = self._react_batch(
            list(combined_obs), list(combined_masks), combined_inv
        )
        q_arr = np.asarray(q_out, dtype=np.float32)
        q_orig = q_arr[:bsz]
        q_refl = q_arr[bsz:]
        q_back = np.zeros_like(q_refl)
        q_back[:, _REFLECT_PERM] = q_refl[:, :34]
        q_back[:, 34:] = q_refl[:, 34:]
        q_avg = 0.5 * (q_orig + q_back)
        actions = q_avg.argmax(axis=-1).tolist()
        return actions, q_avg.tolist(), masks_out[:bsz], is_greedy[:bsz]

    def _apply_wait_guard(self, obs, masks, actions, margin=2):
        # 听牌时若 v2 切牌的有效待牌多出 margin 张以上，则改切 v2 的选择。
        for i, a in enumerate(actions):
            if a >= 34:
                continue
            o = obs[i]
            if o[KAN_SELECT_ROW, 0] > 0.5 or not o[V2_DISCARD_ROW].any():
                continue
            vt = int(o[V2_DISCARD_ROW].argmax())
            if vt == a or o[0, a] <= 0:
                continue
            if round(o[SHANTEN_ROW, a] * 8) != 1 or round(o[SHANTEN_ROW, vt] * 8) != 1:
                continue
            if round((o[LIVE_WAITS_ROW, vt] - o[LIVE_WAITS_ROW, a]) * 84) >= margin:
                actions[i] = vt

    def _apply_pon_guard(self, obs, masks, actions, margin=1):
        from libriichi.algo import shanten, fan

        def waits_value(c, ln, seen, fuuro, ak):
            if shanten(c, ln) != 0:
                return 0, 0
            total = 0
            value = 0
            for u in range(34):
                if c[u] >= 4:
                    continue
                rem = 4 - int(seen[u])
                if rem <= 0:
                    continue
                c[u] += 1
                if shanten(c, ln) == -1:
                    total += rem
                    value += rem * fan(c, fuuro, ak)
                c[u] -= 1
            return total, value

        def own_melds(o):
            fuuro = []
            for k in range(4):
                row = FUURO_ROW + 2 * k
                if o[row].max() > 0.5:
                    tile = int(o[row].argmax())
                    length = 4 if o[row + 1].max() > 0.5 else 3
                    fuuro.append([tile] * length)
            ak = [int(t) for t in np.where(o[ANKAN_ROW] > 0.5)[0]]
            return fuuro, ak

        for i, a in enumerate(actions):
            if a != 45:
                continue
            m = np.asarray(masks[i]).astype(bool)
            if not m[41]:
                continue
            o = np.asarray(obs[i])
            counts = np.rint(o[:4].sum(axis=0)).astype(int)
            ln = 4 - max(0, 14 - int(counts.sum())) // 3
            counts_list = counts.tolist()
            if shanten(counts_list, ln) != 0:
                continue
            p = int(np.argmax(o[PASS_TILE_ROW]))
            if counts[p] < 2:
                continue
            seen = np.rint(o[TILES_SEEN_ROW] * 4).astype(int)
            fuuro, ak = own_melds(o)
            lw0, v0 = waits_value(counts_list, ln, seen, fuuro, ak)
            h = counts.copy()
            h[p] -= 2
            fuuro_pon = fuuro + [[p, p, p]]
            best_lw = -1
            best_v = -1
            best_vw = -1
            for t in range(34):
                if h[t] <= 0:
                    continue
                h2 = h.copy()
                h2[t] -= 1
                if shanten(h2.tolist(), ln - 1) != 0:
                    continue
                lw, fv = waits_value(h2.tolist(), ln - 1, seen, fuuro_pon, ak)
                if lw > best_lw:
                    best_lw = lw
                if (fv, lw) > (best_v, best_vw):
                    best_v = fv
                    best_vw = lw
            if best_lw >= 0 and best_lw - lw0 >= margin:
                actions[i] = 41
                continue
            if best_vw >= 0 and best_v > 1.05 * max(v0, 1):
                avg0 = v0 / lw0 if lw0 > 0 else 0.0
                avg1 = best_v / best_vw if best_vw > 0 else 0.0
                if avg1 >= avg0 + 0.5:
                    actions[i] = 41

    def _apply_fan_guard(self, obs, masks, actions):
        # 听牌时若另一种听法的平均番数至少高 0.5，且“张数×番数”高出 5% 以上，
        # 则改切高番听牌。三项数值直接取自特征行。
        for i, a in enumerate(actions):
            if a >= 34:
                continue
            o = np.asarray(obs[i])
            if o[KAN_SELECT_ROW, 0] > 0.5:
                continue
            shanten = np.rint(o[SHANTEN_ROW] * 8) - 1
            waits = np.rint(o[LIVE_WAITS_ROW] * 84)
            value = np.rint(o[FAN_WAITS_ROW] * 336)
            if shanten[a] != 0 or waits[a] <= 0:
                continue
            ok = np.asarray(masks[i])[:34].astype(bool) & (o[:4].sum(axis=0) > 0)
            ok &= (shanten == 0) & (waits > 0)
            ok &= value / np.maximum(waits, 1) >= value[a] / waits[a] + 0.5
            ok &= value > 1.05 * value[a]
            if ok.any():
                actions[i] = int(np.where(ok, value, -1).argmax())

    def _react_batch(self, obs, masks, invisible_obs):
        obs = torch.as_tensor(np.stack(obs, axis=0), device=self.device)
        masks = torch.as_tensor(np.stack(masks, axis=0), device=self.device)
        if invisible_obs is not None:
            invisible_obs = torch.as_tensor(np.stack(invisible_obs, axis=0), device=self.device)
        batch_size = obs.shape[0]

        phi = self.brain(obs)
        q_out = self.dqn(phi, masks)

        if self.explore_rate > 0:
            is_greedy = torch.full((batch_size,), 1-self.explore_rate, device=self.device).bernoulli().to(torch.bool)
            # cast to float32: under AMP the probs are bfloat16 and can fail the
            # simplex validation of Categorical
            actions = torch.where(is_greedy, q_out.argmax(-1), Categorical(probs=q_out.to(torch.float32)).sample())
        else:
            is_greedy = torch.ones(batch_size, dtype=torch.bool, device=self.device)
            actions = q_out.argmax(-1)

        return actions.tolist(), q_out.tolist(), masks.tolist(), is_greedy.tolist()

def sample_top_p(logits, p):
    if p >= 1:
        return Categorical(logits=logits).sample()
    if p <= 0:
        return logits.argmax(-1)
    probs = logits.softmax(-1)
    probs_sort, probs_idx = probs.sort(-1, descending=True)
    probs_sum = probs_sort.cumsum(-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.
    sampled = probs_idx.gather(-1, probs_sort.multinomial(1)).squeeze(-1)
    return sampled

class ExampleMjaiLogEngine:
    def __init__(self, name: str):
        self.engine_type = 'mjai-log'
        self.name = name
        self.player_ids = None

    def set_player_ids(self, player_ids: List[int]):
        self.player_ids = player_ids

    def react_batch(self, game_states):
        res = []
        for game_state in game_states:
            game_idx = game_state.game_index
            state = game_state.state
            events_json = game_state.events_json

            events = json.loads(events_json)
            assert events[0]['type'] == 'start_kyoku'

            player_id = self.player_ids[game_idx]
            cans = state.last_cans
            if cans.can_discard:
                tile = state.last_self_tsumo()
                res.append(json.dumps({
                    'type': 'dahai',
                    'actor': player_id,
                    'pai': tile,
                    'tsumogiri': True,
                }))
            else:
                res.append('{"type":"none"}')
        return res

    # They will be executed at specific events. They can be no-op but must be
    # defined.
    def start_game(self, game_idx: int):
        pass
    def end_kyoku(self, game_idx: int):
        pass
    def end_game(self, game_idx: int, scores: List[int]):
        pass
