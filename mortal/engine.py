import json
import traceback
import torch
import numpy as np
from torch.distributions import Normal, Categorical
from typing import *

# 本地规则下每个花色内 1<->9 / 2<->8 ... 完全对称（顺子、七对、混/清一色、
# 买马命中集合 {1,5,9} 均保持不变）。模型因 Conv1d 的固定牌序存在位置偏差，
# greedy 推理时对原局面与秩反射局面做概率平均，再套 wait guard。
_REFLECT_PERM = np.array(
    [s * 9 + (8 - r) for s in range(3) for r in range(9)] + list(range(27, 34)),
    dtype=np.int64,
)

# v5 观测中的行号，见 `libriichi/src/state/obs_repr.rs`
_KAN_SELECT_ROW = 494
_LIVE_WAITS_ROW = 508
_SHANTEN_ROW = 509
_FAN_WAITS_ROW = 510
_V2_DISCARD_ROW = 511

class MortalEngine:
    def __init__(
        self,
        brain,
        dqn,
        is_oracle,
        version,
        device = None,
        stochastic_latent = False,
        enable_amp = False,
        enable_quick_eval = True,
        enable_rule_based_agari_guard = False,
        name = 'NoName',
        explore_rate = 0,
        enable_wait_guard = True,
        enable_reflection_tta = True,
        enable_pon_guard = True,
        enable_fan_guard = True,
    ):
        self.engine_type = 'mortal'
        self.device = device or torch.device('cpu')
        assert isinstance(self.device, torch.device)
        self.brain = brain.to(self.device).eval()
        self.dqn = dqn.to(self.device).eval()   # 
        self.is_oracle = is_oracle
        self.version = version
        self.stochastic_latent = stochastic_latent

        self.enable_amp = enable_amp
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard
        self.name = name
        self.explore_rate = explore_rate
        self.enable_wait_guard = enable_wait_guard
        self.enable_reflection_tta = enable_reflection_tta
        self.enable_pon_guard = enable_pon_guard
        self.enable_fan_guard = enable_fan_guard

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with (
                torch.autocast(self.device.type, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                if (
                    self.enable_reflection_tta
                    and self.version in (4, 5)
                    and self.explore_rate == 0
                ):
                    actions, q_out, masks_out, is_greedy = self._react_batch_reflection(obs, masks, invisible_obs)
                else:
                    actions, q_out, masks_out, is_greedy = self._react_batch(obs, masks, invisible_obs)
            if self.enable_wait_guard and self.explore_rate == 0:
                self._apply_wait_guard(obs, masks, actions)
            if self.enable_pon_guard and self.explore_rate == 0:
                self._apply_pon_guard(obs, masks, actions, margin=1)
            if self.enable_fan_guard and self.version == 5 and self.explore_rate == 0:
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
        if self.version == 5:
            self._apply_wait_guard_v5(obs, actions, margin)
            return

        from libriichi.algo import shanten
        from heuristic_v2 import best_discard_v2, TILES_SEEN_ROW

        for i, a in enumerate(actions):
            if a >= 34:
                continue
            o = np.asarray(obs[i])
            m = np.asarray(masks[i]).astype(bool)
            counts = np.rint(o[:4].sum(axis=0)).astype(int)
            if counts[a] <= 0:
                continue
            ln = 4 - max(0, 14 - int(counts.sum())) // 3
            c2 = counts.copy(); c2[a] -= 1
            if shanten(c2.tolist(), ln) != 0:
                continue
            seen = np.rint(o[TILES_SEEN_ROW] * 4).astype(int)
            vt = best_discard_v2(counts, ln, m[:34], seen)
            if vt < 0 or vt == a:
                continue
            cv = counts.copy(); cv[vt] -= 1
            if shanten(cv.tolist(), ln) != 0:
                continue
            def live_waits(c):
                total = 0
                for u in range(34):
                    if c[u] >= 4:
                        continue
                    rem = 4 - int(seen[u])
                    if rem <= 0:
                        continue
                    c[u] += 1
                    if shanten(c.tolist(), ln) == -1:
                        total += rem
                    c[u] -= 1
                return total
            if live_waits(cv) - live_waits(c2) >= margin:
                actions[i] = int(vt)

    def _apply_wait_guard_v5(self, obs, actions, margin):
        # 与通用版本等价，但向听、有效待牌和 v2 切牌直接取自 v5 特征行。
        for i, a in enumerate(actions):
            if a >= 34:
                continue
            o = obs[i]
            if o[_KAN_SELECT_ROW, 0] > 0.5 or not o[_V2_DISCARD_ROW].any():
                continue
            vt = int(o[_V2_DISCARD_ROW].argmax())
            if vt == a or o[0, a] <= 0:
                continue
            if round(o[_SHANTEN_ROW, a] * 8) != 1 or round(o[_SHANTEN_ROW, vt] * 8) != 1:
                continue
            if round((o[_LIVE_WAITS_ROW, vt] - o[_LIVE_WAITS_ROW, a]) * 84) >= margin:
                actions[i] = vt

    def _apply_pon_guard(self, obs, masks, actions, margin=1):
        from libriichi.algo import shanten
        from heuristic_v2 import TILES_SEEN_ROW, PASS_TILE_ROW

        def live_waits(c, ln, seen):
            total = 0
            for u in range(34):
                if c[u] >= 4:
                    continue
                rem = 4 - int(seen[u])
                if rem <= 0:
                    continue
                c[u] += 1
                if shanten(c.tolist(), ln) == -1:
                    total += rem
                c[u] -= 1
            return total

        for i, a in enumerate(actions):
            if a != 45:
                continue
            m = np.asarray(masks[i]).astype(bool)
            if not m[41]:
                continue
            o = np.asarray(obs[i])
            counts = np.rint(o[:4].sum(axis=0)).astype(int)
            ln = 4 - max(0, 14 - int(counts.sum())) // 3
            if shanten(counts.tolist(), ln) != 0:
                continue
            p = int(np.argmax(o[PASS_TILE_ROW]))
            if counts[p] < 2:
                continue
            seen = np.rint(o[TILES_SEEN_ROW] * 4).astype(int)
            lw0 = live_waits(counts, ln, seen)
            h = counts.copy()
            h[p] -= 2
            best = -1
            for t in range(34):
                if h[t] <= 0:
                    continue
                h2 = h.copy()
                h2[t] -= 1
                if shanten(h2.tolist(), ln - 1) != 0:
                    continue
                lw = live_waits(h2, ln - 1, seen)
                if lw > best:
                    best = lw
            if best >= 0 and best - lw0 >= margin:
                actions[i] = 41

    def _apply_fan_guard(self, obs, masks, actions):
        # 听牌时若另一种听法的平均番数至少高 0.5，且“张数×番数”高出 5% 以上，
        # 则改切高番听牌。三项数值直接取自 v5 特征行。
        for i, a in enumerate(actions):
            if a >= 34:
                continue
            o = np.asarray(obs[i])
            if o[_KAN_SELECT_ROW, 0] > 0.5:
                continue
            shanten = np.rint(o[_SHANTEN_ROW] * 8) - 1
            waits = np.rint(o[_LIVE_WAITS_ROW] * 84)
            value = np.rint(o[_FAN_WAITS_ROW] * 336)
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

        match self.version:
            case 1:
                mu, logsig = self.brain(obs, invisible_obs)
                if self.stochastic_latent:
                    latent = Normal(mu, logsig.exp() + 1e-6).sample()
                else:
                    latent = mu
                q_out = self.dqn(latent, masks)
            case 2 | 3 | 4 | 5:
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
