import json
import traceback
import torch
import numpy as np
from torch.distributions import Normal, Categorical
from typing import *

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

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with (
                torch.autocast(self.device.type, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                actions, q_out, masks_out, is_greedy = self._react_batch(obs, masks, invisible_obs)
            if self.enable_wait_guard and self.explore_rate == 0:
                self._apply_wait_guard(obs, masks, actions)
            return actions, q_out, masks_out, is_greedy
        except Exception as ex:
            raise Exception(f'{ex}\n{traceback.format_exc()}')

    def _apply_wait_guard(self, obs, masks, actions, margin=2):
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
            case 2 | 3 | 4:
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
