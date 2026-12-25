"""Checkpoint IO and the temperature-sampling engine shared by the PPO scripts."""
import os
import time

import numpy as np
import torch

from engine import MortalEngine
from model import Brain, CategoricalPolicy

DEVICE = torch.device(os.environ.get('MORTAL_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))


def load_checkpoint(path):
    """Returns (brain, policy, config) on the CPU."""
    st = torch.load(path, weights_only=False, map_location='cpu')
    cfg = st['config']
    brain = Brain(version=cfg['control']['version'],
                  conv_channels=cfg['resnet']['conv_channels'],
                  num_blocks=cfg['resnet']['num_blocks'], Norm='GN')
    policy = CategoricalPolicy()
    brain.load_state_dict(st['mortal'])
    policy.load_state_dict(st['policy_net'])
    return brain, policy, cfg


def save_checkpoint(path, brain, policy, value, cfg):
    torch.save({
        'mortal': brain.state_dict(),
        'policy_net': policy.state_dict(),
        'value_net': value.state_dict(),
        'config': cfg,
        'timestamp': time.time(),
    }, path)


def temp_probs(p, masks, T):
    """q(a|s) proportional to p(a|s)^(1/T) on legal actions (p is base softmax)."""
    if T == 1.0:
        return p
    logp = torch.log(p.clamp_min(1e-30)) / T
    logp = logp.masked_fill(~masks, -1e9)
    return torch.softmax(logp, dim=-1)


class SamplingEngine(MortalEngine):
    """Samples from the temperature-scaled policy, without TTA or guards."""

    def __init__(self, brain, policy, version, temp, name='trainee'):
        super().__init__(brain, policy, is_oracle=False, version=version,
                         device=DEVICE, enable_amp=True, name=name)
        self.temp = float(temp)
        # Training samples must not be altered by the greedy hand DP guard.
        self.hand_dp = None

    def react_batch(self, obs, masks, invisible_obs):
        with torch.autocast(self.device.type, dtype=torch.bfloat16), torch.inference_mode():
            obs_t = torch.as_tensor(np.stack(obs, axis=0), device=self.device)
            masks_t = torch.as_tensor(np.stack(masks, axis=0), device=self.device)
            p = self.dqn(self.brain(obs_t), masks_t).float()
            q = temp_probs(p, masks_t, self.temp)
            acts = torch.distributions.Categorical(probs=q).sample()
        return acts.tolist(), q.tolist(), masks_t.tolist(), [False] * len(acts)
