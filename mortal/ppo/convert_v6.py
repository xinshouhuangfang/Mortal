"""Converts v4/v5 checkpoints and observations to the v6 layout (427 rows).

v6 drops the 53 rows that are always zero under the local rules (dora, aka,
riichi) and 32 rows that duplicate another one (the second and third tile of a
meld, always equal to the first without chi). Weights of duplicates are summed
into the row that stays, so a converted model behaves the same.

Usage: python -m ppo.convert_v6 IN.pth OUT.pth
"""
import sys

import numpy as np
import torch

# First row of each of the 4x4 meld slots in v4/v5: tile, tile, tile, kan, aka.
_MELDS = [383 + 5 * i for i in range(16)]
DEAD = [*range(4, 11),                                              # dora indicators
        *(355 + 7 * p + i for p in range(4) for i in (4, 5, 6)),    # aka in the rivers
        *(m + 4 for m in _MELDS),                                   # aka in melds
        *(468 + 3 * p + i for p in range(3) for i in (1, 2)),       # last tedashi flags
        *range(477, 486),                                           # riichi discards
        496, 497,                                                   # aka / dora of the offered tile
        502]                                                        # riichi available
DUPLICATES = {m + i: m for m in _MELDS for i in (1, 2)}
KEEP = np.array(sorted(set(range(512)) - set(DEAD) - set(DUPLICATES)))


def convert_obs(obs):
    """(..., 512, 34) v5 observations -> (..., 427, 34)."""
    return obs[..., KEEP, :]


def convert_weight(w):
    """First conv weight (C, 508 | 512, K) -> (C, 427, K)."""
    if w.shape[1] == 508:
        w = torch.cat((w, w.new_zeros(w.shape[0], 4, w.shape[2])), 1)
    w = w.clone()
    for src, dst in DUPLICATES.items():
        w[:, dst] += w[:, src]
    return w[:, torch.from_numpy(KEEP)]


def convert_checkpoint(st):
    version = st['config']['control']['version']
    if version not in (4, 5):
        raise ValueError(f'cannot convert version {version}')
    key = 'encoder.net.0.weight'
    st['mortal'][key] = convert_weight(st['mortal'][key])
    st['config']['control']['version'] = 6
    return st


if __name__ == '__main__':
    src, dst = sys.argv[1:]
    torch.save(convert_checkpoint(torch.load(src, weights_only=False, map_location='cpu')), dst)
