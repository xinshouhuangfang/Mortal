#!/usr/bin/env python3
"""Play the local single-kyoku mahjong rules as a human.

You sit at East (seat 0) against three copies of one opponent. Game logs are
saved to `log_dir` (default `play_human_logs/`) as .json.gz.

Local rules reminder: tsumo only, except ron on a robbed kan (chankan); winner
+6000 and the other three -2000, exhaustive draw 0. No dora/aka/riichi/chi, no
yaku requirements, and a hanchan is a single kyoku.

Usage:
  # against a trained checkpoint
  python play_human.py --state /tmp/opencode/bc/mortal.pth

  # against the rule-based agents
  python play_human.py --opponent heuristic_v2
  python play_human.py --opponent heuristic

  # several games in a row
  python play_human.py --opponent heuristic_v2 --games 3

  # search is on by default for the model opponent; --no-search disables it
  python play_human.py --no-search

  # GUI (tkinter)
  python play_human.py --opponent heuristic_v2 --gui

If libpython is not found, run with:
  LD_LIBRARY_PATH=/root/miniconda3/lib python play_human.py ...
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import secrets
import torch

from config import config
from model import Brain, DQN, CategoricalPolicy
from engine import MortalEngine
from search import SearchEngine
from libriichi.arena import OneVsThree


def build_model_engine(state_file, device, search=False):
    state = torch.load(state_file, weights_only=True, map_location=torch.device('cpu'))
    c = state['config']
    version = c['control'].get('version', 1)
    # policy (BC / PPO) checkpoints use GroupNorm and store
    # the policy head as `policy_net`; legacy DQN checkpoints use BatchNorm and
    # store `current_dqn`.
    norm = 'BN' if any('running_mean' in k for k in state['mortal']) else 'GN'
    mortal = Brain(
        version=version,
        conv_channels=c['resnet']['conv_channels'],
        num_blocks=c['resnet']['num_blocks'],
        Norm=norm,
    ).eval()
    if 'policy_net' in state:
        dqn = CategoricalPolicy().eval()
        dqn.load_state_dict(state['policy_net'])
    elif 'current_dqn' in state:
        dqn = DQN(version=version).eval()
        dqn.load_state_dict(state['current_dqn'])
    else:
        raise KeyError(f"checkpoint {state_file} has neither 'policy_net' nor 'current_dqn'")
    mortal.load_state_dict(state['mortal'])
    engine_class = SearchEngine if search else MortalEngine
    return engine_class(
        mortal,
        dqn,
        is_oracle=False,
        version=version,
        device=device,
        enable_amp=True,
        enable_rule_based_agari_guard=True,
        name='mortal',
    )


def build_engine(args, device):
    if args.opponent == 'heuristic':
        from heuristic import HeuristicEngine
        return HeuristicEngine('heuristic')
    if args.opponent == 'heuristic_v2':
        from heuristic_v2 import HeuristicV2Engine
        return HeuristicV2Engine('heuristic_v2', use_kan=not args.no_kan)
    return build_model_engine(args.state, device, args.search)


def main():
    parser = argparse.ArgumentParser(description='人类 vs 本地规则 AI（你坐东家）')
    parser.add_argument('--opponent', choices=['model', 'heuristic', 'heuristic_v2'],
                        default='model', help='对手类型（默认 model）')
    parser.add_argument('--state', default='mortal.pth',
                        help='对手模型权重（仅 --opponent model 使用，默认 mortal.pth）')
    parser.add_argument('--games', type=int, default=1, help='连续对局数（默认 1）')
    parser.add_argument('--log_dir', default='play_human_logs', help='牌谱保存目录')
    parser.add_argument('--gui', action='store_true', help='使用图形界面（tkinter）')
    search_group = parser.add_mutually_exclusive_group()
    search_group.add_argument('--search', dest='search', action='store_true', default=True,
                              help='搜索切牌/碰牌/碰后切牌后决定，更强但更慢（默认开启，仅 --opponent model）')
    search_group.add_argument('--no-search', dest='search', action='store_false',
                              help='关闭搜索，直接按模型策略决策（更快）')
    parser.add_argument('--no-kan', action='store_true', help='heuristic_v2 对手不杠')
    args = parser.parse_args()

    device = torch.device(config['control']['device'])
    engine = build_engine(args, device)

    print('规则：通常只能自摸；加杠可被抢杠荣和（唯一荣和）；赢家 +6000，其余三家各 -2000；流局全 0。')
    print('      无宝牌 / 赤宝 / 立直 / 吃。')
    print(f'对手：{args.opponent}' + (f'（{args.state}）' if args.opponent == 'model' else ''))
    print()

    if args.gui:
        from human_gui import run_gui
        scores = run_gui(
            engine=engine,
            log_dir=args.log_dir,
            seed_start=(60000, secrets.randbits(16)),
            state_file=args.state if args.opponent == 'model' else args.opponent,
        )
        if scores is None:
            print('已中止（窗口关闭时游戏未结束）')
            return
    else:
        print('每次轮到你时，按提示输入：')
        print('  牌名（如 1m, 5p, E / S / W / N / P / F / C），或数字 0-36')
        print('  指令：tsumo / ron / pon / daiminkan / kakan / ankan / pass / none')
        print('  （ron 仅用于抢杠；riichi / chi 在本规则下不可用）')
        print()

        env = OneVsThree(disable_progress_bar=True, log_dir=args.log_dir)
        scores = []
        for g in range(args.games):
            if args.games > 1:
                print(f'\n========== 第 {g + 1}/{args.games} 局 ==========')
            scores.extend(env.human_vs_py(
                engine=engine,
                seed_start=(60000 + g, secrets.randbits(16)),
                seed_count=1,
            ))

    print()
    print('===== 结果（净分差 = 终局分 - 25000） =====')
    total = 0
    for i, s in enumerate(scores, 1):
        total += s[0]
        print(f'第{i}局: 你(东家) {s[0]:+6d} | AI {s[1]:+6d} / {s[2]:+6d} / {s[3]:+6d}')
    print(f'你的总净分: {total:+d}')


if __name__ == '__main__':
    main()
