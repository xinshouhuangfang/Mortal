# HANDOFF：当前状态与实验结论

这封文档用于**换机器 / 新开 opencode 会话**时快速接手。先读 `AGENTS.md`，
再读这里；`mortal/MODEL.md` 里有规则、模型和评测的细节。

最后更新：2026-12-13

---

## 1. 当前交付物

| 项目 | 状态 |
|---|---|
| 已发布模型 | `mortal/mortal.pth` = **DAgger r3**（Git LFS） |
| 网络 | Mortal v4，32 通道 × 16 残差块，约 **1.54M 参数** |
| 当前最强策略 | `mortal/heuristic_v2.py`（脚本，仍比模型强约 0.2/局） |
| 规则 | 单 kyoku、只能自摸、无荣和（抢杠除外）；详见 `MODEL.md` |
| 评测 | 4000 seeds = 16000 局，按 seed 聚类 bootstrap |

### r3 的来历

- 从 r2 初始化；
- r2 对 `heuristic_v2` 生成 6000 局 on-policy 数据（探索率 0.1）；
- 用 v2 重标注，12 epoch，batch 64，lr 5e-5；
- 对 v2 动作 argmax 一致率 **99.25%**。

### r3 的真实水平

| 对局 | 局数 | 自摸率 | 均势 | 净分 |
|---|---|---|---|---|
| r3 vs r2 | 16000 | 0.2216 [0.2156, 0.2276] | 0.2178 | +0.042 [−0.050, +0.133] |
| r3 vs v2（单批 94000） | 4000 | 0.2067 | 0.221 | −0.235 |
| r3 vs v2（跨 seed） | — | 0.211 | 0.220 | 约 −0.13 ~ −0.26 |

**结论：r3 与 r2 统计上打平，对 baseline 的点估计略好（+1.117 vs +0.958），
但仍明显弱于 v2。** 之前“r3 对 r2 +0.185”是 seed 波动，已在 `MODEL.md`
修正。

---

## 2. 评测协议（重要）

arena 每个 seed 打 4 局，**同一副牌、只轮换座位**。所以：

- 4 局不是独立样本，独立单位是 **seed**；
- 4000 seeds 的净分 CI 约 ±0.09，自摸率 CI 约 ±0.6~0.9pp；
- 比较模型必须用**同 seed 头对头**，不要拿“各自打 v2 的净分”跨 seed 比；
- 单批 +0.05 级别的差异基本不可信。

推荐流程：

1. 固定 seed battery A 做开发；
2. 另留 battery B 做最终确认；
3. 净分 CI 下界 > 0，且自摸率 CI 高于均势，才算“超过 v2”；
4. 不要看完结果再换 seed。

---

## 3. 已经证伪的方向（不要重复踩）

| 方向 | 结果 |
|---|---|
| v4 番数潜力（beta 扫描） | 8000 局 +0.0037，噪声 |
| v5/v6 番数规划（1–2 向听） | 4000 局 +0.018~0.031，自摸率贴均势 |
| v7 杠防守 | 无收益；永不加杠 −0.1345；大惩罚 −0.89 |
| DAgger r4（分歧 ×5） | 回归，vs v2 −0.275 |
| DAgger r4b/r4c（温和） | 约等于 r3；r4c vs r3 −0.067 [−0.155, +0.020] |
| 64×20 大模型（从零 BC） | vs v2 −0.400，vs baseline +0.972，更差 |
| PPO / 归一化奖励 RL | vs v2 −0.303 / −0.226，仍低于 v2 |
| 碰/过反事实规则 | 6000 seeds +0.033 [−0.082, +0.152]，不显著 |
| 听牌番数-EV | 仅 0.33% 决策不同，粗估 +0.02~0.04/局 |
| 信念采样校准 | 公开信息只比“巡目”多约 0.02 AUC |
| 冻结 r3 特征 + 价值/Q | Q 相关性 0.12–0.16；win AUC 0.55；argmax 一致 26% |

### 关键统计事实

- 本地番型分布（v2 自对弈）：1 番 95.75%，2 番 0.67%，3 番 3.58%
  （主要是七对）。0.67% 是**速度策略的副产品**，不是规则上限。
- 标准麻将参考：日麻混一色 4–6%、对对和 1.5–3%、七对 2–3%；
  国标混一色约 7%、碰碰胡约 6%。本地 2 番低，是因为 v2 不规划番数，
  且本地混一色/清一色赔付更低、没有立直/宝牌/吃/荣和可叠加。
- 四人零和，+1pp 自摸率 ≈ **+0.16 分/局**；+0.1/局只需 +0.6pp 自摸率，
  已经在 4000 seeds 的噪声边缘。
- 杠事件频率：大明杠 0.428/局、加杠 0.194/局、暗杠 0.162/局；
  抢杠占加杠 4.1%。加杠是正 EV，不要普遍回避。

### 结论

这套规则把麻将变成了**速度竞赛**：番型稀疏（在速度策略下）、防守价值低、
杠收益小、买马放大了方差。v2 的“向听 + live ukeire”已经接近这个目标的
局部最优，剩余可改进空间大概率 **< 0.1/局**，且低于评测噪声。

---

## 4. 还没做 / 可选的下一步

- **B1（收口）**：保留 r3，完善文档/可用性，不再追统计上不可见的差距。
- **B2（研究）**：端到端价值网络（不要冻结 policy trunk）、10 万局级数据、
  低方差目标（P(自摸) + 期望番数）、保守 1-ply；**不要上 MCTS**。
  - 建议先做 5 天 B2-lite，第 2 天用反事实回放验证“价值能否排序动作”；
  - 排序不行就停，不要直接扩到两周。
- 自对弈 RL 提升慢的原因：单局回报 std ≈ 6，检测 +0.05 需约 5.5 万局；
  策略已接近局部最优，梯度信号被噪声淹没；四人非平稳；没有搜索改进算子。

---

## 5. 常用命令

### 和 v2 对战（文本）

```bash
cd mortal
LD_LIBRARY_PATH=/root/miniconda3/lib python3 play_human.py \
    --opponent heuristic_v2 --games 3
```

操作：牌名 `1m/5p/E/S/W/N/P/F/C` 或数字 `0-36`；指令
`tsumo/pon/daiminkan/kakan/ankan/pass/none`。

### GUI（需要 DISPLAY）

```bash
python3 play_human.py --opponent heuristic_v2 --games 3 --gui
```

当前服务器没有 `$DISPLAY`，会报 `TclError: no display name`；请在本机
Linux 桌面、SSH X11 转发（`ssh -X`）或 VNC 里运行。

### 和当前模型对战

```bash
python3 play_human.py --opponent model --state mortal.pth --games 3
```

### 赛后分析

```bash
python3 analyze_play.py --last 3
```

---

## 6. 文件地图

| 路径 | 内容 |
|---|---|
| `AGENTS.md` | 项目基线上下文（先读） |
| `HANDOFF.md` | 本文件：当前状态与负结果 |
| `mortal/MODEL.md` | 规则、模型、评测数字 |
| `mortal/mortal.pth` | 当前 r3 模型（LFS） |
| `mortal/heuristic_v2.py` | 当前最强策略（速度 + live ukeire） |
| `mortal/heuristic_v4.py` ~ `v7.py` | 番数/杠防守实验（负结果） |
| `mortal/play_human.py` | 人机对战（文本/GUI） |
| `mortal/human_gui.py` | tkinter 界面 |
| `libriichi/src/arena/one_vs_three.rs` | 1v3 arena、winner、`py_vs_py_single` |
| `libriichi/src/algo/fan.rs` | 本地番型检测 |
| `libriichi/src/arena/board.rs` | 买马、杠点、杠上开花、抢杠结算 |

实验脚本和中间结果在 `/tmp/opencode/`（**不在仓库里**）：

- `/tmp/opencode/dagger3/`：r3/r4c 训练
- `/tmp/opencode/v7/`：杠防守
- `/tmp/opencode/audit/`：听牌番数、碰/过反事实
- `/tmp/opencode/value/`：DQN/价值/胜负预测
- `/tmp/opencode/big64/`：64×20 BC

换机器后这些不一定会跟过去；需要复现时按本文件的方法重写即可。

---

## 7. 关于对话历史

opencode 的会话存在 `~/.local/share/opencode/opencode.db`（SQLite）。
换机器时**可以尝试**把这个文件一起复制过去（同一 opencode 版本），
但不保证兼容，也可能包含绝对路径。**可靠的做法就是本文件**：
新会话先读 `AGENTS.md` + `HANDOFF.md`，就能接上当前状态。
