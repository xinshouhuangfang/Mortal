# 当前模型（DAgger r2）

- 文件：`mortal/mortal.pth`（Git LFS）
- 来源：`baseline.pth` → BC（老师 `heuristic.py`）→ DAgger r2（老师 `heuristic_v2.py`）
- 训练：3000 局 on-policy 对局 + v2 重标注，12 epoch，batch 64，lr 1e-4；
  对老师动作的 argmax 一致率 **99.1%**。

## 评测

统一 seed（`94000`, key `0xD00D`），500 seeds = 2000 局，分数尺度为 **6/2**：

| 对手 | 自摸率 | 流局率 | 净分/局（含买马 + 番型） |
|---|---|---|---|
| `baseline.pth` | 26.2% | 18.3% | **+0.800** |
| `heuristic.py`（v1） | 22.5% | 14.3% | +0.200 |
| `heuristic_v2.py`（v2） | 20.7% | 11.7% | −0.300 |

注：买马倍数与番型只改变分数、不改变自摸率；跨 seed 比较强弱时以**自摸率**为准。
当前 v2/r2 都是“纯速度”策略，在番型规则下已不是最优。

## 对局

```bash
cd mortal

# 对当前模型
python play_human.py --state mortal.pth --games 5

# 更强的规则对手
python play_human.py --opponent heuristic_v2 --games 5

# 赛后分析（对比 v2）
python analyze_play.py --last 5
```

## 规则

单 kyoku；只能自摸（无荣和）；基础分赢家 +6、其余三家各 −2；流局全 0。

**买马**：自摸后从牌山底部（最后才会摸到的两张）取最多两张牌，命中
`1/5/9 万、1/5/9 筒、1/5/9 条、红中、东风` 的每张使倍数 +1：

| 命中 | 倍数 | 赢家 | 其他每家 |
|---|---|---|---|
| 0 | ×1 | +6 | −2 |
| 1 | ×2 | +12 | −4 |
| 2 | ×3 | +18 | −6 |

**番型**（无封顶，加法）：基础 1 番；对对胡 +1；混一色 +1（一门花色 +
字牌，全字牌按混一色）；清一色 +2；七对 +2（必须门清）；豪华七对额外 +1
（有 4 张相同且未开暗杠，双豪华也只 +1）。

| 牌型 | 番 | 赢家/每家（未含买马） |
|---|---|---|
| 普通和牌 | 1 | +6 / −2 |
| 对对胡、混一色 | 2 | +12 / −4 |
| 清一色、七对、混一色+对对胡 | 3 | +18 / −6 |
| 清一色+对对胡、豪华七对 | 4 | +24 / −8 |
| 清一色+七对 | 5 | +30 / −10 |

最终结算：`赢家 +6·fan·m`，其他 `−2·fan·m`（m 为买马倍数）。
买马由牌山底部固定两张决定，玩家无法影响，只放大分数。
牌型判定可用 `libriichi.algo.fan(counts, fuuro, ankans)` 查询。

无宝牌 / 赤宝 / 立直 / 吃。

## 相关脚本

- `one_vs_three.py`：1v3 对局；`[1v3.challenger].type` 支持
  `model` / `heuristic` / `heuristic_v2` / `heuristic_v3`。
- `heuristic.py` / `heuristic_v2.py` / `heuristic_v3.py`：规则 agent。
- `train_1v3_logs.py`：在 1v3 日志上训练，`loss = bc | online | awr`。
- `analyze_play.py`：人机牌谱分析（对比 v2 的进张损失）。
- `rescale_logs.py`：把旧 6000 尺度牌谱的 deltas 迁移到 6/2 尺度。

## 分数尺度

`libriichi` 与训练脚本已统一为 6/2：日志 deltas 只有 `-2 / 0 / +6`，
训练优势同为 `-2 / 0 / +6`。旧牌谱需要运行一次 `rescale_logs.py`。
