# Mortal 花色共享新架构 SuitModelV3（实验版）

> 状态：当前 `SuitModelV3` 在全新 20k 电池上与已发布 v5 iter13 基本打平
> （配对净分 +0.0086 [−0.0273,+0.0430]）；正在从 `suitv3_ep10.pth` 做 PPO 强化，
> 尚未替换正式发布模型。正式发布仍为 `mortal/mortal.pth`（96×24 v5 iter13）。

## 1. 总体结构

```mermaid
flowchart TD
    A["obs v5: (B, 512, 34)<br/>508 原特征 + 4 贵价特征"] --> B["紧凑选择 459 行<br/>(B, 459, 34)"]
    B --> C1["万子 9 秩<br/>(B*3, 459, 9)"]
    C1 --> D["共享 Suit ResNet 主干<br/>SymConv1d(459→96)<br/>24× SuitResBlock(96)<br/>GroupNorm32 + Mish<br/>SymConv1d(96→32)"]
    D --> E1["每牌位 token: (B, 34, 32)<br/>m/p/s 各9 + 字牌7"]
    E1 --> F["Linear 32→256<br/>+ 对称秩嵌入[0,1,2,3,4,3,2,1,0]<br/>+ suit_emb(3,256) + honor_emb(7,256)"]
    F --> G["Transformer Encoder ×4<br/>d=256, heads=4, FFN=256, norm_first"]
    G --> H["H: (B, 34, 256)"]
    G --> I["mean_pool + max_pool<br/>ctx: (B, 512)"]
    B --> J1["raw_t: 13 个逐牌关键特征<br/>(B, 34, 13)"]
    B --> J2["raw_g: 12 个全局标量<br/>(B, 12)"]
    I --> K["gctx = concat(ctx, raw_g)<br/>(B, 524)"]
    K --> L1["Shared Tile Head ×34<br/>concat(H, gctx, raw_t): 793→256→128→1"]
    H --> L1
    J1 --> L1
    L1 --> M1["+ 花色-秩对称 bias(3×9)<br/>+ 字牌 bias(7)"]
    M1 --> N1["34 个牌动作 logits"]
    K --> L2["Non-tile Head<br/>524→256→128→12"]
    L2 --> N2["12 个非牌动作 logits<br/>(碰/杠/过/和等)"]
    N1 --> O["动作 logits: (B, 46) → mask → softmax"]
    N2 --> O
    K --> P["phi_mlp<br/>524→512→1024"]
    P --> Q["ValueHead<br/>1024→256→1 (PPO critic)"]
```

## 2. 输入：455 有效基础特征 + 4 贵价特征 = 459 通道

- 原始 `obs v5` 形状为 `(512, 34)`：
  - 前 `508` 行是 v4 观测，其中 **53 个恒零通道** 在紧凑输入中丢弃：
    - 宝牌指示牌 7 行、赤牌概览 12 行、赤牌副露 16 行；
    - last-tedashi 预留 padding 6 行、无立直 9 行；
    - can_pass 无用/宝牌 2 行、discard 预留 1 行；
  - 后 `4` 行是 v5 贵价特征，保留并参与输入：
    - 行 508：v2 口径 live ukeire / live waits；
    - 行 509：切牌后向听数；
    - 行 510：番数加权待牌；
    - 行 511：v2 best discard one-hot。
- 实际送入 `SuitModelV3` 的通道数：`455 + 4 = 459`，即 `(B, 459, 34)`。

## 3. 花色分段 + 共享 ResNet 编码器

34 个牌种按规则切分：

```
[ m1..m9 (9) | p1..p9 (9) | s1..s9 (9) | E S W N P F C (7) ]
```

- 万/筒/条三段 + 字牌段分别送入 **同一套权重** 的 Suit ResNet；
- `SymConv1d` 在前向时强制卷积核左右对称：
  `w_eff = 0.5 * (w + flip(w))`，保证对秩反射 `1↔9` 等变；
- 24 个 `SuitResBlock(96)`：
  - `GroupNorm(32, 96, eps=1e-3) → Mish → SymConv1d(96→96)`
  - `GroupNorm → Mish → SymConv1d(96→96)`
  - `ChannelAttention(96)`
  - 残差相加；
- 输出经 `GroupNorm → Mish → SymConv1d(96→32) → Mish`；
- 三个花色段和字牌段重新拼成 34 个牌位 token：`(B, 34, 32)`。

## 4. Token 投影、嵌入与 Transformer 混合

- `Linear(32 → 256)` 得到 token `(B, 34, 256)`；
- 秩嵌入强制对称：`[e0,e1,e2,e3,e4,e3,e2,e1,e0]`（5 个可学习向量展开成 9 秩）；
- 花色嵌入：3 个可学习 `suit_emb`（不破坏秩反射等变，但保留 teacher 的
  花色偏好）；
- 字牌嵌入：7 个可学习 `honor_emb`；
- `TransformerEncoder` ×4：
  - `d_model=256`，`nhead=4`，`dim_feedforward=256`，GELU，`norm_first=True`，
    dropout=0；
- 输出 `H: (B, 34, 256)`；全局池化：
  - `mean(H)` 与 `max(H)` 拼接为 `ctx: (B, 512)`。

## 5. 双通道输出头与原始特征直连

### 5.1 逐牌动作头（34 个牌动作）

- `gctx = concat(ctx(512), raw_g(12)) : (B, 524)`；
- `raw_t`：从原始 459 行输入里直接取 13 个逐牌关键行：
  `[手牌计数×4, tiles_seen, waits, pass_tile, discard_candidates,
  keep_shanten, next_shanten, unconditional_tenpai, ankan_cand, kakan_cand]`；
- 每个牌位拼接：
  `[H_i(256), gctx(524), raw_t_i(13)] → 793`
- Shared Tile Head：`793 → 256 → 128 → 1`，34 个牌位共享权重；
- 加上 reflection-symmetric 的花色-秩 bias（`3×5` 展开成 `3×9`）和字牌 bias（7）；
- 输出 34 个牌动作 logits。

### 5.2 非牌动作头（12 个非牌动作）

- 输入 `gctx(524)`；
- `524 → 256 → 128 → 12`；
- 输出动作 34..45 对应的 12 个 logits（碰、杠、过、和等）。

最终 `46` 个动作 logits 经过合法 mask 与 softmax 得到策略分布。

### 5.3 价值特征

- `phi_mlp(gctx 524) → 512 → 1024` 得到 `phi: (B, 1024)`；
- `ValueHead(1024 → 256 → 1)` 作为 PPO critic 输出状态价值。

## 6. 参数量与关键尺寸

| 模块 | 形状/配置 |
|---|---|
| 输入 | `(B, 459, 34)` |
| 花色共享主干 | `SymConv1d(459→96)` + 24 blocks × 96 通道 + `SymConv1d(96→32)` |
| Token 维度 | 32 → 256 |
| Transformer | 4 层，4 heads，FFN 256，d=256 |
| 全局上下文 | 2×256 = 512 |
| Tile head 输入 | 256 + 524 + 13 = **793** |
| Tile head 输出 | 34 个牌动作 logits |
| Non-tile head | 524 → 256 → 128 → 12 |
| Value 特征 | 1024 |
| 总参数量 | **约 4.30M**（4,302,707） |

## 7. 对称性与推理 guard

- **秩反射等变**：
  - 卷积核左右对称；
  - 秩嵌入 `[0,1,2,3,4,3,2,1,0]` 对称；
  - per-tile action 头权值共享；
  - 因此原视图和秩反射视图输出完全一致（实测最大概率差 <1e-7），
    推理时**不需要**再做 2× 秩反射 TTA；
- **花色偏好**：
  - 主干权重 Shared，但保留 `suit_emb`、花色-秩 bias 以匹配 teacher 的
    花色偏好；因此不强制花色置换等变；
- **推理 guard**：
  - 仍启用 `wait guard`（margin=2）和 `pon guard`（margin=1）；
  - 训练采样时走 suit 模型自身温度采样，不套 guard。

## 8. 当前训练流程

1. **离线蒸馏（已完成）**：
   - teacher = 当前发布 `v5 iter13 + 秩反射 TTA`；
   - 数据：`/tmp/opencode/selfplay_rl96_big` 的 985,053 个状态；
   - 从 `suit8_ep11` 热启动，459 通道，10 epoch；
   - loss 0.1668，teacher argmax/sub_arg 约 95.5%；
   - 20k 电池相对当前 v5 iter13：净分 +0.0086 [−0.0273,+0.0430]，基本打平。
2. **在线 PPO（进行中）**：
   - 从 `suitv3_ep10.pth` 出发；
   - 每轮 12k 自对弈 + 12k 对 v2，T=3.0，lr=1e-5，8 轮；
   - 评估时套 wait guard + pon guard；
   - 目标：在 20k 电池上把相对 v5 iter13 的打平变成显著正收益。
