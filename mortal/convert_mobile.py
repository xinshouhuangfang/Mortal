"""把 Mortal 发布模型转成 TorchScript（供 PyTorch Mobile / ONNX 在手机上跑）。

用法（在 mortal/ 目录下）：
    python convert_mobile.py

产出 mortal_policy.pt，并校验与 Python 模型的输出一致。
"""
import torch
import torch.nn as nn

from model import Brain, CategoricalPolicy
from obs_layout import OBS_VERSION


class MortalPolicy(nn.Module):
    """Brain + CategoricalPolicy 拼成一个前向：obs,mask -> logits(46)。"""

    def __init__(self, brain: Brain, policy: CategoricalPolicy):
        super().__init__()
        self.brain = brain
        self.policy = policy

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        phi = self.brain(obs)                              # (B, 427, 34) -> (B, 1024)
        phi = torch.tanh(self.policy.fc1(phi))             # -> (B, 256)
        logits = self.policy.fc2(phi)                      # -> (B, 46)
        logits = logits.masked_fill(~mask, -torch.inf)     # 非法动作置 -inf
        return logits


def build() -> MortalPolicy:
    state = torch.load('mortal.pth', weights_only=True, map_location='cpu')
    c = state['config']
    version = c['control'].get('version', 1)
    norm = 'BN' if any('running_mean' in k for k in state['mortal']) else 'GN'

    brain = Brain(
        version=version,
        conv_channels=c['resnet']['conv_channels'],
        num_blocks=c['resnet']['num_blocks'],
        Norm=norm,
    ).eval()
    policy = CategoricalPolicy().eval()
    policy.load_state_dict(state['policy_net'])
    brain.load_state_dict(state['mortal'])

    assert version == OBS_VERSION, f'版本不匹配: ckpt={version} obs_layout={OBS_VERSION}'
    return MortalPolicy(brain, policy).eval()


def main() -> None:
    torch.manual_seed(0)
    model = build()

    # 真实输入 shape：obs (B, 427, 34)，mask (B, 46)
    example_obs = torch.zeros(1, 427, 34)
    example_mask = torch.ones(1, 46, dtype=torch.bool)

    # trace
    traced = torch.jit.trace(model, (example_obs, example_mask))

    # 校验：随机输入，Python vs TorchScript
    for trial in range(3):
        obs = torch.randn(1, 427, 34)
        mask = torch.ones(1, 46, dtype=torch.bool)
        mask[0, (trial * 7) % 46] = False  # 随机禁掉几个动作
        mask[0, (trial * 7 + 13) % 46] = False

        with torch.no_grad():
            out_py = model(obs, mask)
            out_ts = traced(obs, mask)

        # 比较 softmax 概率（mask 位置 -inf -> 0，无 nan）；引擎 greedy 就是 argmax 概率
        probs_py = out_py.softmax(-1)
        probs_ts = out_ts.softmax(-1)
        max_diff = (probs_py - probs_ts).abs().max().item()
        same_argmax = bool((out_py.argmax(-1) == out_ts.argmax(-1)).all().item())
        same_shape = out_py.shape == out_ts.shape
        print(
            f'trial {trial}: shape={tuple(out_py.shape)} '
            f'max_abs_diff={max_diff:.3e} argmax_equal={same_argmax}'
        )
        assert max_diff < 1e-5, '输出不一致！'
        assert same_argmax and same_shape

    traced.save('mortal_policy.pt')
    print('\n已保存 mortal_policy.pt，输出与 Python 模型一致。')


if __name__ == '__main__':
    main()
