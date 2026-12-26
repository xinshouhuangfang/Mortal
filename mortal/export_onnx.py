"""把 Mortal 发布模型导出为 ONNX（供 onnxruntime-android 在手机上跑）。

用法（在 mortal/ 目录下）：
    python export_onnx.py

产出 mortal_policy.onnx：输入 obs (1,427,34) float32，输出 logits (1,46) float32。
非法动作的 mask 在 Kotlin 侧处理（argmax 时排除），不进模型。
"""
import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np

from convert_mobile import build


class LogitsOnly(nn.Module):
    """Brain + CategoricalPolicy 拼接，只输出 logits（不含 mask）。"""

    def __init__(self, brain, policy):
        super().__init__()
        self.brain = brain
        self.policy = policy

    def forward(self, obs):
        phi = self.brain(obs)              # (B,427,34) -> (B,1024)
        phi = torch.tanh(self.policy.fc1(phi))  # -> (B,256)
        return self.policy.fc2(phi)        # -> (B,46)


def main():
    torch.manual_seed(0)
    model = build()  # MortalPolicy(.brain, .policy)，已 eval
    m = LogitsOnly(model.brain, model.policy).eval()

    example = torch.zeros(1, 427, 34)
    torch.onnx.export(
        m,
        example,
        'mortal_policy.onnx',
        input_names=['obs'],
        output_names=['logits'],
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    print('已导出 mortal_policy.onnx')

    # 校验：随机输入下 PyTorch vs ONNX Runtime 的 argmax 一致性
    sess = ort.InferenceSession('mortal_policy.onnx', providers=['CPUExecutionProvider'])
    n_match = 0
    n_total = 0
    for trial in range(5):
        obs = torch.randn(1, 427, 34)
        with torch.no_grad():
            ref = m(obs).numpy()
        got = sess.run(['logits'], {'obs': obs.numpy().astype(np.float32)})[0]
        same = bool((ref.argmax(-1) == got.argmax(-1)).all())
        max_abs = float(np.abs(ref - got).max())
        n_total += 1
        n_match += int(same)
        print(f'trial {trial}: max_abs_diff={max_abs:.3e} argmax_equal={same}')
    print(f'argmax 一致 {n_match}/{n_total}')


if __name__ == '__main__':
    main()
