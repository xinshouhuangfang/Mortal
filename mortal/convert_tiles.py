"""把 log-viewer 的麻将牌 gif 贴图转成 Android assets 用的 PNG。

用法（从仓库根）：
    python3 mortal/convert_tiles.py

输入：log-viewer/files/images/p_{name}_1.gif（33x59 单帧正面贴图）
输出：android/app/src/main/assets/tiles/tile_{name}_r{angle}.png

旋转用 PIL 先放大(LANCZOS)再 rotate(NEAREST, expand=True)，与 human_gui.py::TileImages._load
一致，保证横竖牌宽高互换（竖 132x236，横 236x132），比例一致便于牌河对齐。
angle 取 4 个方向（PIL 逆时针）：0=正放(bottom) 90=right 180=top 270=left。
"""
import os

from PIL import Image

SRC_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'log-viewer', 'files', 'images'
)
OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'android', 'app', 'src', 'main', 'assets', 'tiles'
)

SCALE = 4
ANGLES = [0, 90, 180, 270]

# 34 种牌 + 牌背，顺序与 TableScreen.kt 的 tile id 一致
TILE_NAMES = (
    [f'ms{i}' for i in range(1, 10)]           # 万 0-8
    + [f'ps{i}' for i in range(1, 10)]         # 筒 9-17
    + [f'ss{i}' for i in range(1, 10)]         # 索 18-26
    + ['ji_e', 'ji_s', 'ji_w', 'ji_n',         # 27-30 东南西北
       'ji_c', 'ji_h', 'no']                   # 31-33 白发中
)
BACK_NAME = 'bk'


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    count = 0
    for name in TILE_NAMES + [BACK_NAME]:
        with Image.open(os.path.join(SRC_DIR, f'p_{name}_1.gif')) as src:
            base = src.convert('RGBA').resize(
                (src.width * SCALE, src.height * SCALE), Image.LANCZOS
            )
        for angle in ANGLES:
            im = base if angle == 0 else base.rotate(angle, Image.NEAREST, expand=True)
            im.save(os.path.join(OUT_DIR, f'tile_{name}_r{angle}.png'), 'PNG')
            count += 1
    print(f'已转换 {count} 张图 -> {OUT_DIR}')


if __name__ == '__main__':
    main()
