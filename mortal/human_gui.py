#!/usr/bin/env python3
"""tkinter GUI for playing a mahjong hanchan as a human against the Mortal AI.

The game loop runs in a background thread (Rust arena via `human_gui_vs_py`);
`HumanGuiEngine.react_state` is called on each human turn, which pushes the
state to the GUI thread and blocks until the user picks an action.
"""
import base64
import io
import os
import sys
import queue
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tkinter as tk

try:
    from PIL import Image
except ImportError:
    Image = None

IMAGE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'log-viewer', 'files', 'images'
)
POSE_UPRIGHT = 1
POSE_LAID = 3
# 牌图标缩放倍数（原始贴图 33x59）；所有区域的牌统一为手牌大小
TILE_SCALE = 2.3
# 自己的手牌放大显示，方便操作
HAND_TILE_SCALE = 2.3
# 中央显示的最近打出的牌
CENTER_TILE_SCALE = 2.3
# 每家牌河按该玩家自己的视角旋转（与 log-viewer 的 CSS 旋转一致）：
# 下家(自己) 0°，右家 270°顺时针 = 90°逆时针，上家 180°，左家 90°顺时针 = 270°逆时针。
# 这里给 PIL 用的角度是逆时针。
SEAT_ROTATION = {'bottom': 0, 'right': 90, 'top': 180, 'left': 270}
# 牌河按该玩家自身视角固定为 3 排，每排 7 张；另外预留第 4 排给超过 21 张的
# 情况（空着时透明，始终占位，保证牌的起始位置和已有牌位置不会移动）。
# 左右两家牌横着放，相当于牌河整体转了 90°，在屏幕上就是 3 列、每列 7 张。
RIVER_ROWS = 3
RIVER_GRID_ROWS = RIVER_ROWS + 1
RIVER_COLUMNS = 7

# ---- 视觉主题（深绿毛毡麻将桌）----
COLOR_BG = '#1b3a2a'           # 窗口/桌面背景
COLOR_TABLE = '#275440'        # 中央牌桌与明牌区底色
COLOR_RIVER = '#204735'        # 牌河槽底色（略深，形成凹槽感）
COLOR_BORDER = '#0e2419'       # 牌桌/牌河边框
COLOR_HAND_BG = '#122a1c'      # 手牌托盘底色
COLOR_HAND_BORDER = '#4d8266'  # 手牌托盘边框
COLOR_INFO = '#e8f2ec'         # 姓名/信息文字
HL_BG = '#ff6d00'              # 待碰/杠/荣的牌高亮底色（光晕）
HL_COLOR = '#ff6d00'           # 待碰/杠/荣的牌高亮边框
HAND_HOVER_COLOR = '#ffd54f'   # 自家手牌 hover 边框色
BTN_BG = '#33453c'       # 动作按钮底色（统一深灰绿）
BTN_HOVER = '#465c51'    # 动作按钮 hover
BTN_FG = '#e8f2ec'       # 动作按钮文字
BTN_PANEL_H = 36         # 按钮面板固定高度（手牌右上角，避免手牌跳动）


def meld_grid_cell(pos, col, n_cells):
    """把某家副露条（其自身视角的从左到右第 col 格）映射到屏幕 (row, col)。

    副露条按该玩家视角排成一行，所以左右两家在屏幕上就是竖着的一列。
    """
    if pos == 'bottom':      # local right=+x
        return 0, col
    if pos == 'top':         # local right=-x
        return 0, n_cells - 1 - col
    if pos == 'right':       # local right=-y
        return n_cells - 1 - col, 0
    if pos == 'left':        # local right=+y
        return col, 0
    raise ValueError(f'unknown position: {pos}')


def river_grid_cell(pos, idx, n_tiles, cols=RIVER_COLUMNS, min_rows=RIVER_GRID_ROWS):
    """把某家第 idx 张舍牌映射到屏幕上的 (row, col)。

    排列顺序按该玩家自己的视角：先沿其 local right 从左到右排，每排 7 张，
    再沿其 local down 换行；预留的 3+1 排保证起始位置固定、已有牌不移动。
    屏幕坐标系是 x 向右、y 向下。
    """
    r, c = divmod(idx, cols)
    n_rows = max(min_rows, (n_tiles + cols - 1) // cols)
    if pos == 'bottom':      # local right=+x, local down=+y
        return r, c
    if pos == 'top':         # local right=-x, local down=-y
        return n_rows - 1 - r, cols - 1 - c
    if pos == 'right':       # local right=-y, local down=+x
        return cols - 1 - c, r
    if pos == 'left':        # local right=+y, local down=-x
        return c, n_rows - 1 - r
    raise ValueError(f'unknown position: {pos}')

HONOR_IMG = {
    'E': 'ji_e', 'S': 'ji_s', 'W': 'ji_w', 'N': 'ji_n',
    'P': 'no', 'F': 'ji_h', 'C': 'ji_c',
}
BAKAZE_STR = {'E': '东', 'S': '南', 'W': '西', 'N': '北'}
KIND_STR = {'E': '东', 'S': '南', 'W': '西', 'N': '北', 'P': '中', 'F': '发', 'C': '白'}

ACTIONS = [
    ('pon', '碰'), ('daiminkan', '大明杠'), ('kakan', '加杠'), ('ankan', '暗杠'),
    ('tsumo', '自摸'), ('ron', '荣和'), ('pass', '过'),
]
CAN_ACTION = {
    'pon': 'can_pon', 'daiminkan': 'can_daiminkan', 'kakan': 'can_kakan',
    'ankan': 'can_ankan', 'tsumo': 'can_tsumo_agari', 'ron': 'can_ron_agari',
}


def tile_img_name(tile):
    if tile in HONOR_IMG:
        return HONOR_IMG[tile]
    return f"{tile[1]}s{tile[0]}"


class TileImages:
    def __init__(self, root):
        self.root = root
        self._cache = {}
        self._blanks = {}

    def blank(self, width, height):
        key = (width, height)
        if key not in self._blanks:
            self._blanks[key] = tk.PhotoImage(
                master=self.root, width=width, height=height
            )
        return self._blanks[key]

    def _load(self, path, rotation, scale, fallback_path=None):
        if not os.path.exists(path):
            return None
        if Image is not None:
            with Image.open(path) as src:
                im = src.convert('RGBA')
            if scale != 1:
                # 原贴图只有 33x59，用 LANCZOS 放大笔画更平滑清晰；
                # 90 度倍数的旋转仍用精确像素旋转，不引入额外模糊。
                im = im.resize(
                    (
                        max(1, round(im.width * scale)),
                        max(1, round(im.height * scale)),
                    ),
                    Image.LANCZOS,
                )
            if rotation:
                im = im.rotate(rotation, resample=Image.NEAREST, expand=True)
            # 环境里可能没有 PIL.ImageTk；用内存 PNG 数据构造 PhotoImage
            buf = io.BytesIO()
            im.save(buf, format='PNG')
            data = base64.b64encode(buf.getvalue()).decode('ascii')
            return tk.PhotoImage(master=self.root, data=data)
        use_path = path
        if rotation and fallback_path and os.path.exists(fallback_path):
            use_path = fallback_path
        img = tk.PhotoImage(file=use_path, master=self.root)
        zoom = max(1, round(scale))
        if zoom > 1:
            img = img.zoom(zoom, zoom)
        return img

    def get(self, tile, pose=POSE_UPRIGHT, rotation=0, scale=None):
        rotation %= 360
        scale = TILE_SCALE if scale is None else scale
        key = (tile, pose, rotation, round(scale, 4))
        if key not in self._cache:
            name = tile_img_name(tile)
            path = os.path.join(IMAGE_DIR, f"p_{name}_{pose}.gif")
            fallback_path = None
            if rotation:
                # 没有 PIL 时回退到预渲染的旋转贴图（3=右, 5=上, 4=左）
                fallback = {90: 3, 180: 5, 270: 4}
                fallback_path = os.path.join(
                    IMAGE_DIR, f"p_{name}_{fallback.get(rotation, pose)}.gif"
                )
            self._cache[key] = self._load(path, rotation, scale, fallback_path)
        return self._cache[key]

    def get_back(self, rotation=0, scale=None):
        rotation %= 360
        scale = TILE_SCALE if scale is None else scale
        key = ('__back__', rotation, round(scale, 4))
        if key not in self._cache:
            path = os.path.join(IMAGE_DIR, 'p_bk_1.gif')
            fallback_path = None
            if rotation:
                fallback = {90: 3, 180: 5, 270: 4}
                fallback_path = os.path.join(
                    IMAGE_DIR, f"p_bk_{fallback.get(rotation, 1)}.gif"
                )
            self._cache[key] = self._load(path, rotation, scale, fallback_path)
        return self._cache[key]


class HumanGuiEngine:
    engine_type = 'human-gui'
    name = 'human'

    def __init__(self, states_queue, result_queue):
        self.states_queue = states_queue
        self.result_queue = result_queue

    def react_state(self, state):
        self.states_queue.put(state)
        return self.result_queue.get()

    def start_game(self, game_idx):
        pass

    def end_kyoku(self, game_idx):
        pass

    def end_game(self, game_idx, scores):
        pass


class HumanGuiApp:
    def __init__(self, root, states_queue, result_queue, done_event, scores_queue):
        global TILE_SCALE, HAND_TILE_SCALE, CENTER_TILE_SCALE
        self.root = root
        # 按屏幕分辨率自适应缩放牌面：牌桌约 703*scale 见方，
        # 加上上下手牌与按钮区后总高度约 821*scale + 70。
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        scale = min(2.3, (sh * 0.96 - 70) / 821.0, (sw * 0.96 - 220) / 703.0)
        scale = max(0.6, scale)
        TILE_SCALE = HAND_TILE_SCALE = CENTER_TILE_SCALE = scale
        print(f'[gui] screen {sw}x{sh} -> tile scale {scale:.2f}', file=sys.stderr)
        self.images = TileImages(root)
        self.states_queue = states_queue
        self.result_queue = result_queue
        self.done_event = done_event
        self.scores_queue = scores_queue
        self.state = None
        self._closed = False

        root.title('人类 vs Mortal AI')
        root.configure(bg=COLOR_BG)
        root.protocol('WM_DELETE_WINDOW', self.on_close)

        self.top_info = tk.Label(root, text='', font=('TkDefaultFont', 12, 'bold'),
                                 bg=COLOR_BG, fg=COLOR_INFO)

        self.board = tk.Frame(root, bg=COLOR_BG)
        self.board.pack(fill=tk.BOTH, expand=True)
        self.board.grid_rowconfigure(0, weight=0)  # 上家暗手牌
        self.board.grid_rowconfigure(1, weight=1)  # 牌桌 + 左右暗手牌
        self.board.grid_rowconfigure(2, weight=0)  # 底部操作区
        self.board.grid_columnconfigure(0, weight=1)
        self.board.grid_columnconfigure(1, weight=0)
        self.board.grid_columnconfigure(2, weight=1)

        # 中央牌桌：四家牌河紧贴中央正方形，四个起始点对齐正方形四个顶点
        ref_img = self.images.get('1m', POSE_UPRIGHT, 0)
        self.tile_w, self.tile_h = ref_img.width(), ref_img.height()
        self.center_side = RIVER_COLUMNS * self.tile_w
        self.table = tk.Frame(self.board, bg=COLOR_TABLE)
        self.table.grid(row=1, column=1)

        # 其他三家暗手牌占位 + 各自副露区域放在同一行
        self.top_area = tk.Frame(self.board, bg=COLOR_BG)
        self.top_area.grid(row=0, column=0, columnspan=3, pady=(4, 0))
        self.top_hand = tk.Frame(self.top_area, bg=COLOR_BG)
        self.top_hand.grid(row=0, column=0)

        self.left_side = tk.Frame(self.board, bg=COLOR_BG)
        self.right_side = tk.Frame(self.board, bg=COLOR_BG)
        self.left_side.grid(row=1, column=0, sticky='w', padx=8)
        self.right_side.grid(row=1, column=2, sticky='e', padx=8)
        self.left_col = tk.Frame(self.left_side, bg=COLOR_BG)
        self.right_col = tk.Frame(self.right_side, bg=COLOR_BG)
        self.left_hand = tk.Frame(self.left_col, bg=COLOR_BG)
        self.right_hand = tk.Frame(self.right_col, bg=COLOR_BG)

        self.top_frame = self._player_frame(self.table, 'top', 0, info_parent=self.board)
        self.left_frame = self._player_frame(self.table, 'left', 1, info_parent=self.left_side)
        self.center = self._center_frame(self.table)
        self.right_frame = self._player_frame(self.table, 'right', 2, info_parent=self.right_side)
        self.bottom_frame = self._player_frame(self.table, 'bottom', 3, info_parent=self.board)
        self.action = self._action_frame(self.board)

        # 左右两家的信息靠各自外侧，下面显示各自的暗手牌
        self.left_frame['info'].pack(anchor='w')
        self.left_col.pack(anchor='w')
        self.right_frame['info'].pack(anchor='e')
        self.right_col.pack(anchor='e')
        # 上下两家的姓名移到画面角落，腾出中间区域
        self.top_frame['info'].grid(row=0, column=0, sticky='w', padx=8)
        self.bottom_frame['info'].grid(row=2, column=2, sticky='e', padx=8)
        self.left_hand.grid(row=1, column=0)
        self.right_hand.grid(row=0, column=0)

        # 预创建三家暗手牌的牌背 label（每家最多 13 张），render 时只切换显示，避免闪烁
        self.concealed_hands = {}
        for pos in ('top', 'left', 'right'):
            hand_f = getattr(self, pos + '_hand')
            rotation = SEAT_ROTATION[pos]
            back = self.images.get_back(rotation, scale=TILE_SCALE)
            labs = []
            for i in range(13):
                lab = tk.Label(hand_f, bd=0, highlightthickness=0, padx=0, pady=0,
                               bg=COLOR_BG)
                lab.config(image=back)
                lab.image = back
                if pos == 'top':
                    lab.grid(row=0, column=i)
                else:
                    lab.grid(row=i, column=0)
                labs.append(lab)
            self.concealed_hands[pos] = labs

        # 副露区域与各自手牌对齐同一行（按各自视角放在手牌左侧）
        self.corner_of_seat = {0: 'bl', 1: 'br', 2: 'tr', 3: 'tl'}
        self.corners = {}
        for key in ('tl', 'tr', 'bl', 'br'):
            if key == self.corner_of_seat[0]:          # 下家：手牌左边
                corner = self._corner_frame(self.action['play_row'])
                corner['frame'].grid(row=0, column=0, padx=(0, 10), sticky='s')
            elif key == self.corner_of_seat[2]:        # 上家：手牌右边（其视角左侧）
                corner = self._corner_frame(self.top_area)
                corner['frame'].grid(row=0, column=1, padx=(10, 0))
            elif key == self.corner_of_seat[3]:        # 左家：手牌上方（其视角左侧）
                corner = self._corner_frame(self.left_col)
                corner['frame'].grid(row=0, column=0, pady=(0, 4))
            else:                                      # 右家：手牌下方（其视角左侧）
                corner = self._corner_frame(self.right_col)
                corner['frame'].grid(row=1, column=0, pady=(4, 0))
            self.corners[key] = corner

        # 四家牌河分别紧贴中央正方形的四条边，起始点落在四个顶点
        self.top_frame['frame'].grid(row=0, column=1, sticky='se')
        self.left_frame['frame'].grid(row=1, column=0, sticky='ne')
        self.center['frame'].grid(row=1, column=1)
        self.right_frame['frame'].grid(row=1, column=2, sticky='sw')
        self.bottom_frame['frame'].grid(row=2, column=1, sticky='nw')
        self.action['frame'].grid(row=2, column=0, columnspan=3, sticky='s')

        self.result_label = tk.Label(root, text='', font=('TkDefaultFont', 11, 'bold'),
                                     bg=COLOR_BG, fg=COLOR_INFO)

        self.waiting_action = False
        self.root.after(30, self.poll)
        self.root.after(200, self.check_done)

    # ---------- widget construction ----------

    def _river_border(self, river, position):
        """给该家 3x7 可见牌河区域画一圈 2px 边界（不参与布局）。"""
        tw, th = self.tile_w, self.tile_h
        if position == 'top':
            x0, y0, x1, y1 = 0, th, RIVER_COLUMNS * tw, RIVER_GRID_ROWS * th
        elif position == 'bottom':
            x0, y0, x1, y1 = 0, 0, RIVER_COLUMNS * tw, RIVER_ROWS * th
        elif position == 'left':
            x0, y0, x1, y1 = th, 0, RIVER_GRID_ROWS * th, RIVER_COLUMNS * tw
        else:  # right
            x0, y0, x1, y1 = 0, 0, RIVER_ROWS * th, RIVER_COLUMNS * tw
        t = 2
        color = COLOR_BORDER
        strips = [
            tk.Frame(river, bg=color),
            tk.Frame(river, bg=color),
            tk.Frame(river, bg=color),
            tk.Frame(river, bg=color),
        ]
        strips[0].place(x=x0, y=y0, width=x1 - x0, height=t)
        strips[1].place(x=x0, y=y1 - t, width=x1 - x0, height=t)
        strips[2].place(x=x0, y=y0, width=t, height=y1 - y0)
        strips[3].place(x=x1 - t, y=y0, width=t, height=y1 - y0)
        return strips

    def _player_frame(self, parent, position, _idx, info_parent=None):
        f = tk.Frame(parent, bd=0, highlightthickness=0, bg=COLOR_TABLE)
        side = position in ('left', 'right')
        info = tk.Frame(info_parent if info_parent is not None else f, bg=COLOR_BG)
        if side:
            name = tk.Label(info, text='', font=('TkDefaultFont', 8, 'bold'),
                            bg=COLOR_BG, fg=COLOR_INFO)
            name.pack(side=tk.LEFT, padx=2)
        else:
            name = tk.Label(info, text='', font=('TkDefaultFont', 10, 'bold'),
                            bg=COLOR_BG, fg=COLOR_INFO)
            name.pack(side=tk.LEFT, padx=4)
        river = tk.Frame(f, bg=COLOR_RIVER)
        # 姓名信息都放在外侧独立位置，wrapper 只含牌河，保证牌河边缘对齐
        river.pack()
        border = self._river_border(river, position)
        # 预先创建 4x7 个牌 label，render 时只更新 image/高亮，避免每回合销毁重建导致闪烁
        rotation = SEAT_ROTATION[position]
        ref_img = self.images.get('1m', POSE_UPRIGHT, rotation)
        blank = self.images.blank(ref_img.width(), ref_img.height())
        tiles = []
        for idx in range(RIVER_GRID_ROWS * RIVER_COLUMNS):
            lab = tk.Label(river, bd=0, highlightthickness=0, padx=0, pady=0,
                           bg=COLOR_RIVER)
            lab.config(image=blank)
            lab.image = blank
            row, col = river_grid_cell(position, idx, 0)
            lab.grid(row=row, column=col)
            tiles.append(lab)
        return {'frame': f, 'info': info, 'name': name,
                'river_frame': river, 'river_border': border,
                'river_tiles': tiles, 'river_blank': blank}

    def _corner_frame(self, parent):
        f = tk.Frame(parent, bd=0, relief=tk.FLAT, bg=COLOR_BG, padx=4, pady=4)
        melds = tk.Frame(f, bg=COLOR_BG)
        melds.pack(anchor='w')
        return {'frame': f, 'melds': melds}

    def _center_frame(self, parent):
        # 中央正方形只保留尺寸，用于定位四家牌河的起始点；平时不显示任何内容
        f = tk.Frame(parent, width=self.center_side, height=self.center_side,
                     bd=0, highlightthickness=0, bg=COLOR_TABLE)
        f.grid_propagate(False)
        f.pack_propagate(False)
        s = self.center_side
        t = 2
        color = COLOR_BORDER
        for x, y, w, h in (
            (0, 0, s, t), (0, s - t, s, t),
            (0, 0, t, s), (s - t, 0, t, s),
        ):
            tk.Frame(f, bg=color).place(x=x, y=y, width=w, height=h)
        last_tile = tk.Label(f, bd=0, highlightthickness=0, bg=COLOR_TABLE)
        last_tile.place(relx=0.5, rely=0.5, anchor='center')
        return {'frame': f, 'last_discard': last_tile}

    def _action_frame(self, parent):
        f = tk.Frame(parent, padx=6, pady=0, bg=COLOR_BG)
        play_row = tk.Frame(f, bg=COLOR_BG)
        play_row.pack()
        # 手牌与其右上角的动作按钮放在同一包裹容器里；按钮面板固定高度，
        # 保证无动作时手牌位置不跳动。
        hand_wrap = tk.Frame(play_row, bg=COLOR_BG)
        hand_wrap.grid(row=0, column=1)
        btn_panel = tk.Frame(hand_wrap, bg=COLOR_BG)
        btn_panel.pack(anchor='e', pady=(0, 5))
        # 固定高度占位，无动作按钮时保持手牌位置不跳动；按钮宽度自适应
        tk.Frame(btn_panel, bg=COLOR_BG, width=1, height=BTN_PANEL_H).pack(side='left')
        hand = tk.Frame(hand_wrap, bd=0, relief=tk.FLAT, padx=8, pady=6,
                        bg=COLOR_HAND_BG,
                        highlightthickness=2, highlightbackground=COLOR_HAND_BORDER)
        hand.pack()
        # 预创建手牌 slot（13 张牌 + 1 个间隔 + 1 张摸牌），render 时只更新内容
        hand_slots = []
        for i in range(15):
            if i == 13:
                lab = tk.Label(hand, text='   ', bg=COLOR_HAND_BG)
            else:
                lab = tk.Label(hand, cursor='hand2', bg=COLOR_HAND_BG,
                               highlightthickness=3,
                               highlightbackground=COLOR_HAND_BG,
                               highlightcolor=COLOR_HAND_BG)
            lab.grid(row=0, column=i)
            hand_slots.append(lab)
        buttons = {}
        for action, text in ACTIONS:
            b = tk.Button(btn_panel, text=text, padx=8, pady=3,
                          font=('TkDefaultFont', 12, 'bold'),
                          relief=tk.FLAT, bd=0, width=6,
                          bg=BTN_BG, fg=BTN_FG,
                          activebackground=BTN_HOVER, activeforeground=BTN_FG,
                          cursor='hand2',
                          command=lambda a=action: self.on_button(a))
            b.bind('<Enter>', lambda e, b=b: self._btn_hover(b, True))
            b.bind('<Leave>', lambda e, b=b: self._btn_hover(b, False))
            buttons[action] = b
        return {'frame': f, 'play_row': play_row, 'hand_frame': hand,
                'btn_panel': btn_panel, 'hand': [], 'buttons': buttons,
                'hand_slots': hand_slots}

    # ---------- event handling ----------

    def poll(self):
        try:
            while True:
                state = self.states_queue.get_nowait()
                self.state = state
                self.waiting_action = True
                print(f"[gui] render# tehai={state['tehai']} last_tsumo={state['last_self_tsumo']} "
                      f"cans_discard={state['cans']['can_discard']} cans_pon={state['cans']['can_pon']}",
                      file=sys.stderr)
                try:
                    self.render(state)
                except Exception as ex:
                    print(f'[gui] render 异常: {ex}', file=sys.stderr)
                    import traceback
                    traceback.print_exc(file=sys.stderr)
        except queue.Empty:
            pass
        self.root.after(30, self.poll)

    def check_done(self):
        if self._closed:
            return
        if self.done_event.is_set():
            print('[gui] 游戏线程已结束', file=sys.stderr)
            on_done = getattr(self, 'on_game_done', None)
            if on_done is not None:
                on_done()
            else:
                scores = None
                try:
                    scores = self.scores_queue.get_nowait()
                except queue.Empty:
                    pass
                if isinstance(scores, Exception):
                    self.result_label.config(text=f'游戏出错: {scores}')
                    self.result_label.pack()
                elif scores is not None:
                    self.show_result(scores)
                    self._disable_all()
        self.root.after(200, self.check_done)

    def reset_for_new_game(self):
        self.root.title('人类 vs Mortal AI')
        self.result_label.config(text='', font=('TkDefaultFont', 11, 'bold'), fg=COLOR_INFO)
        for lab in self.action['hand_slots']:
            lab.grid_remove()
        self.action['hand'] = []
        for pos in ('top', 'left', 'right', 'bottom'):
            frame = getattr(self, pos + '_frame')
            blank = frame['river_blank']
            for lab in frame['river_tiles']:
                lab.config(image=blank, highlightthickness=0, bg=COLOR_RIVER)
                lab.image = blank
        for pos in ('top', 'left', 'right'):
            for lab in self.concealed_hands[pos]:
                lab.grid_remove()
        for corner in self.corners.values():
            for child in corner['melds'].winfo_children():
                child.destroy()
        for b in self.action['buttons'].values():
            b.pack_forget()
        self.center['last_discard'].config(image='')
        self.center['last_discard'].image = None
        self.waiting_action = False
        self.state = None

    def _disable_all(self):
        for pos in ('top', 'left', 'right', 'bottom'):
            frame = getattr(self, pos + '_frame')
            for lab in frame['river_frame'].winfo_children():
                pass
        for lab in self.action['hand_frame'].winfo_children():
            lab.unbind('<Button-1>')
        for b in self.action['buttons'].values():
            b.pack_forget()

    def _btn_hover(self, btn, entering):
        btn.config(bg=BTN_HOVER if entering else BTN_BG)

    def on_button(self, action):
        if self.waiting_action:
            self.waiting_action = False
            try:
                self.result_queue.put_nowait(action)
                print(f'[gui] 已执行: {action}', file=sys.stderr)
            except queue.Full:
                self.waiting_action = True
                print(f'[gui] 点击 {action} 但队列满(忽略)', file=sys.stderr)
        else:
            print(f'[gui] 点击 {action} 但非等待动作(忽略)', file=sys.stderr)

    def on_tile_discard(self, tile):
        can_discard = self.state is not None and self.state['cans'].get('can_discard', False)
        in_hand = self.state is not None and tile in self.state['tehai']
        if self.waiting_action and can_discard and in_hand:
            self.waiting_action = False
            try:
                self.result_queue.put_nowait(tile)
                print(f'[gui] 已执行: 弃 {tile}', file=sys.stderr)
            except queue.Full:
                self.waiting_action = True
                print(f'[gui] 弃 {tile} 但队列满(忽略)', file=sys.stderr)
        else:
            print(f'[gui] 双击 {tile} 被忽略:can_discard={can_discard} in_hand={in_hand}', file=sys.stderr)

    def _hand_hover(self, lab, tile, entering):
        """自家手牌切牌时的 hover 动效：可弃牌时，悬停的牌边框变亮。

        边框厚度在创建时固定，这里只切换颜色，避免改变尺寸引起整行抖动。
        """
        if self.state is None or not self.state['cans'].get('can_discard', False):
            return
        color = HAND_HOVER_COLOR if entering else COLOR_HAND_BG
        lab.config(highlightbackground=color, highlightcolor=color)

    def on_close(self):
        self._closed = True
        # unblock a pending react_state if the game is still running
        try:
            self.result_queue.put_nowait('__QUIT__')
        except queue.Full:
            pass
        self.root.destroy()

    # ---------- rendering ----------

    def render(self, state):
        self.state = state
        player_id = state['player_id']
        seats = {
            'bottom': player_id,
            'right': (player_id + 1) % 4,
            'top': (player_id + 2) % 4,
            'left': (player_id + 3) % 4,
        }
        names = ['你', 'Mortal', 'Mortal', 'Mortal']
        cans = state['cans']
        # 需要对他家打出的牌做决定（碰/大明杠/吃/荣和）时，高亮他家牌河里
        # 最后打出的那张牌，而不是复制到中央显示。
        call_decision = any(cans.get(k) for k in (
            'can_pon', 'can_daiminkan', 'can_chi_low', 'can_chi_mid', 'can_chi_high',
            'can_ron_agari',
        ))
        highlight_seat = cans.get('target_actor') if call_decision else None
        for pos, seat in seats.items():
            frame = getattr(self, pos + '_frame')
            frame['name'].config(text=names[seat])
            kawa = state['kawa'][seat]
            rotation = SEAT_ROTATION[pos]
            border = frame['river_border']
            n_tiles = len(kawa)
            tiles = frame['river_tiles']
            blank = frame['river_blank']
            # 复用预创建的 label，只更新 image 与高亮，避免每回合销毁重建导致闪烁
            for idx, lab in enumerate(tiles):
                highlight = seat == highlight_seat and idx == n_tiles - 1
                if idx < n_tiles:
                    # 各家的舍牌按各自的视角旋转：上下两家竖牌，左右两家横牌
                    img = self.images.get(kawa[idx], POSE_UPRIGHT, rotation)
                else:
                    img = blank
                if highlight:
                    lab.config(highlightthickness=8,
                               highlightbackground=HL_COLOR,
                               highlightcolor=HL_COLOR, bg=HL_BG)
                else:
                    lab.config(highlightthickness=0, bg=COLOR_RIVER)
                lab.config(image=img)
                lab.image = img
            for b in border:
                b.lift()

        # 其他三家暗手牌：只按手牌数量显示牌背占位（复用预创建的 label）
        hand_counts = state.get('hand_counts')
        for pos in ('top', 'left', 'right'):
            seat = seats[pos]
            if hand_counts is not None:
                count = int(hand_counts[seat])
            else:
                count = max(0, 13 - 3 * len(state['fuuro'][seat]))
            for i, lab in enumerate(self.concealed_hands[pos]):
                if i < count:
                    lab.grid()
                else:
                    lab.grid_remove()

        # 副露:每家显示在其右手边的角落，牌的方向和排列都按各家自己的视角
        pos_of_seat = {seat: pos for pos, seat in seats.items()}
        fuuro_from = state.get('fuuro_from', [[] for _ in range(4)])
        for seat in range(4):
            pos = pos_of_seat[seat]
            rotation = SEAT_ROTATION[pos]
            corner_key = self.corner_of_seat[seat]
            corner = self.corners[corner_key]
            # 销毁并重建副露容器：tkinter 的 grid 列宽在 destroy 子组件后仍会残留，
            # 若不重建，副露多的一局之后手牌会被永久挤向右侧。
            corner['melds'].destroy()
            melds_f = tk.Frame(corner['frame'], bg=COLOR_BG)
            melds_f.pack(anchor='w' if corner_key in ('tl', 'bl') else 'e')
            corner['melds'] = melds_f
            # 先按该玩家自身视角从左到右生成副露条目（None 表示两组副露之间的间隔）
            cells = []
            melds = state['fuuro'][seat]
            for mi, mel in enumerate(melds):
                from_actor = fuuro_from[seat][mi] if mi < len(fuuro_from[seat]) else None
                laid_pos = None
                # 只有大明杠用横置的牌标出放杠方；碰、加杠所有牌都正放
                if from_actor is not None and len(mel) == 4:
                    direction = (from_actor - seat) % 4
                    laid_pos = {1: 3, 2: 1, 3: 0}.get(direction)
                for ti, t in enumerate(mel):
                    pose = POSE_LAID if ti == laid_pos else POSE_UPRIGHT
                    cells.append((t, pose))
                if mi < len(melds) - 1:
                    cells.append(None)
            n_cells = len(cells)
            for cursor, cell in enumerate(cells):
                row, col = meld_grid_cell(pos, cursor, n_cells)
                if cell is None:
                    tk.Label(melds_f, text=' ', bg=COLOR_BG).grid(row=row, column=col)
                    continue
                t, pose = cell
                img = self.images.get(t, pose, rotation)
                lab = tk.Label(melds_f, bg=COLOR_BG)
                lab.config(image=img)
                lab.image = img
                lab.grid(row=row, column=col)

        action = self.action
        tehai = state['tehai']
        drawn = state['last_self_tsumo']
        discardable = cans.get('can_discard', False)
        hand_slots = action['hand_slots']
        action['hand'] = []
        others = list(tehai)
        # 只在"摸牌后待打牌"时把刚摸的牌单独放到最右边；响应他家打牌
        # （碰/杠/荣和）时手牌保持整理好的顺序，不拆分。
        split_drawn = discardable and drawn is not None and drawn in others
        if split_drawn:
            others.remove(drawn)
        cursor = 'hand2' if discardable else 'arrow'
        # 复用预创建的手牌 slot：先全部隐藏，再按需显示，避免手牌变少时残留旧牌
        for lab in hand_slots:
            lab.grid_remove()
        for i, tile in enumerate(others):
            lab = hand_slots[i]
            img = self.images.get(tile, scale=HAND_TILE_SCALE)
            lab.config(image=img, cursor=cursor,
                       highlightbackground=COLOR_HAND_BG,
                       highlightcolor=COLOR_HAND_BG)
            lab.image = img
            lab.unbind('<Button-1>')
            lab.unbind('<Enter>')
            lab.unbind('<Leave>')
            lab.bind('<Button-1>', lambda e, t=tile: self.on_tile_discard(t))
            lab.bind('<Enter>', lambda e, l=lab, t=tile: self._hand_hover(l, t, True))
            lab.bind('<Leave>', lambda e, l=lab, t=tile: self._hand_hover(l, t, False))
            lab.grid()
            action['hand'].append(lab)
        spacer_slot = hand_slots[13]
        drawn_slot = hand_slots[14]
        if split_drawn:
            spacer_slot.grid()
            lab = drawn_slot
            img = self.images.get(drawn, scale=HAND_TILE_SCALE)
            lab.config(image=img, cursor=cursor,
                       highlightbackground=COLOR_HAND_BG,
                       highlightcolor=COLOR_HAND_BG)
            lab.image = img
            lab.unbind('<Button-1>')
            lab.unbind('<Enter>')
            lab.unbind('<Leave>')
            lab.bind('<Button-1>', lambda e, t=drawn: self.on_tile_discard(drawn))
            lab.bind('<Enter>', lambda e, l=lab, t=drawn: self._hand_hover(l, t, True))
            lab.bind('<Leave>', lambda e, l=lab, t=drawn: self._hand_hover(l, t, False))
            lab.grid()
            action['hand'].append(lab)
        else:
            spacer_slot.grid_remove()
            drawn_slot.grid_remove()

        # 动作按钮按需显示在手牌右上角，无可用动作时全部隐藏
        for b in action['buttons'].values():
            b.pack_forget()
        for action_key, key in CAN_ACTION.items():
            if cans.get(key):
                action['buttons'][action_key].pack(side='left', padx=3)
        can_pass = (cans.get('can_pon') or cans.get('can_daiminkan')
                    or cans.get('can_ron_agari'))
        if can_pass:
            action['buttons']['pass'].pack(side='left', padx=3)

    def show_result(self, scores):
        self.root.title('游戏结束')
        lines = ['===== 游戏结束 · 结果(净分差 = 终局分 - 25000) =====']
        total = 0
        for i, s in enumerate(scores, 1):
            total += s[0]
            lines.append(f"半庄{i}: 你(东家) {s[0]:+d} | Mortal {s[1]:+d} / {s[2]:+d} / {s[3]:+d}")
        lines.append(f"你的总净分: {total:+d}")
        s = scores[0]
        winner = max(range(4), key=lambda k: s[k])
        if s[winner] > 0:
            lines.append(('你 和牌结束!' if winner == 0 else f'Mortal(座{winner}) 和牌结束'))
        else:
            lines.append('流局')
        lines.append('(游戏已结束,可关闭窗口)')
        self.result_label.config(text='\n'.join(lines),
                                 font=('TkDefaultFont', 13, 'bold'), fg='#ffb347')
        self.result_label.pack()


def run_gui(engine, log_dir, seed_start, state_file):
    """Run games with a tkinter GUI. After each game a dialog asks to continue
    or exit. Returns the list of per-game net score deltas after the window
    is closed."""
    from libriichi.arena import OneVsThree
    from tkinter import messagebox

    states_queue = queue.Queue()
    result_queue = queue.Queue(maxsize=1)
    done_event = threading.Event()
    scores_queue = queue.Queue()
    human = HumanGuiEngine(states_queue, result_queue)

    root = tk.Tk()
    app = HumanGuiApp(root, states_queue, result_queue, done_event, scores_queue)
    root.attributes('-fullscreen', True)

    all_scores = []
    running = {'flag': False}
    seed = list(seed_start)

    def start_game():
        if running['flag']:
            return
        running['flag'] = True
        done_event.clear()
        try:
            scores_queue.get_nowait()
        except queue.Empty:
            pass

        def game_thread():
            try:
                env = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
                sc = env.human_gui_vs_py(
                    human=human, engine=engine,
                    seed_start=tuple(seed), seed_count=1,
                )
                scores_queue.put(sc)
                print(f'[gui] 游戏完成, scores={sc}', file=sys.stderr)
            except Exception as ex:
                print(f'[gui] 游戏线程异常: {ex}', file=sys.stderr)
                import traceback
                traceback.print_exc(file=sys.stderr)
                scores_queue.put(ex)
            finally:
                done_event.set()

        threading.Thread(target=game_thread, daemon=True).start()

    def on_game_done():
        running['flag'] = False
        try:
            sc = scores_queue.get_nowait()
        except queue.Empty:
            root.after(200, on_game_done)
            return
        if isinstance(sc, Exception):
            messagebox.showerror('游戏出错', str(sc))
            app._closed = True
            root.destroy()
            return
        all_scores.append(sc[0])
        s = sc[0]
        winner = max(range(4), key=lambda k: s[k])
        text = (f'本局结果(净分差):\n'
                f'你(东家) {s[0]:+d} | Mortal {s[1]:+d} / {s[2]:+d} / {s[3]:+d}\n')
        if s[winner] > 0:
            text += '你 和牌!' if winner == 0 else f'Mortal(座{winner}) 和牌'
        else:
            text += '流局'
        text += f'\n累计 {len(all_scores)} 局,你总净分 {sum(g[0] for g in all_scores):+d}'
        again = messagebox.askyesno('游戏结束', text + '\n\n继续下一局?')
        if again:
            seed[0] += 1
            app.reset_for_new_game()
            start_game()
        else:
            app._closed = True
            root.destroy()

    app.on_game_done = on_game_done
    root.after(100, start_game)
    root.mainloop()
    return all_scores if all_scores else None
