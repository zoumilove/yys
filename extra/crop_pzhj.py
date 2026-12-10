# -*- coding: utf-8 -*-
"""从 yys/pzhj/ 原图裁剪牌中幻境模板到 yys/png/，并合并写入 yys/templates.json。
运行方式：python extra/crop_pzhj.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SRC_DIR = os.path.join(ROOT, 'yys', 'pzhj')
PNG_DIR = os.path.join(ROOT, 'yys', 'png')
CFG_PATH = os.path.join(ROOT, 'yys', 'templates.json')

# 模板名 -> (源截图文件名, (x1, y1, x2, y2), threshold, roi[x, y, w, h])
SPECS = {
    # 庭院右侧「版本活动」圆形入口
    'pz_entry_tingyuan': (
        'screenshot_20261211_005553.png', (1032, 314, 1118, 402), 0.84, [1015, 295, 120, 125],
    ),
    # 活动主界面左侧「牌中幻境 探索」文字入口
    'pz_entry_main': (
        'screenshot_20261211_005617.png', (220, 170, 290, 326), 0.84, [190, 145, 130, 210],
    ),
    # 牌中幻境棋盘左上角「探索 牌中幻境」标志（配合亮度 >=85 区分无遮罩棋盘）
    'pz_board_badge': (
        'screenshot_20261211_005636.png', (26, 100, 165, 130), 0.85, [15, 90, 165, 50],
    ),
    # 新手引导气泡底部「—点击任意位置继续—」
    'pz_guide_continue': (
        'screenshot_20261211_005631.png', (748, 428, 902, 454), 0.84, [580, 330, 485, 140],
    ),
    # 战斗事件右下角「挑战 x1」按钮核心文字区（跨怪物 1.000）
    'pz_battle_tiaozhan': (
        'screenshot_20261211_005721.png', (995, 488, 1087, 560), 0.85, [970, 465, 145, 120],
    ),
    # 宝箱/通关「获得奖励」横幅标题（跨奖励弹窗 0.993~0.995）
    'pz_reward_popup': (
        'screenshot_20261211_005704.png', (455, 185, 680, 245), 0.85, [425, 165, 285, 100],
    ),
    # 「是否前往下一层?」确认弹窗标题（1.000，命中后点击右侧黄色「确定」(669, 389)）
    'pz_next_confirm': (
        'screenshot_20261211_005658.png', (460, 260, 665, 305), 0.86, [420, 240, 290, 85],
    ),
    # 棋盘金色宝箱图标（全盘扫描）
    'pz_chest': (
        'screenshot_20261211_005917.png', (396, 446, 460, 496), 0.78, [60, 170, 1040, 370],
    ),
    # 棋盘「下一层」传送门白底文字标签（全盘扫描）
    'pz_portal': (
        'screenshot_20261211_010216.png', (292, 231, 360, 259), 0.78, [60, 170, 1040, 370],
    ),
}

# 右上角门票数字 0..9 字模来源：(源截图, (x, y, w, h))，居中贴入 12x17 单元格拼成 120x17 拼条
DIGIT_CELL_W = 12
DIGIT_CELL_H = 17
DIGIT_SPECS = {
    '0': ('screenshot_20261211_005807.png', (1072, 20, 10, 15)),
    '1': ('screenshot_20261211_005743.png', (1077, 20, 4, 15)),
    '2': ('screenshot_20261211_005636.png', (1072, 20, 9, 15)),
    '3': ('screenshot_20261211_005825.png', (1060, 20, 9, 15)),
    '4': ('screenshot_20261211_005636.png', (1060, 20, 9, 15)),
    '5': ('screenshot_20261211_005935.png', (1072, 20, 9, 15)),
    '6': ('screenshot_20261211_005917.png', (1073, 20, 10, 15)),
    '7': ('screenshot_20261211_005904.png', (1073, 20, 8, 15)),
    '8': ('screenshot_20261211_005848.png', (1073, 20, 9, 15)),
    '9': ('screenshot_20261211_005825.png', (1072, 20, 10, 15)),
}


def read_bgr(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def build_digit_strip():
    strip = np.zeros((DIGIT_CELL_H, DIGIT_CELL_W * 10), dtype=np.uint8)
    for idx, ch in enumerate('0123456789'):
        src_file, (x, y, w, h) = DIGIT_SPECS[ch]
        img = read_bgr(os.path.join(SRC_DIR, src_file))
        if img is None:
            raise FileNotFoundError(f'无法读取原图: {src_file}')
        gray = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        ox = idx * DIGIT_CELL_W + (DIGIT_CELL_W - w) // 2
        oy = (DIGIT_CELL_H - h) // 2
        strip[oy:oy + h, ox:ox + w] = gray
    return strip


def main():
    os.makedirs(PNG_DIR, exist_ok=True)
    cfg = {}
    if os.path.isfile(CFG_PATH):
        try:
            with open(CFG_PATH, encoding='utf-8') as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    cfg = loaded
        except (OSError, ValueError):
            cfg = {}

    for name, (src_file, (x1, y1, x2, y2), thr, roi) in SPECS.items():
        src_path = os.path.join(SRC_DIR, src_file)
        img = read_bgr(src_path)
        if img is None:
            raise FileNotFoundError(f'无法读取原图: {src_path}')
        crop = img[y1:y2, x1:x2]
        out_path = os.path.join(PNG_DIR, f'{name}.png')
        ok, buf = cv2.imencode('.png', crop)
        if not ok:
            raise RuntimeError(f'编码失败: {out_path}')
        buf.tofile(out_path)
        cfg[name] = {'threshold': thr, 'roi': roi}
        print(f'Saved {name}.png ({crop.shape[1]}x{crop.shape[0]}) thr={thr} roi={roi}')

    # 生成 0..9 门票数字字模拼条
    strip = build_digit_strip()
    strip_path = os.path.join(PNG_DIR, 'pz_digits.png')
    ok, buf = cv2.imencode('.png', strip)
    if not ok:
        raise RuntimeError(f'编码失败: {strip_path}')
    buf.tofile(strip_path)
    cfg['pz_digits'] = {'threshold': 0.85, 'roi': [1030, 18, 65, 24]}
    print(f'Saved pz_digits.png ({strip.shape[1]}x{strip.shape[0]})')

    with open(CFG_PATH, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f'\nWrote {CFG_PATH} ({len(cfg)} entries)')


if __name__ == '__main__':
    main()
