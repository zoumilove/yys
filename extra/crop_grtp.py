# -*- coding: utf-8 -*-
"""从 yys/grtp/ 原图裁剪个人突破模板到 yys/png/，并合并写入 yys/templates.json。
运行方式：python extra/crop_grtp.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SRC_DIR = os.path.join(ROOT, 'yys', 'grtp')
PNG_DIR = os.path.join(ROOT, 'yys', 'png')
CFG_PATH = os.path.join(ROOT, 'yys', 'templates.json')

# 模板名 -> (源截图文件名, (x1, y1, x2, y2), threshold, roi[x, y, w, h])
SPECS = {
    # 右侧“个人”激活标签（个人突破画面 1.000 / 寮突及战斗画面 <0.50）
    'gr_tab_geren': (
        'screenshot_20261211_012214.png', (1064, 220, 1120, 320), 0.85, [1055, 210, 75, 120],
    ),
    # 已击破结界卡片右上角“破”印章（已破卡 0.826~1.000 / 未破卡 <=0.249）
    'gr_broken': (
        'screenshot_20261211_012214.png', (946, 152, 994, 198), 0.72, [120, 120, 895, 370],
    ),
    # 战败结算页右下角“再次挑战”图标与文字（失败页 0.989~1.000 / 非失败页 <0.50）
    'gr_zaici_tz': (
        'screenshot_20261211_012619.png', (710, 400, 825, 520), 0.84, [690, 385, 155, 150],
    ),
    # 点击再次挑战后弹出的“是否再次挑战？”标题文字（弹窗 1.000 / 退战弹窗及其他画面 <0.50）
    'gr_retry_popup': (
        'screenshot_20261211_012625.png', (470, 230, 660, 270), 0.85, [430, 215, 280, 70],
    ),
}


def read_bgr(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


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

    with open(CFG_PATH, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f'\nWrote {CFG_PATH} ({len(cfg)} entries)')


if __name__ == '__main__':
    main()
