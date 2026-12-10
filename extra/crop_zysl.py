# -*- coding: utf-8 -*-
"""从 yys/zysl/ 原图裁剪罪狱试炼模板到 yys/png/，并合并写入 yys/templates.json。
运行方式：python extra/crop_zysl.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SRC_DIR = os.path.join(ROOT, 'yys', 'zysl')
PNG_DIR = os.path.join(ROOT, 'yys', 'png')
CFG_PATH = os.path.join(ROOT, 'yys', 'templates.json')

# 模板名 -> (源截图文件名, (x1, y1, x2, y2), threshold, roi[x, y, w, h])
SPECS = {
    # 活动主界面左下角「罪狱试炼」四字紧凑入口（避开动态蓝焰，跨帧实测 0.951，负样本 <= 0.18）
    'zy_entry_main': (
        'screenshot_20261211_011835.png', (185, 355, 222, 480), 0.84, [165, 335, 85, 170],
    ),
    # 罪狱试炼主界面右下角菱形「挑战」核心区域（跨帧 1.000，负样本 <= 0.29）
    'zy_tiaozhan': (
        'screenshot_20261211_011839.png', (998, 518, 1094, 582), 0.85, [965, 485, 160, 130],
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
