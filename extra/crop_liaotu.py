# -*- coding: utf-8 -*-
"""从 yys/ltppng/ 原图裁剪寮突破模板到 yys/png/，并合并写入 yys/templates.json。
运行方式：python extra/crop_liaotu.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SRC_DIR = os.path.join(ROOT, 'yys', 'ltppng')
PNG_DIR = os.path.join(ROOT, 'yys', 'png')
CFG_PATH = os.path.join(ROOT, 'yys', 'templates.json')

# 模板名 -> (源截图文件名, (x1, y1, x2, y2), threshold, roi[x, y, w, h])
SPECS = {
    # 右侧“阴阳寮”激活标签（不受顶部跑马灯公告及弹窗暗色遮罩影响：寮突画面 1.000 / 非寮突 <=0.098）
    'lt_tab_liao': (
        'screenshot_20261207_234230.png', (1064, 328, 1120, 434), 0.85, [1055, 315, 75, 130],
    ),
    # 结界详情弹窗右侧“进攻”纯文字区域（去外框避免误匹配左侧“组队”：进攻 0.973~1.000 / 组队 0.419 / 非弹窗 <=0.410）
    'lt_jg': (
        'screenshot_20261207_234249.png', (550, 322, 626, 358), 0.82, [240, 100, 840, 530],
    ),
    # 单枚银星勋章（有勋章槽位：0.887~1.000 / 全0勋章与非列表 <=0.389）
    'lt_medal_on': (
        'screenshot_20261207_234230.png', (458, 183, 488, 213), 0.82, [445, 115, 500, 470],
    ),
    # 单枚空灰勋章槽（0~4勋章空槽位：0.977~1.000 / 全5勋章与非列表 <=0.582）
    'lt_medal_off': (
        'screenshot_20261207_234329.png', (598, 158, 628, 188), 0.85, [445, 115, 500, 470],
    ),
    # 挑战失败结界卡片右上角金色折角+红色箭矢（234609: 1.000 / 其余所有正常卡 <=0.724）
    'lt_fail_mark': (
        'screenshot_20261207_234609.png', (608, 121, 662, 172), 0.84, [370, 110, 600, 480],
    ),
    # 胜利结算页金色“胜利”二字（不含红鼓，与失败页完全隔离：1.000 / 失败页 0.138）
    'lt_win': (
        'screenshot_20261207_234347.png', (615, 100, 895, 245), 0.84, [590, 80, 330, 190],
    ),
    # 失败结算页灰色“失败”二字（不含破鼓，与胜利页完全隔离：1.000 / 胜利页 0.148）
    'lt_lose': (
        'screenshot_20261207_234555.png', (590, 100, 880, 245), 0.84, [560, 80, 340, 190],
    ),
    # 战后达摩“魂”奖励罐（带局部 ROI 提速，不污染契灵等其他模式：1.000 / 其余 <=0.463）
    'lt_reward': (
        'screenshot_20261207_234349.png', (485, 425, 645, 545), 0.85, [440, 380, 260, 200],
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
