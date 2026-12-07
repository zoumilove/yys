# -*- coding: utf-8 -*-
"""从 yys/ldpng/ 原图裁剪六道之门（净佛刹）模板到 yys/png/，并生成 yys/templates.json。
运行方式：python extra/crop_liudao.py
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SRC_DIR = os.path.join(ROOT, 'yys', 'ldpng')
PNG_DIR = os.path.join(ROOT, 'yys', 'png')
CFG_PATH = os.path.join(ROOT, 'yys', 'templates.json')

# 模板名 -> (源截图文件名, (x1, y1, x2, y2), threshold, roi[x, y, w, h])
SPECS = {
    # 开局三步（区分入口开启与扣60体力开启，后者用于精准计次）
    # ld_kaiqi_entry 提高到 0.91（高于 03_开启 上的 0.879），ld_kaiqi_start 放宽到 0.82，避免 03 落入入口分支
    'ld_kaiqi_entry': (
        '01_开启.png', (996, 514, 1084, 602), 0.91, [950, 480, 180, 155],
    ),
    'ld_queding': (
        '02_确定.png', (1000, 505, 1094, 596), 0.86, [950, 480, 180, 155],
    ),
    'ld_kaiqi_start': (
        '03_开启.png', (1005, 512, 1092, 626), 0.82, [950, 480, 180, 160],
    ),
    # 法器/技能选择（全范围定位全部候选按钮，由逻辑决定随机或选最右）
    'ld_xuanze_faqi': (
        '04_选择.png', (522, 534, 616, 566), 0.88, [140, 515, 860, 75],
    ),
    'ld_xuanze_skill': (
        '12_点击最后一个选择.png', (918, 493, 1014, 526), 0.86, [100, 470, 960, 85],
    ),
    # 选岛地图标签（限制中下 ROI，避开远景未解锁岛屿与右上角小地图）
    'ld_map_cuilian': (
        '14_点击淬炼之屿.png', (566, 332, 599, 448), 0.82, [80, 220, 960, 360],
    ),
    'ld_map_shenmi': (
        '06_神秘.png', (324, 342, 362, 414), 0.82, [80, 220, 960, 360],
    ),
    'ld_map_ningxi': (
        '20_宁息.png', (571, 374, 600, 431), 0.82, [80, 220, 960, 360],
    ),
    'ld_map_aozhan': (
        '09_鏖战.png', (562, 340, 598, 407), 0.82, [80, 220, 960, 360],
    ),
    'ld_map_hundun': (
        '08_混沌.png', (796, 394, 830, 466), 0.82, [80, 220, 960, 360],
    ),
    # 岛屿标题（用于神秘之屿左上角返回与混沌之屿上下文识别）
    'ld_title_shenmi': (
        '07_神秘之屿.png', (86, 22, 212, 58), 0.86, [60, 10, 200, 65],
    ),
    'ld_title_hundun': (
        '16_有幸运宝匣点击右下角离开.png', (86, 22, 212, 58), 0.86, [60, 10, 200, 65],
    ),
    # 怪标签（鏖战选最右普通；混沌优先精英。紧裁文字减少背景干扰，ROI 上沿放宽至 y=80 防高大/浮空怪漏检）
    'ld_putong': (
        '10_鏖战之屿.png', (364, 168, 399, 206), 0.76, [180, 80, 880, 400],
    ),
    'ld_jingying': (
        '19_混沌精英.png', (540, 166, 586, 210), 0.78, [180, 80, 880, 400],
    ),
    # 通用岛内操作按钮（挑战 / 重新挑战 / 离开 / 战后奖励）
    'ld_tiaozhan': (
        '11_挑战.png', (1002, 514, 1086, 592), 0.84, [950, 480, 180, 155],
    ),
    'ld_chongxin_tz': (
        '21_重新挑战.png', (394, 368, 540, 410), 0.86, [320, 320, 300, 140],
    ),
    # 误触唤息弹窗正文（“召唤宁息之屿”，不含金额数字，命中时点左侧取消）
    'ld_huanxi_popup': (
        '23_唤息弹窗.png', (598, 262, 746, 299), 0.84, [350, 230, 440, 110],
    ),
    # 协助悬赏封印弹窗静态标题（“协助悬赏封印”，其余图 <=0.315；命中点右上角关闭 ×，不拒绝也不接受）
    'ld_xuanshang_popup': (
        '29_协助悬赏封印.png', (463, 37, 693, 83), 0.84, [410, 20, 320, 90],
    ),
    # 宁息之屿误触购买道具弹窗前缀（“是否购买”，不含道具名，ROI 放宽适配居中偏移，命中点左侧取消）
    'ld_buy_popup': (
        '26.png', (460, 266, 558, 294), 0.84, [360, 230, 400, 110],
    ),
    # 战斗中点左上角返回弹出的退战确认窗首行（“确认退出战斗吗?”，不含第二行岛屿名，跨岛通用）
    'ld_retreat_popup': (
        '27_退出战斗弹窗.png', (476, 253, 660, 282), 0.84, [380, 225, 380, 95],
    ),
    # 六道通用弹窗右侧黄色“确认”按钮（须排在 ld_huanxi_popup 之后，用于离开等二次确认弹窗）
    'ld_popup_queren': (
        '23_唤息弹窗.png', (596, 368, 742, 410), 0.86, [540, 320, 260, 140],
    ),
    'ld_likai': (
        '15_淬炼之屿点击右下角离开.png', (1052, 566, 1106, 632), 0.78, [980, 520, 155, 120],
    ),
    'ld_jiangli': (
        '13_点击获得奖励.png', (476, 114, 672, 174), 0.86, [420, 90, 300, 100],
    ),
    # 关底结算（万相赐福双倍掉落“使用”弹窗 > 卷轴获得奖励 > 左侧评级“极” > 跨评级统计文案）
    'ld_end_shiyong': (
        '28_万相赐福使用.png', (591, 374, 698, 414), 0.86, [540, 340, 220, 110],
    ),
    'ld_end_jiangli': (
        '18_点击极点俩次.png', (462, 106, 674, 164), 0.86, [420, 90, 300, 95],
    ),
    'ld_end_ji': (
        '18_点击极点俩次.png', (85, 86, 232, 224), 0.82, [40, 60, 240, 220],
    ),
    # 关底结算底页跨评级兜底（“击败普通妖怪”固定文案，不含右侧数字；原图/提亮均 1.00，其余图 <=0.304）
    'ld_end_stat': (
        '18_点击极点俩次.png', (98, 325, 226, 351), 0.80, [70, 305, 210, 70],
    ),
    # 战斗界面左下角“自动”按钮（默认主题判定，不加入点击目标）
    'ld_battle_auto': (
        '22_混沌精英战斗.png', (28, 562, 86, 616), 0.82, [0, 520, 140, 120],
    ),
    # 战斗界面左上角返回箭头内白字图形（跨皮肤通用：默认主题 1.00 / 孔雀主题 0.94 / 非战斗图 <=0.38）
    'ld_battle_ret': (
        '22_混沌精英战斗.png', (19, 15, 48, 43), 0.80, [0, 0, 75, 65],
    ),
    # 战斗界面底部我方式神“阵亡”印章（非Boss翻车秒退判据：25_白童子 1.00 / 正常战斗 <=0.49）
    'ld_ally_dead': (
        '25_白童子.png', (620, 562, 676, 592), 0.80, [580, 540, 556, 70],
    ),
}


def read_bgr(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def main():
    os.makedirs(PNG_DIR, exist_ok=True)
    # 保留已有的非 ld_* 模板配置（若存在）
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
