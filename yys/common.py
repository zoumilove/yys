# -*- coding: utf-8 -*-
"""yys/common.py - 跨任务模块复用的底层图像识别辅助工具"""
import cv2
import numpy as np

DIGIT_W = 12
DIGIT_H = 17


def read_top_digits(screen, imgs, roi, cw=DIGIT_W, ch=DIGIT_H):
    """使用 pz_digits 0~9 字模读取顶栏指定 ROI 内的整数，无法可靠识别时返回 None。"""
    if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
        return None
    tpl = imgs.get('pz_digits')
    if tpl is None or not isinstance(tpl[0], np.ndarray):
        return None
    strip = tpl[0]
    if strip.ndim == 3:
        strip = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    if strip.shape[0] < ch or strip.shape[1] < cw * 10:
        return None

    rx, ry, rw, rh = roi
    roi_gray = cv2.cvtColor(screen[ry:ry + rh, rx:rx + rw], cv2.COLOR_RGB2GRAY)
    bw = (roi_gray > 140).astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    boxes = sorted(
        (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]))
        for i in range(1, n_lbl)
        if 10 <= stats[i, 3] <= 18 and 2 <= stats[i, 2] <= 14
    )
    if not boxes or len(boxes) > 4:
        return None

    digits = []
    for x, y, w, h in boxes:
        # 将单个数字居中贴入与字模相同尺寸的 12x17 黑底框
        canvas = np.zeros((ch, cw), dtype=np.uint8)
        patch = roi_gray[y:y + h, x:x + w]
        tw, th = min(w, cw), min(h, ch)
        ox = (cw - tw) // 2
        oy = (ch - th) // 2
        canvas[oy:oy + th, ox:ox + tw] = patch[:th, :tw]
        best_d, best_sc = None, -1.0
        for d in range(10):
            ref = strip[:ch, d * cw:(d + 1) * cw]
            sc = float(cv2.matchTemplate(canvas, ref, cv2.TM_CCOEFF_NORMED)[0][0])
            if sc > best_sc:
                best_sc = sc
                best_d = d
        if best_sc < 0.72:
            return None
        digits.append(str(best_d))
    try:
        return int(''.join(digits))
    except ValueError:
        return None


class CommonMixin:
    """挂在 Worker 上的共享字模常量与顶栏数字读取入口（保持历史属性名兼容）"""
    PZHJ_DIGIT_W = DIGIT_W
    PZHJ_DIGIT_H = DIGIT_H

    @classmethod
    def _read_top_digits(cls, screen, imgs, roi):
        """使用 pz_digits 0~9 字模读取顶栏指定 ROI 内的整数，无法可靠识别时返回 None。"""
        return read_top_digits(screen, imgs, roi, cw=cls.PZHJ_DIGIT_W, ch=cls.PZHJ_DIGIT_H)
