# -*- coding: utf-8 -*-
"""yys/tasks/screenshotShowFunc.py - 屏幕截图并展示（调试模式）"""
import cv2
import numpy as np

import action


class ScreenshotShowMixin:
    """0 屏幕截图并保存"""

    def screenshotShowFunc(self):
        # 截取模拟器屏幕 查看图片内容
        screen = action.screenshot(self.thread_id)
        if not isinstance(screen, np.ndarray):
            self.message_output('截图失败，请检查设备连接')
            return
        frame = np.array(screen)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.imshow('Screenshot', frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
