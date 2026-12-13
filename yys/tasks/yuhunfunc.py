# -*- coding: utf-8 -*-
"""yys/tasks/yuhunfunc.py - 御魂/御灵/活动爬塔单刷"""
import random

import numpy as np

import action


class YuhunMixin:
    """3 御魂/御灵/活动爬塔"""

    # ============ 御魂/御灵/活动爬塔 配置 ============
    YUHUN_COMMON_IMG = ['jujue', 'querenyuhun', 'zhidao', 'ying', 'jiangli', 'jiangli2',
                        'jixu', 'zhunbei', 'guanbi', 'queding', 'shibai']
    # 挑战按钮模板：匹配到代表进入新一轮挑战（用于计次和加载等待）
    YUHUN_CHALLENGE_IMG = {'tiaozhan', 'tiaozhan2', 'tiaozhan3', 'tancha', 'yj_tz', 'hd_tz'}
    # 体力不足：直接停止脚本并蜂鸣提醒
    YUHUN_STOP_IMG = {'notili'}

    def yuhunfunc(self):
        fsm = self._new_fsm()
        # 挑战按钮点击后加载战斗，等待时间显著更长
        fsm.click_delay = {n: (5.0, 9.0) for n in self.YUHUN_CHALLENGE_IMG}
        targets = self.YUHUN_COMMON_IMG + list(self.YUHUN_CHALLENGE_IMG) + ['notili']
        self.message_output(f'御魂脚本启动：{len(targets)} 个模板，目标次数 {self.cishu_max}')

        def on_match(f, name, pts, h, w, score):
            # 体力不足：连续两次截图都匹配才确认（排除单帧误匹配），确认后停止并蜂鸣
            if name in self.YUHUN_STOP_IMG:
                screen2 = action.screenshot(f.worker.thread_id)
                pts2 = (action.locate(screen2, f.worker.imgs['notili'], 0)
                        if isinstance(screen2, np.ndarray) else [])
                if pts2:
                    f.worker.message_output('体力不足，脚本停止')
                    action.alarm(2)
                    f.stop()
                return True  # 单帧误匹配：否决本次点击（状态机收到True跳过点击）
            if name in self.YUHUN_CHALLENGE_IMG:
                # 只在从非挑战界面切换到挑战界面时计次：
                # 点击未生效（画面未变）或同屏多个挑战模板轮流匹配时，不会重复计数。
                # match_gap>10s：整轮战斗无任何模板命中时 prev_match 沿失效，
                # 用"距上次命中很久"补判为新一轮（战斗时长远超10秒）
                if (f.prev_match not in self.YUHUN_CHALLENGE_IMG
                        or f.match_gap > 10.0):
                    f.count += 1
                    f.worker.message_output(f'挑战次数：{f.count}/{f.worker.cishu_max}')
                # 挑战是"决策"时刻，点前偶有犹豫（真人反应时间）
                if random.random() < 0.3:
                    if f.worker.sleep_fast(action.human_delay(0.3, 1.0)):
                        return
            else:
                # 普通按钮：偶有反应时间
                if random.random() < 0.15:
                    if f.worker.sleep_fast(action.human_delay(0.15, 0.5)):
                        return
            f.worker.message_output(name)

        fsm.add_state('loop', targets=targets, on_match=on_match,
                      match_mode='best', pause_every=(8, 20), pause_sleep=(1.0, 2.5),
                      diag_timeout=120)
        fsm.run('loop', self.cishu_max)
