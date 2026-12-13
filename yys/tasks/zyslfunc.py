# -*- coding: utf-8 -*-
"""yys/tasks/zyslfunc.py - 罪狱试炼（入口自适应 + 顶栏剩余次数识别 + 挑战/结算双状态循环）"""
import numpy as np

import action


class ZyslMixin:
    """8 罪狱试炼"""

    CLICK_NAME = {
        'zy_entry_main': '罪狱试炼入口',
        'zy_tiaozhan': '罪狱试炼挑战',
    }

    # ============ 罪狱试炼 配置 ============
    # 优先级：悬赏/不足弹窗 > 战后结算 > 挑战 > 准备 > 活动入口
    ZYSL_MAIN_TARGETS = [
        'ld_xuanshang_popup', 'jujue', 'notili',
        'lt_win', 'ying', 'lt_reward', 'jixu', 'jiangli', 'shibai', 'lt_lose',
        'zy_tiaozhan', 'zhunbei',
        'zy_entry_main', 'pz_entry_tingyuan',
    ]
    ZYSL_BATTLE_TARGETS = [
        'ld_xuanshang_popup', 'jujue', 'notili', 'zhunbei',
        'lt_win', 'ying', 'lt_reward', 'jixu', 'jiangli', 'shibai', 'lt_lose',
        'zy_tiaozhan',
    ]
    ZYSL_BLANK_DISMISS_POS = (500, 590)               # 结算安全空白点击区（主界面无按钮背景，避开左下预览与右下按钮）
    ZYSL_TICKET_ROI = (660, 16, 110, 24)              # 顶栏剩余挑战次数区域 (x, y, w, h)
    ZYSL_BTN_BRIGHTNESS_SLICE = (518, 582, 998, 1094) # 挑战按钮亮度采样区 y0, y1, x0, x1（正常 ~152，暗色遮罩 ~60）
    ZYSL_BTN_BRIGHTNESS_MIN = 100.0
    ZYSL_MAX_CONSEC_FAILS = 3

    @classmethod
    def _read_zysl_tickets(cls, screen, imgs):
        """读取罪狱试炼顶栏剩余挑战次数（整数），无法可靠识别时返回 None。"""
        return cls._read_top_digits(screen, imgs, cls.ZYSL_TICKET_ROI)

    @classmethod
    def _zysl_btn_brightness(cls, screen):
        """返回罪狱试炼「挑战」按钮区平均亮度（正常 ~152，暗色遮罩 ~60）；非原生分辨率返回 255 放行。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return 255.0
        y0, y1, x0, x1 = cls.ZYSL_BTN_BRIGHTNESS_SLICE
        return float(screen[y0:y1, x0:x1].mean())

    def zyslfunc(self):
        """罪狱试炼自动挑战：支持庭院/活动主页/主界面任意位置启动，自动计次、关闭结算与门票归零停机"""
        fsm = self._new_fsm()
        fsm.native_no_multiscale = True
        fsm.roi_overrides = {
            'zhunbei': (850, 400, 286, 240),
            'jujue': (500, 200, 500, 360),
            'notili': (250, 120, 640, 400),
            'jixu': (450, 560, 260, 80),
            'jiangli': (440, 380, 280, 200),
        }
        fsm.poll_distract_p = 0.0
        fsm.distract_p = 0.01
        fsm.distract = (0.4, 1.0)
        fsm.gone_poll = 0.05
        fsm.wait_gone = {
            'pz_entry_tingyuan': 2.5,
            'zy_entry_main': 2.5,
            'zy_tiaozhan': 2.5,
            'lt_win': 1.5,
            'ying': 1.5,
            'lt_reward': 1.5,
            'jixu': 1.5,
            'jiangli': 1.5,
            'shibai': 1.5,
            'lt_lose': 1.5,
            'zhunbei': 2.0,
            'ld_xuanshang_popup': 1.2,
            'jujue': 1.2,
        }
        fsm.wait_gone_interrupts = (
            'ld_xuanshang_popup', 'jujue', 'notili',
            'lt_reward', 'jixu', 'zy_tiaozhan',
        )
        # 仅允许胜利→达摩、悬赏→结算/入口复用消失帧；回主界面一律重截稳定帧，避免淡入态误判亮度或漏读余票
        fsm.reuse_gone_map = {
            'lt_win': {'lt_reward', 'jixu', 'jiangli'},
            'ying': {'lt_reward', 'jixu', 'jiangli'},
            'ld_xuanshang_popup': {'lt_reward', 'jixu', 'zy_entry_main'},
        }
        fsm.click_delay = {
            'pz_entry_tingyuan': (0.5, 0.9),
            'zy_entry_main': (0.5, 0.9),
            'zy_tiaozhan': (0.4, 0.7),
            'lt_win': (0.08, 0.16),
            'ying': (0.08, 0.16),
            'lt_reward': (0.12, 0.24),
            'jixu': (0.12, 0.24),
            'jiangli': (0.12, 0.24),
            'shibai': (0.18, 0.35),
            'lt_lose': (0.18, 0.35),
            'zhunbei': (0.3, 0.6),
            'ld_xuanshang_popup': (0.12, 0.25),
            'jujue': (0.12, 0.25),
        }
        fsm._screen = None
        fsm.last_tickets = None
        fsm.consec_fails = 0
        fsm.battle_fail_counted = False

        def custom_click(f, name, pos, w=30, h=30, roi=None, verify=True, gone=None,
                         timeout=0.9, retries=2):
            f.slow_poll = False
            xy = action.cheat(pos, w, h)
            action.pop_verify_frame(f.worker.thread_id)
            if verify:
                if roi is None:
                    rx = max(0, int(pos[0]) - w // 2 - 24)
                    ry = max(0, int(pos[1]) - h // 2 - 24)
                    roi = (rx, ry, w + 48, h + 48)
                gw = (f._gone_want(gone[0], gone[1], f._screen.shape)
                      if gone is not None and isinstance(f._screen, np.ndarray) else None)
                ok = action.click_and_verify(
                    xy, f.worker.thread_id, f._screen, roi=roi,
                    timeout=timeout, retries=retries, poll=0.06, threshold=0.02,
                    interrupt=lambda: not f.worker.isRunning,
                    first_poll=0.02, gone_want=gw)
                if not f.worker.isRunning:
                    f.stop()
                if not ok:
                    f.record_click_fail(name, f._screen)
                    return False
            else:
                action.touch(xy, f.worker.thread_id)
            g_name, g_pts, g_w, g_h = gone if gone is not None else (name, None, 0, 0)
            f.mark_clicked(g_name)
            if f.after_click(g_name, g_pts, g_w, g_h, delay_key=name, default_delay=(0.12, 0.24)):
                f.stop()
            return True

        def _handle_settlement(f, name, pts, w, h, goto_main=False):
            if name in ('shibai', 'lt_lose'):
                if not f.battle_fail_counted:
                    f.battle_fail_counted = True
                    f.consec_fails += 1
                    f.worker.message_output(
                        f'罪狱试炼战斗失败（连续 {f.consec_fails}/{self.ZYSL_MAX_CONSEC_FAILS} 次）'
                    )
                if f.consec_fails >= self.ZYSL_MAX_CONSEC_FAILS:
                    action.alarm(2)
                    f.stop(
                        f'罪狱试炼连续失败 {f.consec_fails} 次（已完成 {f.count} 次挑战），脚本停止'
                    )
                ok = custom_click(f, name, self.ZYSL_BLANK_DISMISS_POS, w=120, h=30,
                                  roi=(260, 120, 620, 480), gone=(name, pts, w, h))
                if ok and goto_main:
                    f.goto('main')
                return True
            if name in ('lt_win', 'ying'):
                f.consec_fails = 0
                f.battle_fail_counted = False
                f.worker.message_output('罪狱试炼战斗胜利，点击继续打开达摩')
                custom_click(f, name, self.ZYSL_BLANK_DISMISS_POS, w=120, h=30,
                             roi=(260, 80, 660, 500), gone=(name, pts, w, h))
                return True
            if name in ('lt_reward', 'jixu', 'jiangli'):
                f.consec_fails = 0
                f.battle_fail_counted = False
                f.worker.message_output('关闭罪狱试炼战斗结算界面')
                ok = custom_click(f, name, self.ZYSL_BLANK_DISMISS_POS, w=120, h=30,
                                  roi=(260, 140, 620, 480), gone=(name, pts, w, h))
                if ok and goto_main:
                    f.goto('main')
                return True
            return False

        def on_frame(f, screen):
            f._screen = screen
            return None

        def on_main_match(f, name, pts, h, w, score):
            # 1. 体力/门票不足弹窗直接报警停机
            if name == 'notili':
                action.alarm(2)
                f.stop(f'检测到体力/门票不足弹窗（已完成 {f.count} 次），罪狱试炼停止')

            # 2. 悬赏封印协作弹窗自动拒绝
            if name == 'ld_xuanshang_popup':
                f.worker.message_output('检测到悬赏封印弹窗，点击拒绝')
                custom_click(f, 'ld_xuanshang_popup', (756, 463), w=46, h=46,
                             gone=('ld_xuanshang_popup', pts, w, h))
                return True
            if name == 'jujue':
                f.worker.message_output('罪狱试炼点击：拒绝悬赏')
                return None

            # 3. 战后胜利/达摩/失败结算界面 → 点击安全空白区关闭
            if _handle_settlement(f, name, pts, w, h, goto_main=False):
                return True

            # 4. 罪狱试炼主界面「挑战」按钮
            if name == 'zy_tiaozhan':
                screen = f._screen
                # 暗色遮罩防护：避免未知弹窗遮盖时误点底层挑战按钮
                brightness = self._zysl_btn_brightness(screen)
                if brightness < self.ZYSL_BTN_BRIGHTNESS_MIN:
                    f.worker.message_output(
                        f'检测到罪狱试炼上方存在暗色遮罩（亮度 {brightness:.0f}），点击空白处关闭'
                    )
                    action.touch(action.cheat(self.ZYSL_BLANK_DISMISS_POS, 80, 24), f.worker.thread_id)
                    if f.worker.sleep_fast(0.35):
                        f.stop()
                    return True

                tickets = self._read_zysl_tickets(screen, self.imgs)
                if tickets is not None:
                    f.last_tickets = tickets

                if tickets == 0:
                    action.alarm(2)
                    f.stop(f'罪狱试炼剩余挑战次数为 0（本次已完成 {f.count} 次挑战），脚本停止')

                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(
                        f'罪狱试炼已达设定挑战次数上限（{f.count}/{f.worker.cishu_max}），脚本停止'
                    )

                ticket_txt = f' | 剩余次数: {tickets}' if tickets is not None else ''
                if custom_click(f, 'zy_tiaozhan', pts, w=max(20, w - 16), h=max(20, h - 16),
                                gone=('zy_tiaozhan', pts, w, h), timeout=1.2):
                    f.count += 1
                    f.battle_fail_counted = False
                    f.worker.message_output(
                        f'罪狱试炼挑战：{f.count}/{f.worker.cishu_max}{ticket_txt}'
                    )
                    f.goto('battle')
                else:
                    f.worker.message_output('点击罪狱试炼「挑战」未生效，重试')
                return True

            # 5. 庭院/活动主页入口与未锁阵容准备按钮
            if name in ('zhunbei', 'zy_entry_main', 'pz_entry_tingyuan'):
                f.worker.message_output(f'罪狱试炼点击：{self.CLICK_NAME.get(name, name)}')
                if name == 'zhunbei':
                    f.goto('battle')
                return None

            return None

        def on_battle_match(f, name, pts, h, w, score):
            if name == 'notili':
                action.alarm(2)
                f.stop(f'检测到体力/门票不足弹窗（已完成 {f.count} 次），罪狱试炼停止')
            if name == 'ld_xuanshang_popup':
                f.worker.message_output('战斗中检测到悬赏封印弹窗，点击拒绝')
                custom_click(f, 'ld_xuanshang_popup', (756, 463), w=46, h=46,
                             gone=('ld_xuanshang_popup', pts, w, h))
                return True
            if name == 'jujue':
                f.worker.message_output('战斗中点击：拒绝悬赏')
                return None
            if name == 'zhunbei':
                f.worker.message_output('罪狱试炼战斗点击：准备')
                return None
            if name == 'zy_tiaozhan':
                # 已返回罪狱试炼主界面 → 交回 main 校验余票与上限后开启下一轮
                f.goto('main')
                return True
            if _handle_settlement(f, name, pts, w, h, goto_main=True):
                return True
            return None

        fsm.add_state(
            'main', targets=self.ZYSL_MAIN_TARGETS,
            on_match=on_main_match, on_frame=on_frame,
            match_mode='order', delay=(0.15, 0.30),
            no_match_sleep=(0.15, 0.30),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=45,
        )
        fsm.add_state(
            'battle', targets=self.ZYSL_BATTLE_TARGETS,
            on_match=on_battle_match, on_frame=on_frame,
            match_mode='order', delay=(0.15, 0.30),
            no_match_sleep=(0.45, 0.70),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', self.cishu_max)
