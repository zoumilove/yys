# -*- coding: utf-8 -*-
"""yys/tasks/grtpfunc.py - 个人突破（3x3 九宫格识别 + 末个结界保级退战 N 次再攻破 + 困28满票联动复用）"""
import time

import cv2
import numpy as np

import action


class GrtpMixin:
    """2 个人突破"""

    CLICK_NAME = {
        'gr_tab_geren': '个人突破列表',
        'gr_broken': '已攻破标记',
        'gr_zaici_tz': '再次挑战',
        'gr_retry_popup': '再次挑战确认弹窗',
    }

    # ============ 个人突破 配置 ============
    # 优先级：悬赏弹窗 > 退战/再次挑战确认弹窗 > 胜利/达摩结算 > 失败结算/再次挑战 > 点击继续 > 进攻 > 准备 > 个人九宫格 > 切回个人页
    GRTP_MAIN_TARGETS = [
        'ld_xuanshang_popup', 'jujue',
        'ld_retreat_popup', 'gr_retry_popup',
        'lt_win', 'lt_reward', 'jiangli',
        'lt_lose', 'gr_zaici_tz', 'jixu',
        'lt_jg', 'zhunbei', 'gr_tab_geren', 'lt_tab_liao',
    ]
    GRTP_BATTLE_TARGETS = [
        'ld_xuanshang_popup', 'jujue',
        'ld_retreat_popup', 'gr_retry_popup',
        'lt_win', 'lt_reward', 'jiangli',
        'lt_lose', 'gr_zaici_tz', 'jixu',
        'zhunbei', 'gr_tab_geren',
    ]
    GRTP_COLS = ((130, 412), (425, 707), (720, 1002))
    GRTP_ROWS = ((130, 235), (250, 355), (370, 475))
    GRTP_BOARD_BRIGHTNESS_SLICE = (505, 560, 855, 1005)  # 右下角“刷新”按钮区（正常 ~152，暗色遮罩 ~62~76）
    GRTP_BOARD_BRIGHTNESS_MIN = 110.0
    GRTP_TICKET_ROI = (1010, 14, 100, 26)                 # 右上角突破券 “X/30” 区域 (x, y, w, h)
    GRTP_CONFIRM_BTN = (668, 389)                         # 退战/再次挑战弹窗右侧黄色「确定」按钮中心
    GRTP_CANCEL_BTN = (467, 389)                          # 弹窗左侧红色「取消」按钮中心
    GRTP_TAB_GEREN_POS = (1092, 270)                      # 右侧「个人」标签中心（从阴阳寮自动切回用）
    GRTP_BLANK_DISMISS_POS = (568, 595)                   # 胜利/达摩/阶段达摩安全空白点击区
    GRTP_LOSE_EXIT_POS = (568, 608)                       # 真实战败页最底部「点击屏幕继续」退出区
    GRTP_BATTLE_RET_POS = (33, 29)                        # 战斗左上角退出按钮中心
    GRTP_CLOSE_BTN = (1072, 118)                          # 结界突破面板右上角关闭「X」按钮中心
    GRTP_RETREAT_COOLDOWN_SEC = 1.5                       # 退战点击防连点冷却（秒）

    @classmethod
    def _grtp_board_brightness(cls, screen):
        """返回个人突破右下角「刷新」按钮区平均亮度（正常 ~152，弹窗/阶段达摩遮罩 ~62~76）。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return 255.0
        y0, y1, x0, x1 = cls.GRTP_BOARD_BRIGHTNESS_SLICE
        return float(screen[y0:y1, x0:x1].mean())

    @classmethod
    def _parse_grtp_board(cls, screen, imgs):
        """解析个人突破 3x3 九宫格结界卡片状态（按从上往下、从左往右返回 9 格）。
        每项: {'r', 'c', 'cx', 'cy', 'broken', 'mean_gray', 'broken_score'}"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return []
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        sh, sw = gray.shape[:2]
        brk_tpl = imgs.get('gr_broken')
        brk_gray = None
        brk_thr = 0.72
        if brk_tpl is not None and isinstance(brk_tpl[0], np.ndarray):
            bimg = brk_tpl[0]
            brk_gray = cv2.cvtColor(bimg, cv2.COLOR_RGB2GRAY) if bimg.ndim == 3 else bimg
            brk_thr = float(brk_tpl[1]) if len(brk_tpl) > 1 else 0.72

        cells = []
        for r, (y0, y1) in enumerate(cls.GRTP_ROWS):
            for c, (x0, x1) in enumerate(cls.GRTP_COLS):
                mean_gray = float(gray[y0 + 10:y1 - 10, x0 + 10:x1 - 10].mean())
                broken_score = 0.0
                if brk_gray is not None:
                    sx0 = max(0, x1 - 90)
                    sx1 = min(sw, x1 + 5)
                    sub = gray[y0:y1, sx0:sx1]
                    if sub.shape[0] >= brk_gray.shape[0] and sub.shape[1] >= brk_gray.shape[1]:
                        broken_score = float(
                            cv2.matchTemplate(sub, brk_gray, cv2.TM_CCOEFF_NORMED).max()
                        )
                # 已破卡片整体变暗（~94 vs 未破 ~183）且右上角有「破」印章（>=0.82 vs 未破 <=0.25）
                is_broken = (mean_gray < 140.0) or (broken_score >= brk_thr)
                cells.append({
                    'r': r, 'c': c,
                    'cx': (x0 + x1) // 2,
                    'cy': (y0 + y1) // 2,
                    'broken': is_broken,
                    'mean_gray': mean_gray,
                    'broken_score': broken_score,
                })
        return cells

    @classmethod
    def _read_grtp_tickets(cls, screen, imgs, roi=None):
        """读取顶栏「X/30」剩余突破券数量（0..30），支持个人突破/探索大地图/28章详情页，无法可靠识别时返回 None。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return None
        tpl = imgs.get('pz_digits')
        if tpl is None or not isinstance(tpl[0], np.ndarray):
            return None
        strip = tpl[0]
        if strip.ndim == 3:
            strip = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
        cw, ch = cls.PZHJ_DIGIT_W, cls.PZHJ_DIGIT_H
        if strip.shape[0] < ch or strip.shape[1] < cw * 10:
            return None

        rx, ry, rw, rh = roi if roi is not None else cls.GRTP_TICKET_ROI
        roi_gray = cv2.cvtColor(screen[ry:ry + rh, rx:rx + rw], cv2.COLOR_RGB2GRAY)
        bw = (roi_gray > 140).astype(np.uint8) * 255
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        boxes = sorted(
            (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]))
            for i in range(1, n_lbl)
            if 10 <= stats[i, 3] <= 18 and 2 <= stats[i, 2] <= 14
        )
        # X/30 含 4 或 5 个连通域：[十位(可选), 个位, '/', '3', '0']
        if len(boxes) not in (4, 5):
            return None

        def _match_digit(box):
            x, y, w, h = box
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
            return best_d, best_sc

        slash_d, slash_sc = _match_digit(boxes[-3])
        d3, sc3 = _match_digit(boxes[-2])
        d0, sc0 = _match_digit(boxes[-1])
        if slash_sc >= 0.62 or d3 != 3 or sc3 < 0.60 or d0 != 0 or sc0 < 0.70:
            return None

        digits = []
        for box in boxes[:-3]:
            d, sc = _match_digit(box)
            if d is None or sc < 0.62:
                return None
            digits.append(str(d))
        try:
            val = int(''.join(digits))
        except ValueError:
            return None
        return val if 0 <= val <= 30 else None

    def grtpfunc(self):
        """个人突破自动脚本：九宫格顺序攻破，场剩 1 个未突破时退战设定次数再攻破。"""
        self._grtp_loop(self.cishu_max, return_on_zero=False)

    def _grtp_loop(self, max_wins, return_on_zero=False):
        """个人突破核心循环：return_on_zero=True 时供困28满票联动复用，清至 0/30 返回 'zero_tickets'。"""
        target_retreats = max(0, int(getattr(self, 'grtp_retreat_count', 4)))
        if return_on_zero:
            self.message_output(
                f'个人突破联动启动：清理全部突破券至 0/30，末个结界退战 {target_retreats} 次'
            )
        else:
            self.message_output(
                f'个人突破启动：目标攻破 {max_wins} 次，末个结界退战 {target_retreats} 次'
            )
        exit_reason = ['stopped']
        fsm = self._new_fsm()
        fsm.native_no_multiscale = True
        fsm.roi_overrides = {
            'zhunbei': (850, 400, 286, 240),
            'jujue': (500, 200, 500, 360),
            'jiangli': (440, 310, 280, 260),
            'jixu': (450, 560, 260, 80),
            'lt_jg': (150, 100, 930, 530),
        }
        fsm.click_delay = {
            'lt_jg': (0.06, 0.12),
            'lt_win': (0.06, 0.14),
            'lt_reward': (0.08, 0.16),
            'jiangli': (0.08, 0.16),
            'jixu': (0.08, 0.16),
            'lt_lose': (0.08, 0.16),
            'gr_zaici_tz': (0.10, 0.20),
            'ld_retreat_popup': (0.08, 0.16),
            'gr_retry_popup': (0.10, 0.20),
            'ld_xuanshang_popup': (0.06, 0.12),
            'zhunbei': (0.10, 0.18),
            'lt_tab_liao': (0.20, 0.35),
        }
        fsm.wait_gone = {
            'lt_win': 1.2,
            'lt_lose': 1.2,
            'gr_zaici_tz': 1.5,
            'ld_retreat_popup': 1.5,
            'gr_retry_popup': 1.5,
            'ld_xuanshang_popup': 1.2,
            'lt_tab_liao': 1.5,
        }
        fsm.wait_gone_interrupts = (
            'ld_xuanshang_popup', 'jujue',
            'ld_retreat_popup', 'gr_retry_popup',
            'lt_reward', 'jiangli', 'lt_lose', 'gr_zaici_tz', 'gr_tab_geren',
        )
        fsm.reuse_gone_map = {
            'lt_win': {'lt_reward', 'jiangli', 'jixu'},
            'ld_xuanshang_popup': {
                'ld_retreat_popup', 'gr_retry_popup',
                'lt_win', 'lt_reward', 'jiangli', 'lt_lose', 'gr_zaici_tz', 'lt_jg',
            },
        }
        fsm.gone_poll = 0.05
        fsm.distract_p = 0.005
        fsm.distract = (0.3, 0.8)
        fsm.poll_distract_p = 0.0

        fsm._screen = None
        fsm.in_attack_round = False
        fsm.round_won = False
        fsm.is_last_card = False
        fsm.last_card_rc = None
        fsm.retreats_done = 0
        fsm.battle_retreat_counted = False
        fsm.retreat_sent_ts = 0.0
        fsm.current_rc = None
        fsm.failed_cells = set()
        fsm.lose_count = 0
        fsm.consec_no_enter = 0
        fsm.zero_unbroken_hits = 0
        fsm.last_tickets = None

        def _find_battle_ret(f, screen):
            t = f._want_for('ld_battle_ret', screen)
            if t is None:
                return []
            return action.locate(screen, t, 0, multiscale=True)

        def _has_battle_auto(f, screen):
            t_auto = f._want_for('ld_battle_auto', screen)
            return bool(t_auto is not None and action.locate(
                screen, t_auto, 0, multiscale=f._use_multiscale(screen)))

        def _find_jg(f, screen, relaxed=False):
            jg_tpl = f._want_for('lt_jg', screen)
            if jg_tpl is None:
                return None
            ms_c = f._use_multiscale(screen)
            pts = action.locate(screen, jg_tpl, 0, multiscale=ms_c)
            if not pts and relaxed:
                wide_tpl = [jg_tpl[0], min(jg_tpl[1], 0.78), jg_tpl[2], None]
                pts = action.locate(screen, wide_tpl, 0, multiscale=True)
            if pts:
                return pts[0], jg_tpl[0].shape[0], jg_tpl[0].shape[1]
            return None

        def custom_click(f, name, pos, w=30, h=30, roi=None, verify=True, gone=None,
                         timeout=0.55, retries=2):
            f.slow_poll = False
            xy = action.cheat(pos, w, h)
            action.pop_verify_frame(f.worker.thread_id)
            if verify:
                if roi is None:
                    rx = max(0, int(pos[0]) - w // 2 - 20)
                    ry = max(0, int(pos[1]) - h // 2 - 20)
                    roi = (rx, ry, w + 40, h + 40)
                gw = (f._gone_want(gone[0], gone[1], f._screen.shape)
                      if gone is not None and isinstance(f._screen, np.ndarray) else None)
                ok = action.click_and_verify(
                    xy, f.worker.thread_id, f._screen, roi=roi,
                    timeout=timeout, retries=retries, poll=0.06, threshold=0.025,
                    interrupt=lambda: not f.worker.isRunning,
                    first_poll=0.01, gone_want=gw)
                if not f.worker.isRunning:
                    f.stop()
                if not ok:
                    f.record_click_fail(name, f._screen)
                    f.worker.message_output(f'点击 {name} 未生效（画面无变化），重试')
                    return False
            else:
                action.touch(xy, f.worker.thread_id)
            g_name, g_pts, g_w, g_h = gone if gone is not None else (name, None, 0, 0)
            f.mark_clicked(g_name)
            if f.after_click(g_name, g_pts, g_w, g_h, delay_key=name, default_delay=(0.08, 0.16)):
                f.stop()
            return True

        def _record_win(f):
            if f.in_attack_round and not f.round_won:
                was_last = f.is_last_card
                f.round_won = True
                f.in_attack_round = False
                f.count += 1
                f.is_last_card = False
                f.last_card_rc = None
                f.retreats_done = 0
                f.battle_retreat_counted = False
                f.current_rc = None
                if was_last:
                    f.failed_cells.clear()
                tag = '（末个结界已攻破，等待刷新新一轮）' if was_last else ''
                if return_on_zero:
                    f.worker.message_output(f'个人突破胜利：累计攻破 {f.count} 次{tag}')
                else:
                    f.worker.message_output(f'个人突破胜利：{f.count}/{max_wins}{tag}')

        def _click_jg(f, pts, h, w):
            """点击「进攻」按钮并确认离开九宫格界面；连续 2 次未进战则判定无突破券停机或返回。"""
            if f.count >= max_wins:
                action.touch(action.cheat(self.GRTP_BLANK_DISMISS_POS, 40, 20), f.worker.thread_id)
                action.alarm(2)
                exit_reason[0] = 'max_wins'
                f.stop(f'个人突破已达设定攻破次数上限（{f.count}/{max_wins}），脚本停止')
            xy = action.cheat(pts, w, max(10, h - 10))
            f.worker.message_output(f'点击进攻 {xy}')
            action.touch(xy, f.worker.thread_id)
            deadline = time.time() + 2.0
            entered = False
            last_scr = f._screen
            first = True
            while time.time() < deadline:
                if f.worker.sleep_fast(0.03 if first else 0.08):
                    f.stop()
                first = False
                cur = action.screenshot(f.worker.thread_id)
                if not isinstance(cur, np.ndarray):
                    continue
                last_scr = cur
                ms_c = f._use_multiscale(cur)
                tab_tpl = f._want_for('gr_tab_geren', cur)
                still_board = (tab_tpl is not None
                               and bool(action.locate(cur, tab_tpl, 0, multiscale=ms_c)))
                if not still_board:
                    entered = True
                    break
            if entered:
                f.consec_no_enter = 0
                f.zero_unbroken_hits = 0
                f.in_attack_round = True
                f.round_won = False
                f.battle_retreat_counted = False
                f.retreat_sent_ts = 0.0
                f.mark_clicked('lt_jg')
                if f.is_last_card and f.retreats_done < target_retreats:
                    f.worker.message_output(
                        f'已进入末个结界战斗，启动保级退战流程（目标退 {target_retreats} 次，当前已退 {f.retreats_done} 次）'
                    )
                else:
                    f.worker.message_output('已进入个人突破战斗')
                f.goto('battle')
                return True
            # 未离开九宫格界面：关闭残留弹窗，连续 2 次未进战则停机报警（通常为 0/30 无突破券）
            if isinstance(last_scr, np.ndarray) and _find_jg(f, last_scr, relaxed=True) is not None:
                action.touch(action.cheat(self.GRTP_BLANK_DISMISS_POS, 40, 20), f.worker.thread_id)
                if f.worker.sleep_fast(0.20):
                    f.stop()
            f.consec_no_enter += 1
            if f.consec_no_enter >= 2:
                if return_on_zero:
                    exit_reason[0] = 'zero_tickets'
                    f.stop(
                        f'连续 2 次点击进攻未进战（判定突破券已清完，本次共攻破 {f.count} 次）'
                    )
                action.alarm(2)
                exit_reason[0] = 'zero_tickets'
                f.stop(
                    f'连续 2 次点击进攻未能进入战斗（可能突破券不足 0/30，本次已攻破 {f.count} 次），脚本停止'
                )
            else:
                f.worker.message_output('点击进攻未进战，尝试重试')
            return True

        def on_frame(f, screen):
            f._screen = screen
            ms = f._use_multiscale(screen)
            # 若存在高优先级弹窗或结算界面，交由 on_match 处理，不触发战斗内退战点击
            for guard_k in ('ld_xuanshang_popup', 'jujue', 'ld_retreat_popup',
                            'gr_retry_popup', 'lt_win', 'lt_reward', 'jiangli',
                            'lt_lose', 'gr_zaici_tz'):
                gt = f._want_for(guard_k, screen)
                if gt is not None and action.locate(screen, gt, 0, multiscale=ms):
                    return None
            ret_pts = _find_battle_ret(f, screen)
            in_battle = bool(ret_pts) or _has_battle_auto(f, screen)
            if in_battle:
                # 确认已进入新一局战斗，复位单局退战计次锁
                f.battle_retreat_counted = False
                if f.is_last_card and f.retreats_done < target_retreats:
                    now = time.time()
                    if now - f.retreat_sent_ts >= self.GRTP_RETREAT_COOLDOWN_SEC:
                        ret_pos = ret_pts[0] if ret_pts else self.GRTP_BATTLE_RET_POS
                        ret_xy = action.cheat(ret_pos, 12, 12)
                        action.touch(ret_xy, f.worker.thread_id)
                        f.retreat_sent_ts = now
                        f.worker.message_output(
                            f'末个结界保级退战：执行第 {f.retreats_done + 1}/{target_retreats} 次退出 {ret_xy}'
                        )
                return 'battle'
            return None

        def on_match(f, name, pts, h, w, score):
            ms = f._use_multiscale(f._screen)

            # 1. 协助悬赏封印弹窗：点击右上角关闭
            if name == 'ld_xuanshang_popup':
                close_pos = (min(1120, int(pts[0]) + 142), min(620, int(pts[1]) + 17))
                f.worker.message_output(f'检测到协助悬赏封印：点击右上角关闭 {close_pos}')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, close_pos, w=24, h=24, roi=txt_roi, gone=(name, pts, w, h))
                return True

            # 2. 战斗中「确认退出战斗吗？」弹窗
            if name == 'ld_retreat_popup':
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                if f.is_last_card and f.retreats_done < target_retreats:
                    f.worker.message_output(
                        f'确认退出战斗弹窗：点击确定（第 {f.retreats_done + 1}/{target_retreats} 次退战）'
                    )
                    f.retreat_sent_ts = time.time()
                    custom_click(f, name, self.GRTP_CONFIRM_BTN, w=90, h=28,
                                 roi=txt_roi, gone=(name, pts, w, h))
                else:
                    f.worker.message_output('非退战阶段检测到退出弹窗：点击取消继续战斗')
                    custom_click(f, name, self.GRTP_CANCEL_BTN, w=90, h=28,
                                 roi=txt_roi, gone=(name, pts, w, h))
                return True

            # 3. 失败页点击再次挑战后弹出的「是否再次挑战？」确认弹窗（仅点确定，保持幂等）
            if name == 'gr_retry_popup':
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                f.worker.message_output('「是否再次挑战？」弹窗：点击确定进入下一场')
                f.retreat_sent_ts = 0.0
                if custom_click(f, name, self.GRTP_CONFIRM_BTN, w=90, h=28,
                                roi=txt_roi, gone=(name, pts, w, h)):
                    f.goto('battle')
                return True

            # 4. 胜利结算页
            if name == 'lt_win':
                _record_win(f)
                win_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, self.GRTP_BLANK_DISMISS_POS, w=160, h=24,
                             roi=win_roi, gone=(name, pts, w, h))
                return True

            # 5. 达摩奖励结算页（含闭口红达摩、开口达摩及 3/6/9 胜阶段达摩）
            if name in ('lt_reward', 'jiangli'):
                _record_win(f)
                rew_roi = (200, 140, 480, 420)
                custom_click(f, name, self.GRTP_BLANK_DISMISS_POS, w=160, h=24,
                             roi=rew_roi, gone=(name, pts, w, h))
                return True

            # 6. 失败结算页 / 再次挑战按钮
            if name in ('lt_lose', 'gr_zaici_tz'):
                in_retreat_flow = f.is_last_card and (
                    f.retreats_done < target_retreats or f.battle_retreat_counted
                )
                if in_retreat_flow:
                    if not f.battle_retreat_counted:
                        f.battle_retreat_counted = True
                        f.retreats_done += 1
                    if name == 'gr_zaici_tz':
                        zc_pts, zc_w, zc_h = pts, w, h
                    else:
                        zc_tpl = f._want_for('gr_zaici_tz', f._screen)
                        zc_hits = (action.locate(f._screen, zc_tpl, 0, multiscale=ms)
                                   if zc_tpl is not None else [])
                        if not zc_hits:
                            if f.worker.sleep_fast(0.20):
                                f.stop()
                            return True
                        zc_pts = zc_hits[0]
                        zc_h, zc_w = zc_tpl[0].shape[:2]
                    if f.retreats_done < target_retreats:
                        f.worker.message_output(
                            f'末个结界退战完成（{f.retreats_done}/{target_retreats}），点击「再次挑战」继续退战'
                        )
                    else:
                        f.worker.message_output(
                            f'末个结界已退满 {f.retreats_done}/{target_retreats} 次，点击「再次挑战」正式攻破！'
                        )
                    f.retreat_sent_ts = 0.0
                    if custom_click(f, 'gr_zaici_tz', zc_pts, w=max(24, zc_w - 20),
                                    h=max(24, zc_h - 20), roi=(680, 380, 170, 160),
                                    gone=('gr_zaici_tz', zc_pts, zc_w, zc_h)):
                        f.goto('battle')
                    return True

                # 真实战败（前 8 格或第 9 格正式攻破失败）：退回九宫格并记录该格跳过，绝不死循环重打
                if f.in_attack_round:
                    f.lose_count += 1
                    f.in_attack_round = False
                f.round_won = False
                f.battle_retreat_counted = False
                if f.current_rc is not None:
                    f.failed_cells.add(f.current_rc)
                f.worker.message_output(
                    f'个人突破战斗失败（累计失败 {f.lose_count} 次），点击底部空白退出（跳过再次挑战）'
                )
                lose_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                if custom_click(f, name, self.GRTP_LOSE_EXIT_POS, w=140, h=18,
                                roi=lose_roi, gone=(name, pts, w, h)):
                    f.goto('main')
                return True

            # 7. 通用「点击屏幕继续」兜底（优先级别已置于失败/确认弹窗之后）
            if name == 'jixu':
                _record_win(f)
                custom_click(f, name, self.GRTP_BLANK_DISMISS_POS, w=160, h=24,
                             roi=(200, 140, 480, 420), gone=(name, pts, w, h))
                return True

            # 8. 结界详情弹窗「进攻」按钮
            if name == 'lt_jg':
                return _click_jg(f, pts, h, w)

            # 9. 未锁阵容准备按钮（保级退战阶段若已出现左上角退出箭头则直接退战）
            if name == 'zhunbei':
                if f.is_last_card and f.retreats_done < target_retreats:
                    ret_pts = _find_battle_ret(f, f._screen)
                    if ret_pts:
                        now = time.time()
                        if now - f.retreat_sent_ts >= self.GRTP_RETREAT_COOLDOWN_SEC:
                            ret_xy = action.cheat(ret_pts[0], 12, 12)
                            action.touch(ret_xy, f.worker.thread_id)
                            f.retreat_sent_ts = now
                            f.worker.message_output(
                                f'末个结界准备页直接退战（第 {f.retreats_done + 1}/{target_retreats} 次）{ret_xy}'
                            )
                        f.goto('battle')
                        return True
                f.worker.message_output('个人突破点击：准备')
                f.goto('battle')
                return None

            # 10. 个人突破九宫格主界面
            if name == 'gr_tab_geren':
                if f.state != 'main':
                    f.goto('main')
                # 暗色弹窗遮罩防护：避免在进攻弹窗/阶段达摩淡入或遮罩状态下误点底层结界卡
                bright = self._grtp_board_brightness(f._screen)
                if bright < self.GRTP_BOARD_BRIGHTNESS_MIN:
                    jg_fallback = _find_jg(f, f._screen, relaxed=True)
                    if jg_fallback is not None:
                        return _click_jg(f, jg_fallback[0], jg_fallback[1], jg_fallback[2])
                    if f.worker.sleep_fast(0.20):
                        f.stop()
                    cur = action.screenshot(f.worker.thread_id)
                    if isinstance(cur, np.ndarray):
                        jg_fallback = _find_jg(f, cur, relaxed=True)
                        if jg_fallback is not None:
                            f._screen = cur
                            return _click_jg(f, jg_fallback[0], jg_fallback[1], jg_fallback[2])
                        if self._grtp_board_brightness(cur) < self.GRTP_BOARD_BRIGHTNESS_MIN:
                            f.worker.message_output(
                                f'检测到个人突破界面暗色弹窗遮罩（亮度 {bright:.0f}），点击底部空白关闭'
                            )
                            action.touch(action.cheat(self.GRTP_BLANK_DISMISS_POS, 80, 20), f.worker.thread_id)
                            if f.worker.sleep_fast(0.20):
                                f.stop()
                    return True

                # 回到干净九宫格：结束上一轮战斗状态
                f.in_attack_round = False
                f.round_won = False
                f.battle_retreat_counted = False

                if return_on_zero and not getattr(self, 'k28_auto_grtp', True):
                    exit_reason[0] = 'user_disabled'
                    f.stop(f'满票清突破开关已关闭（本次已攻破 {f.count} 次），提前结束个人突破联动')

                if f.count >= max_wins:
                    action.alarm(2)
                    exit_reason[0] = 'max_wins'
                    f.stop(f'个人突破已达设定攻破次数上限（{f.count}/{max_wins}），脚本停止')

                tickets = self._read_grtp_tickets(f._screen, f.worker.imgs)
                if tickets is not None:
                    f.last_tickets = tickets
                    if tickets == 0:
                        if return_on_zero:
                            exit_reason[0] = 'zero_tickets'
                            f.stop(f'个人突破券已清完（0/30，本次共攻破 {f.count} 次）')
                        action.alarm(2)
                        exit_reason[0] = 'zero_tickets'
                        f.stop(f'个人突破券已耗尽（0/30，本次已攻破 {f.count} 次），脚本停止')

                cells = self._parse_grtp_board(f._screen, f.worker.imgs)
                unbroken = [cell for cell in cells if not cell['broken']]
                n_unbroken = len(unbroken)
                if n_unbroken == 0:
                    f.failed_cells.clear()
                    f.is_last_card = False
                    f.last_card_rc = None
                    f.retreats_done = 0
                    f.zero_unbroken_hits += 1
                    if f.zero_unbroken_hits <= 10:
                        if f.zero_unbroken_hits == 1:
                            f.worker.message_output('9 个结界已全部攻破，等待界面自动刷新...')
                        if f.worker.sleep_fast(0.50):
                            f.stop()
                        return True
                    path = action.save_diag(f._screen, f.worker.game_name,
                                            f.worker.thread_id, 'grtp_all_broken')
                    action.alarm(2)
                    exit_reason[0] = 'error'
                    f.stop(f'九宫格持续未检测到未突破结界，现场图已保存 {path}，脚本停止')

                f.zero_unbroken_hits = 0
                unbroken_rcs = {(c['r'], c['c']) for c in unbroken}

                if n_unbroken > 1:
                    if f.is_last_card:
                        # 上一轮第 9 个攻破后已刷新为新九宫格，清理旧轮状态
                        f.is_last_card = False
                        f.last_card_rc = None
                        f.retreats_done = 0
                        f.failed_cells.clear()
                    else:
                        f.failed_cells &= unbroken_rcs
                    candidates = [c for c in unbroken if (c['r'], c['c']) not in f.failed_cells]
                    if not candidates:
                        path = action.save_diag(f._screen, f.worker.game_name,
                                                f.worker.thread_id, 'grtp_all_failed')
                        action.alarm(2)
                        exit_reason[0] = 'error'
                        f.stop(
                            f'当前剩余 {n_unbroken} 个未突破结界均已战败（已攻破 {f.count} 次），'
                            f'现场图已保存 {path}，脚本停止'
                        )
                    target_cell = candidates[0]
                else:
                    # 场上只剩 1 个未突破结界 → 启用保级退战 N 次再攻破流程
                    last_cell = unbroken[0]
                    last_rc = (last_cell['r'], last_cell['c'])
                    if last_rc in f.failed_cells:
                        path = action.save_diag(f._screen, f.worker.game_name,
                                                f.worker.thread_id, 'grtp_last_failed')
                        action.alarm(2)
                        exit_reason[0] = 'error'
                        f.stop(
                            f'最后 1 个未突破结界（{last_rc[0] + 1}行{last_rc[1] + 1}列）攻破失败，'
                            f'现场图已保存 {path}，脚本停止'
                        )
                    f.is_last_card = True
                    if f.last_card_rc != last_rc:
                        f.last_card_rc = last_rc
                        f.retreats_done = 0
                    target_cell = last_cell

                f.current_rc = (target_cell['r'], target_cell['c'])
                ticket_txt = f' | 突破券 {tickets}/30' if tickets is not None else ''
                rem_retreat = max(0, target_retreats - f.retreats_done)
                extra_txt = (
                    f'（仅剩1个，需先退 {rem_retreat} 次再攻破）'
                    if f.is_last_card and rem_retreat > 0
                    else ('（仅剩1个，直接攻破）' if f.is_last_card else f'（剩余 {n_unbroken} 个未破）')
                )
                f.worker.message_output(
                    f'选择结界：{target_cell["r"] + 1}行{target_cell["c"] + 1}列 '
                    f'({target_cell["cx"]}, {target_cell["cy"]}){extra_txt}{ticket_txt}'
                )

                # 点击结界卡片并等待详情弹窗「进攻」按钮显现（最多 2 次防吞点）
                jg_hit = None
                last_cur = f._screen
                for _ in range(2):
                    xy = action.cheat((target_cell['cx'], target_cell['cy']), 90, 32)
                    action.touch(xy, f.worker.thread_id)
                    pop_deadline = time.time() + 0.65
                    first_pop = True
                    dimmed = False
                    while time.time() < pop_deadline:
                        if f.worker.sleep_fast(0.02 if first_pop else 0.06):
                            f.stop()
                        first_pop = False
                        cur = action.screenshot(f.worker.thread_id)
                        if not isinstance(cur, np.ndarray):
                            continue
                        last_cur = cur
                        cur_bright = self._grtp_board_brightness(cur)
                        hit = _find_jg(f, cur, relaxed=(cur_bright < self.GRTP_BOARD_BRIGHTNESS_MIN))
                        if hit is not None:
                            f._screen = cur
                            jg_hit = hit
                            break
                        if cur_bright < self.GRTP_BOARD_BRIGHTNESS_MIN and not dimmed:
                            dimmed = True
                            pop_deadline = max(pop_deadline, time.time() + 0.30)
                    if jg_hit is not None or dimmed:
                        break
                if jg_hit is not None:
                    if f.worker.sleep_fast(action.human_delay(0.04, 0.09, 0)):
                        f.stop()
                    return _click_jg(f, jg_hit[0], jg_hit[1], jg_hit[2])
                if self._grtp_board_brightness(last_cur) < self.GRTP_BOARD_BRIGHTNESS_MIN:
                    f.worker.message_output('点击结界后出现未知遮罩，先关闭遮罩重试')
                    action.touch(action.cheat(self.GRTP_BLANK_DISMISS_POS, 60, 20), f.worker.thread_id)
                    if f.worker.sleep_fast(0.20):
                        f.stop()
                else:
                    f.worker.message_output('点击结界未弹出进攻弹窗，重试')
                return True

            # 11. 处于「阴阳寮」突破页时自动切换至「个人」标签页
            if name == 'lt_tab_liao':
                if return_on_zero and not getattr(self, 'k28_auto_grtp', True):
                    exit_reason[0] = 'user_disabled'
                    f.stop('满票清突破开关已关闭，提前结束个人突破联动')
                f.worker.message_output('当前处于「阴阳寮」突破页，自动切换至「个人」标签页')
                custom_click(f, 'lt_tab_liao', self.GRTP_TAB_GEREN_POS, w=26, h=46,
                             roi=(1055, 210, 75, 230), gone=('lt_tab_liao', pts, w, h))
                return True

            # 其余通用模板（jujue）走状态机默认点击
            f.worker.message_output(f'个人突破点击：{name}({self.CLICK_NAME.get(name, name)})')
            return None

        fsm.add_state(
            'main', targets=self.GRTP_MAIN_TARGETS,
            on_match=on_match, on_frame=on_frame,
            match_mode='order', delay=(0.08, 0.16),
            no_match_sleep=(0.05, 0.10),
            verify_poll=0.06, verify_first_poll=0.01,
            verify_timeout=1.5, verify_retries=0, verify_threshold=0.025,
            diag_timeout=90,
        )
        fsm.add_state(
            'battle', targets=self.GRTP_BATTLE_TARGETS,
            on_match=on_match, on_frame=on_frame,
            match_mode='order', delay=(0.08, 0.16),
            no_match_sleep=(0.10, 0.16),
            verify_poll=0.06, verify_first_poll=0.01,
            verify_timeout=1.5, verify_retries=0, verify_threshold=0.025,
            diag_timeout=180,
        )
        fsm.run('main', max_wins)
        if not self.isRunning:
            return 'user_stop'
        return exit_reason[0]
