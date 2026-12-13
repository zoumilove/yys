# -*- coding: utf-8 -*-
"""yys/tasks/liaotufunc.py - 寮突破自动清理（顺序选卡 + 0/6 冷却等待 + 触底停机）"""
import random
import time

import cv2
import numpy as np

import action


class LiaotuMixin:
    """1 寮突"""

    CLICK_NAME = {
        'lt_xz': '选择',
        'lt_ks': '开始',
        'lt_jg': '进攻',
        'lt_jl': '结算',
        'lt_tab_liao': '寮突破列表',
        'lt_win': '胜利结算',
        'lt_lose': '失败结算',
        'lt_reward': '达摩奖励',
    }

    # ============ 寮突破 配置 ============
    # 优先级：悬赏弹窗 > 胜利/奖励/失败结算 > 进攻按钮 > 准备 > 寮突列表选卡
    LIAOTU_MAIN_TARGETS = [
        'ld_xuanshang_popup', 'jujue',
        'lt_win', 'lt_reward', 'lt_lose',
        'lt_jg', 'zhunbei', 'lt_tab_liao',
    ]
    LIAOTU_BATTLE_TARGETS = [
        'ld_xuanshang_popup', 'jujue', 'zhunbei',
        'lt_win', 'lt_reward', 'lt_lose',
    ]
    LIAOTU_LIST_ROI = (375, 120, 585, 460)     # 双列结界卡片可视滚动区域
    LIAOTU_COUNT_ROI = (240, 500, 42, 24)      # 左侧“击败次数: X/6”数字区域
    LIAOTU_COOLDOWN_POLL = 5.0                 # 0/6 冷却等待轮询间隔（秒）
    LIAOTU_COOLDOWN_PROBE_SEC = 120.0          # 0/6 冷却期兜底探测间隔（秒）

    @staticmethod
    def _card_name_patch(screen, col, cy):
        """提取结界卡片玩家昵称区灰度图（避开左侧头像与右侧失败箭矢），用于跨微移去重"""
        if not isinstance(screen, np.ndarray):
            return None
        sh, sw = screen.shape[:2]
        x0 = 468 if col == 0 else 768
        x1 = min(sw, x0 + 117)
        y0 = max(0, int(cy) - 38)
        y1 = min(sh, int(cy) - 10)
        if x1 - x0 < 30 or y1 - y0 < 16:
            return None
        return cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _patch_matches(patch, saved_list, threshold=0.88):
        """判断卡片昵称灰度指纹是否与已记录集合中任意卡片匹配（容忍±4px微移）"""
        if patch is None or not saved_list or float(np.std(patch)) < 3.0:
            return False
        ph, pw = patch.shape[:2]
        for ref in saved_list:
            if ref is None or ref.shape[0] < 12 or ref.shape[1] < 20:
                continue
            core = ref[4:-4, 6:-6]
            if core.shape[0] > ph or core.shape[1] > pw or float(np.std(core)) < 3.0:
                continue
            res = cv2.matchTemplate(patch, core, cv2.TM_CCOEFF_NORMED)
            if float(cv2.minMaxLoc(res)[1]) >= threshold:
                return True
        return False

    @classmethod
    def _parse_liaotu_cards(cls, screen, imgs, multiscale=False):
        """解析寮突双列结界列表，返回按从上往下、从左往右排序的完整可点击卡片列表。
        共享一次整帧灰度转换以减少 3 次重复转色开销。
        每项: {'cx', 'cy', 'col', 'medals', 'slots', 'has_fail', 'patch'}"""
        if not isinstance(screen, np.ndarray):
            return []
        screen_gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)

        def _locate_on_gray(tpl):
            if tpl is None or not isinstance(tpl[0], np.ndarray):
                return []
            want_img, thr, c_name = tpl[0], tpl[1], tpl[2]
            roi = tpl[3] if len(tpl) > 3 else None
            work, offset = action._apply_roi(screen_gray, want_img, roi)
            pts, _, _, _ = action._locate_core(work, want_img, thr, c_name, multiscale=multiscale)
            if offset != (0, 0):
                return [[x + offset[0], y + offset[1]] for x, y in pts]
            return pts

        ons = _locate_on_gray(imgs.get('lt_medal_on'))
        offs = _locate_on_gray(imgs.get('lt_medal_off'))
        fails = _locate_on_gray(imgs.get('lt_fail_mark'))
        brk_tpl = imgs.get('gr_broken')
        brokens = (
            _locate_on_gray([brk_tpl[0], min(brk_tpl[1], 0.72), brk_tpl[2], cls.LIAOTU_LIST_ROI])
            if brk_tpl is not None and isinstance(brk_tpl[0], np.ndarray) else []
        )

        slots = [(p[0], p[1], 1) for p in ons] + [(p[0], p[1], 0) for p in offs]
        clusters = []  # [col, avg_y, on_cnt, off_cnt, cnt]
        for x, y, is_on in sorted(slots, key=lambda s: (s[1], s[0])):
            col = 0 if x < 665 else 1
            hit = None
            for c in clusters:
                if c[0] == col and abs(c[1] - y) <= 18:
                    hit = c
                    break
            if hit is None:
                clusters.append([col, float(y), is_on, 1 - is_on, 1])
            else:
                n = hit[4]
                hit[1] = (hit[1] * n + y) / (n + 1)
                hit[2] += is_on
                hit[3] += (1 - is_on)
                hit[4] = n + 1

        raw_cards = []
        for col, my, on_c, off_c, total in clusters:
            # 至少检出 3 个勋章槽且位于完整可见区内，自动过滤顶部/底部半截裁切行
            if total < 3 or not (150 <= my <= 565):
                continue
            cx = 515 if col == 0 else 815
            cy = int(round(my - 24))
            has_fail = any(
                (0 if fx < 665 else 1) == col and abs(fy - (cy - 28)) <= 40
                for fx, fy in fails
            )
            is_broken = any(
                (0 if bx < 665 else 1) == col and abs(by - cy) <= 45
                for bx, by in brokens
            )
            raw_cards.append({
                'cx': cx, 'cy': cy, 'col': col,
                'medals': on_c, 'slots': total,
                'has_fail': has_fail,
                'is_broken': is_broken,
                'patch': cls._card_name_patch(screen, col, cy),
            })

        # 按行聚类（±30px 视为同一行），严格保证从上往下、同行从左往右
        raw_cards.sort(key=lambda c: c['cy'])
        rows = []
        for card in raw_cards:
            if rows and abs(card['cy'] - rows[-1][0]) <= 30:
                rows[-1][1].append(card)
            else:
                rows.append([card['cy'], [card]])
        ordered = []
        for _, row_cards in rows:
            row_cards.sort(key=lambda c: c['col'])
            ordered.extend(row_cards)
        return ordered

    def liaotufunc(self):
        fsm = self._new_fsm()
        fsm.native_no_multiscale = True
        fsm.roi_overrides = {
            'zhunbei': (850, 400, 286, 240),
            'jujue': (500, 200, 500, 360),
        }
        # 紧凑点击节拍：结合 wait_gone 消失确认与确认帧复用，杜绝多余空等
        fsm.click_delay = {
            'lt_jg': (0.05, 0.10),
            'lt_win': (0.06, 0.14),
            'lt_reward': (0.08, 0.16),
            'lt_lose': (0.08, 0.16),
            'ld_xuanshang_popup': (0.06, 0.12),
            'zhunbei': (0.08, 0.15),
        }
        fsm.wait_gone = {
            'lt_win': 1.2,
            'lt_lose': 1.2,
            'ld_xuanshang_popup': 1.2,
        }
        fsm.wait_gone_interrupts = (
            'ld_xuanshang_popup', 'jujue', 'lt_reward', 'lt_tab_liao',
        )
        # 消失帧安全复用白名单：胜利→达摩、失败→寮突列表省去额外截屏
        fsm.reuse_gone_map = {
            'lt_win': {'lt_reward', 'lt_tab_liao'},
            'lt_lose': {'lt_tab_liao'},
            'ld_xuanshang_popup': {'lt_win', 'lt_reward', 'lt_lose', 'lt_jg', 'lt_tab_liao'},
        }
        fsm.gone_poll = 0.05
        fsm.distract_p = 0.005
        fsm.distract = (0.3, 0.8)
        fsm.poll_distract_p = 0.0

        fsm._screen = None
        fsm.round_won = False
        fsm.lose_count = 0
        fsm.last_card_patch = None
        fsm.failed_patches = []
        fsm.temp_skipped = []
        fsm.consec_no_enter = 0
        fsm.bottom_hits = 0
        fsm.empty_hits = 0
        fsm.broken_recheck = 0
        fsm.cd_count_snap = None
        fsm.cd_since = 0.0

        def _is_in_battle(f, screen):
            ms = f._use_multiscale(screen)
            for k in ('ld_battle_ret', 'ld_battle_auto'):
                t = f._want_for(k, screen)
                if t is not None and action.locate(
                        screen, t, 0, multiscale=(True if k == 'ld_battle_ret' else ms)):
                    return True
            return False

        def _is_liao_broken(f, screen):
            """检测左侧寮徽章是否已盖上“已攻破”印章（整个寮突破进度达标）"""
            t = f._want_for('lt_liao_broken', screen)
            if t is None:
                return False
            return bool(action.locate(screen, t, 0, multiscale=f._use_multiscale(screen)))

        def _has_broken_stamps(f, screen):
            """检测列表可视区域是否存在单卡红“破”印章"""
            brk_tpl = f._want_for('gr_broken', screen)
            if brk_tpl is None:
                return False
            wide_tpl = [brk_tpl[0], min(brk_tpl[1], 0.72), brk_tpl[2], self.LIAOTU_LIST_ROI]
            return bool(action.locate(screen, wide_tpl, 0, multiscale=f._use_multiscale(screen)))

        def _left_panel_brightness(screen):
            """测量左侧“皮肤展示”标签区平均亮度（正常/已攻破寮均为≈145，弹窗暗色遮罩≈60）。
            避免使用寮信息底板区域：整个寮“已攻破”时该底板本身变暗(≈71)，会被误判为弹窗遮罩。"""
            if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
                return 145.0
            return float(screen[210:330, 48:82].mean())

        def _find_jg(f, screen, relaxed=False):
            """定位进攻按钮：正常用配置 ROI；relaxed=True 时放宽全屏与阈值兜底，防边缘弹窗漏检"""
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
                         timeout=0.45, retries=2):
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
                    timeout=timeout, retries=retries, poll=0.06, threshold=0.03,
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
            if not f.round_won:
                f.round_won = True
                f.count += 1
                f.last_card_patch = None
                f.worker.message_output(f'寮突胜利：{f.count}/{f.worker.cishu_max}')

        def _click_jg(f, pts, h, w):
            """点击“进攻”按钮并快速确认离开寮突界面；未进战时自动跳过或转入 0/6 冷却"""
            if f.count >= f.worker.cishu_max:
                action.touch(action.cheat((210, 260), 40, 40), f.worker.thread_id)
                f.stop('寮突破次数已达上限')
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
                tab_tpl = f._want_for('lt_tab_liao', cur)
                still_liao = (tab_tpl is not None
                              and bool(action.locate(cur, tab_tpl, 0, multiscale=ms_c)))
                if not still_liao:
                    entered = True
                    break
            if entered:
                f.consec_no_enter = 0
                f.bottom_hits = 0
                f.empty_hits = 0
                f.round_won = False
                f.mark_clicked('lt_jg')
                f.worker.message_output('已进入寮突战斗')
                f.goto('battle')
                return True
            # 未离开寮突界面：关闭残留弹窗，跳过该卡；连续 2 卡未进战则判定 0/6 冷却
            jg_tpl = f._want_for('lt_jg', last_scr)
            if (isinstance(last_scr, np.ndarray) and jg_tpl is not None
                    and action.locate(last_scr, jg_tpl, 0, multiscale=f._use_multiscale(last_scr))):
                action.touch(action.cheat((210, 260), 40, 40), f.worker.thread_id)
                if f.worker.sleep_fast(0.20):
                    f.stop()
            f.consec_no_enter += 1
            if (f.last_card_patch is not None
                    and not self._patch_matches(f.last_card_patch, f.temp_skipped)):
                f.temp_skipped.append(f.last_card_patch)
            f.last_card_patch = None
            if f.consec_no_enter >= 2:
                f.worker.message_output(
                    '连续 2 个结界点击进攻未进战，判定为击败次数耗尽（0/6 冷却中），等待恢复...')
                f.temp_skipped.clear()
                f.consec_no_enter = 0
                snap = action.screenshot(f.worker.thread_id)
                f.cd_count_snap = snap if isinstance(snap, np.ndarray) else last_scr
                f.cd_since = time.time()
                f.goto('cooldown')
            else:
                f.worker.message_output('点击进攻未进战（可能已击破或正被攻打），尝试下一个结界')
            return True

        def on_frame(f, screen):
            f._screen = screen
            ms = f._use_multiscale(screen)
            if f.state == 'cooldown':
                # 冷却期若有悬赏弹窗，留给 cooldown 的 on_match 先关弹窗，避免误判数字区帧差
                for pop_k in ('ld_xuanshang_popup', 'jujue'):
                    pt = f._want_for(pop_k, screen)
                    if pt is not None and action.locate(screen, pt, 0, multiscale=ms):
                        return None
                tab_tpl = f._want_for('lt_tab_liao', screen)
                jg_tpl = f._want_for('lt_jg', screen)
                on_clean_list = (
                    tab_tpl is not None and bool(action.locate(screen, tab_tpl, 0, multiscale=ms))
                    and not (jg_tpl is not None and action.locate(screen, jg_tpl, 0, multiscale=ms))
                )
                if on_clean_list and f.cd_count_snap is not None:
                    if action.frame_diff(f.cd_count_snap, screen, roi=self.LIAOTU_COUNT_ROI) >= 0.05:
                        f.worker.message_output('检测到击败次数恢复，结束冷却等待并继续攻打')
                        f.cd_count_snap = None
                        f.temp_skipped.clear()
                        f.consec_no_enter = 0
                        return 'main'
                if time.time() - f.cd_since >= self.LIAOTU_COOLDOWN_PROBE_SEC:
                    f.worker.message_output('冷却等待定时探测：尝试恢复攻打')
                    f.cd_since = time.time()
                    f.temp_skipped.clear()
                    f.consec_no_enter = 0
                    return 'main'
                return None
            if _is_in_battle(f, screen):
                return 'battle'
            if f.state == 'battle':
                return 'main'
            return None

        def on_match(f, name, pts, h, w, score):
            ms = f._use_multiscale(f._screen)
            # 1. 协助悬赏封印弹窗：点击右上角关闭，不拒绝也不打断流程
            if name == 'ld_xuanshang_popup':
                close_pos = (min(1120, int(pts[0]) + 142), min(620, int(pts[1]) + 17))
                f.worker.message_output(f'检测到协助悬赏封印：点击右上角关闭 {close_pos}')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, close_pos, w=24, h=24, roi=txt_roi, gone=(name, pts, w, h))
                return True

            # 2. 胜利结算页：计次并点击底部空白继续
            if name == 'lt_win':
                _record_win(f)
                win_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, (568, 595), w=160, h=24, roi=win_roi, gone=(name, pts, w, h))
                return True

            # 3. 达摩奖励结算页：若漏过胜利页则补计次，点底部空白退出
            # ROI 覆盖达摩上方掉落区与罐身，确保第 1 次点击开达摩即判定生效，不误报未生效
            if name == 'lt_reward':
                _record_win(f)
                rew_roi = (200, 140, 480, 420)
                custom_click(f, name, (568, 595), w=160, h=24, roi=rew_roi, gone=(name, pts, w, h))
                return True

            # 4. 失败结算页：永久记录该卡指纹并点击最底部“点击屏幕继续”，绝不点“再次挑战”
            if name == 'lt_lose':
                f.lose_count += 1
                f.round_won = False
                if (f.last_card_patch is not None
                        and not self._patch_matches(f.last_card_patch, f.failed_patches)):
                    f.failed_patches.append(f.last_card_patch)
                f.last_card_patch = None
                f.worker.message_output(
                    f'本次寮突失败（累计失败 {f.lose_count} 次），点击底部空白退出（跳过再次挑战）')
                lose_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, (568, 608), w=140, h=18, roi=lose_roi, gone=(name, pts, w, h))
                return True

            # 5. 结界详情弹窗“进攻”按钮（已打开弹窗时直接点击）
            if name == 'lt_jg':
                return _click_jg(f, pts, h, w)

            # 6. 寮突列表页：按从上往下、从左往右选择首个未失败且未跳过的结界；整屏无可打则下滑
            if name == 'lt_tab_liao':
                f.round_won = False
                if f.count >= f.worker.cishu_max:
                    f.stop('寮突破次数已达上限')
                # 暗色遮罩护栏：弹窗已打开时背景变暗（亮度≈57 vs 正常≈138），严禁在遮罩下选卡/误跳过
                bright = _left_panel_brightness(f._screen)
                if bright < 95.0:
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
                        if _left_panel_brightness(cur) < 95.0:
                            f.worker.message_output(
                                f'检测到寮突界面暗色弹窗遮罩（亮度 {bright:.0f}），点击左侧空白关闭')
                            action.touch(action.cheat((210, 260), 40, 40), f.worker.thread_id)
                            if f.worker.sleep_fast(0.20):
                                f.stop()
                    return True

                liao_broken = _is_liao_broken(f, f._screen)
                cards = self._parse_liaotu_cards(f._screen, f.worker.imgs, multiscale=ms)
                if not cards:
                    f.empty_hits += 1
                    if liao_broken and f.empty_hits >= 2 and _has_broken_stamps(f, f._screen):
                        path = action.save_diag(f._screen, f.worker.game_name,
                                                f.worker.thread_id, 'liaotu_all_broken')
                        f.worker.message_output(
                            f'检测到整个寮已攻破且当前无可击破结界，现场图已保存 {path}，脚本停止')
                        action.alarm(2)
                        f.stop()
                    # 刚打完返回列表时服务端刷新/动画回弹可能耗时 1~3 秒，切忌 0.35s 过早停机
                    if f.empty_hits <= 6:
                        if f.empty_hits == 1:
                            f.worker.message_output('等待寮突破列表刷新加载...')
                        if f.worker.sleep_fast(0.60):
                            f.stop()
                        return True
                    # 连续 ~3.6s 仍无完整卡片：尝试向上滑动一次（防打完最底行后视口停在空白区，上方仍有结界）
                    if f.empty_hits == 7:
                        f.worker.message_output('当前视口未检测到结界卡片，尝试向上滑动查看上方列表')
                        action.swipe(
                            (520 + random.randint(-25, 25), 220 + random.randint(-15, 15)),
                            f.worker.thread_id, -(320 + random.randint(-20, 20)), duration=520)
                        if f.worker.sleep_fast(0.55):
                            f.stop()
                        return True
                    path = action.save_diag(f._screen, f.worker.game_name,
                                            f.worker.thread_id, 'liaotu_empty')
                    reason = '整个寮已攻破且列表无可攻打结界' if liao_broken else '寮突破列表持续无可攻打结界（可能已全部击破）'
                    f.worker.message_output(
                        f'{reason}，现场图已保存 {path}，脚本停止')
                    action.alarm(2)
                    f.stop()
                f.empty_hits = 0

                target_card = None
                n_broken = 0
                n_fail = 0
                n_temp = 0
                for c in cards:
                    if c.get('is_broken'):
                        n_broken += 1
                        continue
                    if c['has_fail'] or self._patch_matches(c['patch'], f.failed_patches):
                        n_fail += 1
                        continue
                    if self._patch_matches(c['patch'], f.temp_skipped):
                        n_temp += 1
                        continue
                    target_card = c
                    break

                if target_card is not None:
                    f.bottom_hits = 0
                    f.broken_recheck = 0
                    f.last_card_patch = target_card['patch']
                    col_txt = '左列' if target_card['col'] == 0 else '右列'
                    f.worker.message_output(
                        f'选择结界：{col_txt} {target_card["medals"]}勋章 '
                        f'({target_card["cx"]}, {target_card["cy"]})')
                    # 最多点击 2 次（防转场/惯性吞首点），命中“进攻”立即衔接点击
                    jg_hit = None
                    last_cur = f._screen
                    for tap_idx in range(2):
                        xy = action.cheat((target_card['cx'], target_card['cy']), 100, 32)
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
                            cur_bright = _left_panel_brightness(cur)
                            hit = _find_jg(f, cur, relaxed=(cur_bright < 95.0))
                            if hit is not None:
                                f._screen = cur
                                jg_hit = hit
                                break
                            if cur_bright < 95.0 and not dimmed:
                                # 画面已变暗说明弹窗正在淡入：延长 0.30s 等待按钮显现，不再二次点击把弹窗点关
                                dimmed = True
                                pop_deadline = max(pop_deadline, time.time() + 0.30)
                        if jg_hit is not None or dimmed:
                            break
                    if jg_hit is not None:
                        if f.worker.sleep_fast(action.human_delay(0.04, 0.09, 0)):
                            f.stop()
                        return _click_jg(f, jg_hit[0], jg_hit[1], jg_hit[2])
                    # 若画面变暗但仍未见进攻按钮，先关掉残留弹窗，避免连锁误跳后续卡片
                    last_bright = _left_panel_brightness(last_cur)
                    jg_tpl = f._want_for('lt_jg', last_cur)
                    jg_sc = (action.locate_scores(last_cur, [('lt_jg', [jg_tpl[0], jg_tpl[1], jg_tpl[2], None])]).get('lt_jg', 0.0)
                             if jg_tpl is not None and isinstance(last_cur, np.ndarray) else 0.0)
                    if last_bright < 95.0:
                        f.worker.message_output(
                            f'点击结界后出现未知遮罩（亮度 {last_bright:.0f}，lt_jg得分 {jg_sc:.2f}），先关闭遮罩重试')
                        action.touch(action.cheat((210, 260), 40, 40), f.worker.thread_id)
                        if f.worker.sleep_fast(0.20):
                            f.stop()
                        f.last_card_patch = None
                        return True
                    f.worker.message_output(
                        f'点击结界未弹出进攻弹窗（亮度 {last_bright:.0f}，lt_jg得分 {jg_sc:.2f}），跳过该结界')
                    if (target_card['patch'] is not None
                            and not self._patch_matches(target_card['patch'], f.temp_skipped)):
                        f.temp_skipped.append(target_card['patch'])
                    f.last_card_patch = None
                    return True

                # 整个寮已攻破且当前屏已出现已击破结界、无剩余可击破目标：直接停止（若有临时跳过卡先复查 1 次）
                if liao_broken and n_broken > 0:
                    if n_temp > 0 and f.broken_recheck < 1:
                        f.broken_recheck += 1
                        f.temp_skipped.clear()
                        f.worker.message_output(
                            f'整个寮已攻破，等待 1.5s 复查 {n_temp} 个临时跳过结界...')
                        if f.worker.sleep_fast(1.5):
                            f.stop()
                        return True
                    path = action.save_diag(f._screen, f.worker.game_name,
                                            f.worker.thread_id, 'liaotu_all_broken')
                    f.worker.message_output(
                        f'整个寮已攻破且已无可击破结界（已破 {n_broken}，失败 {n_fail}，临时跳过 {n_temp}），'
                        f'现场图已保存 {path}，脚本停止')
                    action.alarm(2)
                    f.stop()

                # 当前屏所有结界均不可攻打 → 匀速下滑寻找新结界（起点落在左列卡片内，避开列间缝隙）
                f.worker.message_output(
                    f'当前屏 {len(cards)} 个结界均不可攻打（已破 {n_broken}，失败 {n_fail}，临时跳过 {n_temp}），向下滑动列表')
                before = f._screen
                sx = 520 + random.randint(-25, 25)
                sy = 505 + random.randint(-15, 15)
                dy = 330 + random.randint(-20, 20)
                dur = 520 + random.randint(-40, 60)
                action.swipe((sx, sy), f.worker.thread_id, dy, duration=dur)
                if f.worker.sleep_fast(0.35):
                    f.stop()
                after = action.screenshot(f.worker.thread_id)
                if isinstance(after, np.ndarray):
                    diff = action.frame_diff(before, after, roi=self.LIAOTU_LIST_ROI)
                    if diff < 0.015:
                        f.bottom_hits += 1
                        f.worker.message_output(f'列表滑动无变化（第 {f.bottom_hits}/2 次触底检测）')
                        if f.bottom_hits >= 2:
                            path = action.save_diag(after, f.worker.game_name,
                                                    f.worker.thread_id, 'liaotu_bottom')
                            msg = (
                                f'整个寮已攻破且已滑至列表底部无可攻打结界，现场图已保存 {path}，脚本停止'
                                if liao_broken else
                                f'已滑至寮突破列表底部且无可攻打结界，现场图已保存 {path}，脚本停止'
                            )
                            f.worker.message_output(msg)
                            action.alarm(2)
                            f.stop()
                    else:
                        f.bottom_hits = 0
                return True

            # 其余通用模板（jujue / zhunbei）走状态机默认点击
            f.worker.message_output(f'寮突点击：{name}({self.CLICK_NAME.get(name, name)})')
            return None

        fsm.add_state('main', targets=self.LIAOTU_MAIN_TARGETS, on_match=on_match,
                      on_frame=on_frame, match_mode='order',
                      delay=(0.08, 0.16), no_match_sleep=(0.05, 0.10),
                      verify_poll=0.06, verify_first_poll=0.01,
                      verify_timeout=1.5, verify_retries=0, verify_threshold=0.03,
                      diag_timeout=90)
        fsm.add_state('battle', targets=self.LIAOTU_BATTLE_TARGETS, on_match=on_match,
                      on_frame=on_frame, match_mode='order',
                      delay=(0.08, 0.16), no_match_sleep=(0.10, 0.16),
                      verify_poll=0.06, verify_first_poll=0.01,
                      verify_timeout=1.5, verify_retries=0, verify_threshold=0.03,
                      diag_timeout=180)
        fsm.add_state('cooldown', targets=['ld_xuanshang_popup', 'jujue'], on_match=on_match,
                      on_frame=on_frame, match_mode='order',
                      delay=(0.08, 0.16),
                      no_match_sleep=(self.LIAOTU_COOLDOWN_POLL, self.LIAOTU_COOLDOWN_POLL),
                      verify_poll=0.06, verify_first_poll=0.01,
                      verify_timeout=1.5, verify_retries=0, verify_threshold=0.03,
                      diag_timeout=None)
        fsm.run('main', self.cishu_max)
