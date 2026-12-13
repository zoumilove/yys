# -*- coding: utf-8 -*-
"""yys/tasks/pzhjfunc.py - 牌中幻境（40格六边形棋盘解析 + BFS 最短路径探索 + 自动爬层）"""
from collections import deque

import cv2
import numpy as np

import action


class PzhjMixin:
    """7 牌中幻境"""

    CLICK_NAME = {
        'pz_entry_tingyuan': '版本活动入口',
        'pz_entry_main': '牌中幻境入口',
        'pz_board_badge': '牌中幻境棋盘',
        'pz_guide_continue': '新手引导关闭',
        'pz_battle_tiaozhan': '战斗事件挑战',
        'pz_reward_popup': '获得奖励关闭',
        'pz_next_confirm': '前往下一层确定',
    }

    # ============ 牌中幻境 配置 ============
    # 优先级：悬赏/不足弹窗 > 下一层确认 > 获得奖励/引导 > 战后结算 > 战斗事件挑战 > 准备 > 入口 > 棋盘选格
    PZHJ_MAIN_TARGETS = [
        'ld_xuanshang_popup', 'jujue', 'notili',
        'pz_next_confirm', 'pz_reward_popup', 'pz_guide_continue',
        'lt_reward', 'jixu', 'shibai',
        'pz_battle_tiaozhan', 'zhunbei',
        'pz_entry_main', 'pz_entry_tingyuan',
        'pz_board_badge',
    ]
    PZHJ_BATTLE_TARGETS = [
        'ld_xuanshang_popup', 'jujue', 'zhunbei',
        'lt_reward', 'jixu', 'shibai', 'pz_reward_popup', 'pz_board_badge',
    ]
    PZHJ_NEXT_CONFIRM_BTN = (669, 389)         # 「是否前往下一层?」黄色「确定」按钮中心
    PZHJ_BLANK_DISMISS_POS = (568, 595)        # 关闭奖励/引导/达摩结算的安全空白点击区
    PZHJ_BOARD_BADGE_SLICE = (100, 130, 26, 165)  # y0, y1, x0, x1
    PZHJ_BOARD_BRIGHTNESS_MIN = 85.0           # 正常棋盘 ~111，弹窗暗色遮罩 ~28~46
    PZHJ_TICKET_ROI = (1030, 18, 65, 24)       # 右上角门票剩余次数区域 (x, y, w, h)

    @staticmethod
    def _pzhj_cell_xy(r, c):
        """返回第 r 行（0..4）第 c 列（0..5+r）六边形格子中心坐标 (x, y)（1136x640 原生坐标）"""
        return int(round(326.5 - 50.7 * r + 101.4 * c)), int(round(244.5 + 58.0 * r))

    @staticmethod
    def _pzhj_neighbors(r, c):
        """返回六边形格子 (r, c) 在 5 行梯形棋盘（6+7+8+9+10=40 格）内的合法 6 邻接格列表"""
        res = []
        for dr, dc in ((0, -1), (0, 1), (-1, -1), (-1, 0), (1, 0), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 5 and 0 <= nc < 6 + nr:
                res.append((nr, nc))
        return res

    @classmethod
    def _pzhj_badge_brightness(cls, screen):
        """返回左上角「探索 牌中幻境」锚点区域平均亮度（无遮罩 ~111，弹窗遮罩 ~28~46）"""
        if not isinstance(screen, np.ndarray):
            return 0.0
        y0, y1, x0, x1 = cls.PZHJ_BOARD_BADGE_SLICE
        sh, sw = screen.shape[:2]
        if sh < y1 or sw < x1:
            return 0.0
        return float(screen[y0:y1, x0:x1].mean())

    @classmethod
    def _parse_pzhj_board(cls, screen, imgs):
        """解析牌中幻境 5 行共 40 格状态（输入为 RGB 图像）。
        返回 grid: dict[(r, c), str]：
          'P' 下一层传送门 / 'B' 金色宝箱 / 'R' 红色鬼手 Boss /
          'C' 插牌目标格 / 'Y' 可探索黄圈格 / '_' 已翻开空洞 / '.' 未解锁灰格
        """
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return {}
        gray_img = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)

        def _snap_matches(tpl_name, default_thr=0.78):
            tpl = imgs.get(tpl_name)
            if tpl is None or not isinstance(tpl[0], np.ndarray):
                return set()
            want_img = tpl[0]
            if want_img.ndim == 3:
                want_img = cv2.cvtColor(want_img, cv2.COLOR_RGB2GRAY)
            thr = tpl[1] if len(tpl) > 1 else default_thr
            roi = tpl[3] if len(tpl) > 3 else (60, 170, 1040, 370)
            work, offset = action._apply_roi(gray_img, want_img, roi)
            res = cv2.matchTemplate(work, want_img, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= thr)
            found = set()
            th, tw = want_img.shape[:2]
            for my, mx in zip(ys, xs):
                cx = mx + offset[0] + tw // 2
                cy = my + offset[1] + th // 2
                best = min(
                    ((r, c) for r in range(5) for c in range(6 + r)),
                    key=lambda rc: (cls._pzhj_cell_xy(*rc)[0] - cx) ** 2 + (cls._pzhj_cell_xy(*rc)[1] - cy) ** 2,
                )
                found.add(best)
            return found

        portals = _snap_matches('pz_portal', 0.78)
        chests = _snap_matches('pz_chest', 0.78)

        # 一次性转换整块棋盘区 HSV（RGB -> HSV，色相/饱和度/明度与 BGR->HSV 数学一致）
        board_hsv = cv2.cvtColor(screen[180:530, 60:1100], cv2.COLOR_RGB2HSV)

        grid = {}
        for r in range(5):
            for c in range(6 + r):
                if (r, c) in portals:
                    grid[(r, c)] = 'P'
                    continue
                if (r, c) in chests:
                    grid[(r, c)] = 'B'
                    continue
                x, y = cls._pzhj_cell_xy(r, c)
                bx, by = x - 60, y - 180

                # 1. 红色鬼手 Boss（高饱和红色像素数 >= 600；实测 2081~2109，其余 <= 174）
                uhsv = board_hsv[max(0, by - 50):by + 16, max(0, bx - 36):bx + 36]
                r_cnt = int(
                    cv2.countNonZero(cv2.inRange(uhsv, (0, 120, 110), (10, 255, 255)))
                    + cv2.countNonZero(cv2.inRange(uhsv, (168, 120, 110), (180, 255, 255)))
                )
                if r_cnt >= 600:
                    grid[(r, c)] = 'R'
                    continue

                # 2. 插牌目标格（中心偏上深色塔罗牌像素 >= 60；实测 122~383，普通格为 0）
                chsv = board_hsv[max(0, by - 26):by + 12, max(0, bx - 26):bx + 26]
                cdark = int(cv2.countNonZero(cv2.inRange(chsv, (0, 0, 0), (180, 255, 68))))
                if cdark >= 60:
                    grid[(r, c)] = 'C'
                    continue

                # 3. 可探索黄圈格（黄色符文环像素 >= 220；实测 419~544，灰/空洞为 0）
                phsv = board_hsv[max(0, by - 24):by + 24, max(0, bx - 36):bx + 36]
                y_cnt = int(cv2.countNonZero(cv2.inRange(phsv, (18, 110, 160), (35, 255, 255))))
                if y_cnt >= 220:
                    grid[(r, c)] = 'Y'
                    continue

                # 4. 空洞 vs 未解锁灰格（median(V) 免疫飞过乌鸦与下方牌尖遮挡：空洞 209~238，灰格 ~169）
                ihsv = board_hsv[max(0, by - 14):by + 14, max(0, bx - 22):bx + 22]
                med_v = float(np.median(ihsv[:, :, 2]))
                grid[(r, c)] = '_' if med_v >= 188.0 else '.'
        return grid

    @classmethod
    def _pick_pzhj_cell(cls, grid, rush_boss=True, skip_cells=None):
        """基于当前 40 格状态与 BFS 最短路径选出下一个点击格子。
        优先级：免费宝箱(B) > 下一层传送门(P) > 已邻接目标格(R/C) > 奔向目标最短路前沿黄格(Y) > 兜底黄格。
        返回 (rc, reason) 或 (None, 'none')。
        """
        if not grid:
            return None, 'none'
        skipped = set(skip_cells) if skip_cells else set()

        # 1. 已翻出的免费金色宝箱最优先（不消耗门票）
        chests = sorted(rc for rc, v in grid.items() if v == 'B' and rc not in skipped)
        if chests:
            return chests[0], 'chest'

        # 2. 「下一层」传送门立刻前往下一层
        portals = sorted(rc for rc, v in grid.items() if v == 'P' and rc not in skipped)
        if portals:
            return portals[0], 'portal'

        # 计算所有可立即点击的前沿格：所有黄圈格 + 紧邻空洞的插牌/红手格
        empties = {rc for rc, v in grid.items() if v == '_'}
        playable = {rc for rc, v in grid.items() if v == 'Y' and rc not in skipped}
        for rc, v in grid.items():
            if v in ('R', 'C') and rc not in skipped:
                if any(nb in empties for nb in cls._pzhj_neighbors(*rc)):
                    playable.add(rc)

        reds = [rc for rc, v in grid.items() if v == 'R' and rc not in skipped]
        cards = [rc for rc, v in grid.items() if v == 'C' and rc not in skipped]
        if rush_boss and reds:
            targets = set(reds)
        elif cards or reds:
            targets = set(cards + reds)
        else:
            targets = set()

        # 3. 目标格本身已解锁可直接点击
        for t in sorted(targets):
            if t in playable:
                return t, f'direct_{grid[t]}'

        # 4. 从所有目标格出发做多源 BFS，回溯找到离目标步数最少的可点前沿格
        if targets and playable:
            dist = {t: 0 for t in targets}
            q = deque(sorted(targets))
            while q:
                cur = q.popleft()
                d = dist[cur]
                for nb in cls._pzhj_neighbors(*cur):
                    if nb not in dist and grid.get(nb) != '_':
                        dist[nb] = d + 1
                        q.append(nb)
            reachable = [(dist[p], p) for p in playable if p in dist]
            if reachable:
                reachable.sort()
                best_d, best_p = reachable[0]
                return best_p, f'step_to_target(d={best_d})'

        # 5. 兜底：任意可点黄圈格
        if playable:
            return sorted(playable)[0], 'fallback_yellow'
        return None, 'none'

    @classmethod
    def _read_pzhj_tickets(cls, screen, imgs):
        """读取牌中幻境右上角剩余挑战次数（整数），无法可靠识别时返回 None。"""
        return cls._read_top_digits(screen, imgs, cls.PZHJ_TICKET_ROI)

    def pzhjfunc(self):
        """牌中幻境自动挑战：入口自适应 + 40格六边形BFS最短路探索 + 开宝箱/战斗/爬层 + 门票归零停机"""
        fsm = self._new_fsm()
        fsm.native_no_multiscale = True
        fsm.poll_distract_p = 0.0
        fsm.distract_p = 0.01
        fsm.gone_poll = 0.05
        fsm.wait_gone = {
            'pz_entry_tingyuan': 2.5,
            'pz_entry_main': 2.5,
            'pz_battle_tiaozhan': 2.5,
            'pz_next_confirm': 2.0,
            'pz_reward_popup': 1.5,
            'pz_guide_continue': 1.5,
            'lt_reward': 1.5,
            'jixu': 1.5,
            'shibai': 1.5,
            'zhunbei': 2.0,
            'ld_xuanshang_popup': 1.2,
            'jujue': 1.2,
        }
        fsm.click_delay = {
            'pz_entry_tingyuan': (0.6, 1.0),
            'pz_entry_main': (0.6, 1.0),
            'pz_battle_tiaozhan': (0.6, 1.0),
            'pz_next_confirm': (0.3, 0.5),
            'pz_reward_popup': (0.15, 0.3),
            'pz_guide_continue': (0.15, 0.3),
            'lt_reward': (0.15, 0.3),
            'jixu': (0.15, 0.3),
            'shibai': (0.2, 0.4),
            'zhunbei': (0.4, 0.7),
            'ld_xuanshang_popup': (0.2, 0.4),
            'jujue': (0.2, 0.4),
            'pz_cell': (0.25, 0.45),
        }
        fsm._screen = None
        fsm.skip_cells = set()      # 本层连续点击无反应的临时避让格
        fsm.cell_fails = {}         # rc -> 连续点击无反应次数
        fsm.floors_cleared = 0      # 本次运行累计通关层数
        fsm.chests_opened = 0       # 本次运行累计开启宝箱数
        fsm.last_tickets = None     # 最近一次读到的右上角门票数

        def custom_click(f, name, pos, w=30, h=30, roi=None, verify=True, gone=None,
                         timeout=0.75, retries=2):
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
            if f.after_click(g_name, g_pts, g_w, g_h, delay_key=name, default_delay=(0.15, 0.30)):
                f.stop()
            return True

        def _clear_cell_skips(f):
            f.skip_cells.clear()
            f.cell_fails.clear()

        def on_frame(f, screen):
            f._screen = screen
            return None

        def on_main_match(f, name, pts, h, w, score):
            # 1. 体力/门票不足弹窗直接停止并蜂鸣
            if name == 'notili':
                action.alarm(2)
                f.stop('检测到体力/门票不足弹窗，牌中幻境停止')

            # 2. 悬赏封印协作弹窗自动拒绝
            if name == 'ld_xuanshang_popup':
                f.worker.message_output('检测到悬赏封印弹窗，点击拒绝')
                custom_click(f, 'ld_xuanshang_popup', (756, 463), w=46, h=46,
                             gone=('ld_xuanshang_popup', pts, w, h))
                return True
            if name == 'jujue':
                f.worker.message_output('牌中幻境点击：拒绝悬赏')
                return None

            # 3. 「是否前往下一层?」确认弹窗 → 点击右侧黄色「确定」
            if name == 'pz_next_confirm':
                f.worker.message_output('确认前往下一层')
                if custom_click(f, 'pz_next_confirm', self.PZHJ_NEXT_CONFIRM_BTN, w=110, h=40,
                                gone=('pz_next_confirm', pts, w, h)):
                    f.floors_cleared += 1
                    _clear_cell_skips(f)
                return True

            # 4. 获得奖励横幅 / 新手引导 / 达摩结算 / 战败结算 → 点击安全空白区关闭
            if name in ('pz_reward_popup', 'pz_guide_continue', 'lt_reward', 'jixu', 'shibai'):
                if name == 'shibai':
                    f.worker.message_output('牌中幻境战斗失败，点击继续返回棋盘')
                elif name == 'pz_reward_popup':
                    f.worker.message_output('关闭「获得奖励」弹窗')
                elif name == 'pz_guide_continue':
                    f.worker.message_output('关闭新手引导提示')
                else:
                    f.worker.message_output('关闭战斗结算界面')
                custom_click(f, name, self.PZHJ_BLANK_DISMISS_POS, w=120, h=30,
                             roi=(260, 140, 620, 440), gone=(name, pts, w, h))
                return True

            # 5. 战斗事件界面「挑战 x1」按钮
            if name == 'pz_battle_tiaozhan':
                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(
                        f'牌中幻境已达设定挑战次数上限（{f.count}/{f.worker.cishu_max}，'
                        f'开宝箱 {f.chests_opened} / 过层 {f.floors_cleared}），脚本停止'
                    )
                if custom_click(f, 'pz_battle_tiaozhan', pts, w=max(20, w - 10), h=max(20, h - 10),
                                gone=('pz_battle_tiaozhan', pts, w, h), timeout=1.2):
                    f.count += 1
                    _clear_cell_skips(f)
                    f.worker.message_output(f'牌中幻境挑战：{f.count}/{f.worker.cishu_max}')
                    f.goto('battle')
                else:
                    f.worker.message_output('点击「挑战」未生效，重试')
                return True

            # 6. 未锁阵容时自动点准备 / 入口自动点击
            if name in ('zhunbei', 'pz_entry_main', 'pz_entry_tingyuan'):
                f.worker.message_output(f'牌中幻境点击：{self.CLICK_NAME.get(name, name)}')
                if name == 'zhunbei':
                    f.goto('battle')
                return None

            # 7. 牌中幻境棋盘选格探索
            if name == 'pz_board_badge':
                screen = f._screen
                if not isinstance(screen, np.ndarray):
                    return True
                # 暗色弹窗遮罩防护（防止未知弹窗覆盖时误点底层六边形格子）
                brightness = self._pzhj_badge_brightness(screen)
                if brightness < self.PZHJ_BOARD_BRIGHTNESS_MIN:
                    f.worker.message_output(
                        f'检测到棋盘上方存在暗色弹窗遮罩（亮度 {brightness:.0f}），点击空白处关闭'
                    )
                    action.touch(action.cheat(self.PZHJ_BLANK_DISMISS_POS, 80, 24), f.worker.thread_id)
                    if f.worker.sleep_fast(0.35):
                        f.stop()
                    return True

                grid = self._parse_pzhj_board(screen, self.imgs)
                tickets = self._read_pzhj_tickets(screen, self.imgs)
                if tickets is not None:
                    f.last_tickets = tickets

                rc, reason = self._pick_pzhj_cell(grid, rush_boss=True, skip_cells=f.skip_cells)
                if rc is None and f.skip_cells:
                    # 所有可点格均曾被临时跳过时重置一次重新尝试
                    _clear_cell_skips(f)
                    rc, reason = self._pick_pzhj_cell(grid, rush_boss=True)

                # 免费宝箱与下一层传送门不耗门票：无论剩余次数/上限，先领完再停
                is_free_action = reason in ('chest', 'portal')
                if not is_free_action:
                    if tickets == 0:
                        action.alarm(2)
                        f.stop(
                            f'牌中幻境剩余挑战次数为 0（已完成 {f.count} 次挑战 / '
                            f'开宝箱 {f.chests_opened} / 过层 {f.floors_cleared}），脚本停止'
                        )
                    if f.count >= f.worker.cishu_max:
                        action.alarm(2)
                        f.stop(
                            f'牌中幻境已达设定挑战次数上限（{f.count}/{f.worker.cishu_max}，'
                            f'开宝箱 {f.chests_opened} / 过层 {f.floors_cleared}），脚本停止'
                        )

                if rc is None:
                    f.worker.message_output('当前棋盘未检测到可点击格子，等待画面刷新')
                    if f.worker.sleep_fast(0.5):
                        f.stop()
                    return True

                tx, ty = self._pzhj_cell_xy(*rc)
                ticket_txt = f' | 剩余门票: {tickets}' if tickets is not None else ''
                reason_zh = {
                    'chest': '开启金色宝箱',
                    'portal': '点击「下一层」传送门',
                    'direct_R': '直击红色鬼手Boss',
                    'direct_C': '直击插牌目标格',
                    'fallback_yellow': '兜底点击黄圈格',
                }.get(reason, f'最短路探索({reason})')
                f.worker.message_output(f'牌中幻境选格 {rc} ({tx}, {ty})：{reason_zh}{ticket_txt}')

                # 以目标格为中心取 220x160 局部 ROI 做帧差验证（单格翻开 0.17~0.24，弹窗变化 0.86~0.98）
                lx = max(0, tx - 110)
                ly = max(0, ty - 80)
                cell_roi = (lx, ly, min(220, 1136 - lx), min(160, 640 - ly))
                ok = custom_click(
                    f, 'pz_cell', (tx, ty), w=30, h=20,
                    roi=cell_roi, verify=True, timeout=0.9, retries=1,
                )
                if ok:
                    f.cell_fails.pop(rc, None)
                    if reason == 'chest':
                        f.chests_opened += 1
                else:
                    fails = f.cell_fails.get(rc, 0) + 1
                    f.cell_fails[rc] = fails
                    if fails >= 2:
                        f.skip_cells.add(rc)
                        f.worker.message_output(f'格子 {rc} 连续 {fails} 次点击无反应，本层临时跳过改选次优格')
                    else:
                        f.worker.message_output(f'点击格子 {rc} 未检测到画面变化，重试')
                return True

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
                f.worker.message_output('牌中幻境战斗点击：准备')
                return None
            if name == 'pz_board_badge':
                # 已自动回到棋盘（如结算跳过或击败红手直接进入下一层）
                _clear_cell_skips(f)
                f.goto('main')
                return True
            if name in ('lt_reward', 'jixu', 'shibai', 'pz_reward_popup'):
                if name == 'shibai':
                    f.worker.message_output('牌中幻境战斗失败，点击继续')
                else:
                    f.worker.message_output('牌中幻境战斗结算，点击继续')
                custom_click(f, name, self.PZHJ_BLANK_DISMISS_POS, w=120, h=30,
                             roi=(260, 140, 620, 440), gone=(name, pts, w, h))
                _clear_cell_skips(f)
                f.goto('main')
                return True
            return None

        fsm.add_state(
            'main', targets=self.PZHJ_MAIN_TARGETS,
            on_match=on_main_match, on_frame=on_frame,
            match_mode='order', delay=(0.15, 0.30),
            no_match_sleep=(0.15, 0.30),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=45,
        )
        fsm.add_state(
            'battle', targets=self.PZHJ_BATTLE_TARGETS,
            on_match=on_battle_match, on_frame=on_frame,
            match_mode='order', delay=(0.15, 0.30),
            no_match_sleep=(0.45, 0.70),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', self.cishu_max)
