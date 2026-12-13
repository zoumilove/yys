# -*- coding: utf-8 -*-
"""yys/tasks/aotoNewbiePlot_func.py - 新号自动主线剧情

基于 1136×640 原生模拟器画面设计的分层优先级状态机：
  P1 高优弹窗/跳过：过场确认跳过、过场>|、对话跳过、召唤确定、小白卷轴、
                    新功能开启、任务完成、初入平安京关闭/返回
  P2 强制引导与画符：暗色教学遮罩（基础术式/选敌）、蓝色折扇引导指针（蓝金掩码）、
                    蓝符/暗符召唤斜划画符
  P3 战前与结算：战斗胜利、达摩奖励（计次）、战前准备
  P4 庭院与探索图标：双剑战斗、大眼睛调查、问号气泡、圆框「…」对话气泡
  P5 战斗中控制：自动战斗静默轮询（遇 ×1 自动切 ×2）；手动战斗冷却内尝试切自动/×2，
                若仍处于序章/第一章锁定手动状态，暗色教学遮罩点空白推进、己方回合定位
                敌方红血条点击攻击推进
  P6 无按钮对话兜底：连续 2 帧无命中且不在自动战斗中时，点击安全空白区推进早期对话与角色介绍页
"""
import time

import cv2
import numpy as np

import action


class AutoNewbiePlotMixin:
    """新号自动主线剧情"""

    CLICK_NAME = {
        'xs_close_personal': '关闭个性化内容推荐',
        'xs_cutscene_confirm': '确认跳过剧情动画',
        'xs_cutscene_skip': '跳过剧情动画',
        'xs_dialog_skip': '跳过对话',
        'xs_summon_ok': '召唤结果确定',
        'xs_xiaobai_tip': '关闭小白教学提示',
        'xs_new_feature': '关闭新功能开启弹窗',
        'xs_quest_done': '关闭任务完成横幅',
        'xs_churu_close': '关闭初入平安京弹窗',
        'xs_unlock_close': '关闭解锁弹窗',
        'xs_churu_back': '返回庭院（初入平安京）',
        'xs_open_lineup': '展开战前式神配置',
        'xs_deploy_guhuoniao': '上阵借用待宵姑获鸟',
        'xs_tingyuan_tansuo': '主线受限，进入探索升级',
        'xs_world_scroll_latest': '上滑查找最新探索章节',
        'xs_world_latest_ch': '选择最新已解锁探索章节',
        'xs_world_back_courtyard': '返回庭院检查主线解锁',
        'xs_tansuo_btn': '进入探索章节副本',
        'xs_detail_back_world': '退出章节详情返回大地图',
        'xs_explore_boss': '挑战探索章节首领',
        'xs_explore_monster': '挑战探索章节小怪',
        'xs_explore_chest': '领取探索场内宝箱',
        'xs_explore_move': '探索走廊向右寻怪',
        'xs_tut_basic_skill': '教学释放基础术式',
        'xs_tut_select_enemy': '教学选择敌方目标',
        'xs_guide_fan': '引导折扇点击',
        'xs_guide_fan_battle': '战斗引导折扇点击',
        'xs_summon_talisman': '召唤画符（蓝符）',
        'xs_summon_talisman2': '召唤画符（暗符）',
        'xs_zhunbei': '战斗准备',
        'xs_icon_fight': '进入探索战斗',
        'xs_icon_eye': '点击调查眼睛',
        'xs_icon_question': '点击问号事件',
        'xs_icon_dot': '点击剧情对话气泡',
        'xs_battle_manual': '切换自动战斗',
        'xs_battle_auto': '自动战斗中',
        'xs_battle_x1': '切换2倍速',
        'xs_manual_attack': '手动教学战攻击敌方',
        'xs_tut_dark_tip': '关闭战斗教学说明',
        'xs_idle_tap': '点击空白推进剧情',
    }

    # P1: 高优弹窗/跳过（必须优先处理，避免底层画面误触）
    # 注：xs_churu_back 放在 P2 折扇引导之后，确保 7 级初入平安京先跟折扇进「新手特权」借姑获鸟，借完再返回庭院
    XS_P1_POPUPS = (
        'xs_close_personal',
        'xs_cutscene_confirm',
        'xs_cutscene_skip',
        'xs_dialog_skip',
        'xs_summon_ok',
        'xs_xiaobai_tip',
        'xs_new_feature',
        'xs_quest_done',
        'xs_unlock_close',
        'xs_churu_close',
    )
    # 这些弹窗点击安全空白区即可关闭，不必强点文字本身
    XS_SAFE_TAP_POPUPS = frozenset({'xs_xiaobai_tip', 'xs_new_feature', 'xs_quest_done'})

    # P3: 战前与战斗结算
    XS_P3_BATTLE_EDGE = ('lt_win', 'lt_reward', 'xs_zhunbei')

    # P4: 庭院/探索世界交互图标
    XS_P4_WORLD_ICONS = ('xs_icon_fight', 'xs_icon_eye', 'xs_icon_question', 'xs_icon_dot')

    # 固定安全点击与交互坐标（1136×640 原生坐标系）
    XS_SAFE_TAP_POS = (960, 320)          # 右侧中段空白区（避开取消/再次召唤/左上返回）
    XS_SETTLE_TAP_POS = (568, 560)        # 胜利/达摩结算底部空白区
    XS_TUT_SKILL1_POS = (908, 588)        # 首次教学：基础术式技能1
    XS_TUT_ENEMY_POS = (695, 185)         # 首次教学：敌方犬神目标
    XS_LINEUP_OPEN_POS = (460, 340)       # 战前准备界面中央式神配置区
    XS_DEPLOY_CENTER_POS = (568, 320)     # 拖动待宵姑获鸟上阵的场中目标槽位
    XS_TALISMAN_SWIPE = ((465, 165), (675, 435), 450)  # 画符斜线轨迹（兼容蓝符/暗符）

    # 扇尖左上角 → 实际目标中心的经验偏移量
    XS_FAN_CLICK_OFFSET = (-15, -18)
    XS_MANUAL_TRY_CD = 6.0                # 尝试切自动/切2倍速的最小间隔（秒）
    XS_IDLE_TAP_FRAMES = 2                # 连续无命中多少帧后触发空白推进
    XS_SAME_SPOT_LIMIT = 3                # 世界图标同一点位连续点击上限（触发临时屏蔽）
    XS_BAD_SPOT_TTL = 20.0                # 临时屏蔽失效点位时长（秒）

    def _get_fan_mask(self, fan_rgb):
        """构建蓝色折扇扇尖的前景掩码（仅保留蓝扇面与金边框像素，忽略背景）。"""
        cache = getattr(self, '_xs_fan_mask_cache', None)
        if cache is not None and cache[0] == fan_rgb.shape:
            return cache[1]
        r = fan_rgb[:, :, 0].astype(np.int16)
        g = fan_rgb[:, :, 1].astype(np.int16)
        b = fan_rgb[:, :, 2].astype(np.int16)
        is_blue = (b > r + 20) & (b > 70)
        is_gold = (r > 170) & (g > 150) & (b > 80)
        mask = ((is_blue | is_gold).astype(np.uint8)) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n_lbl > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = ((lbl == best).astype(np.uint8)) * 255
        mask3 = cv2.merge([mask, mask, mask])
        self._xs_fan_mask_cache = (fan_rgb.shape, mask3)
        return mask3

    def _find_guide_fan(self, screen):
        """检测新手引导蓝色折扇指针，返回 (click_x, click_y, score, tpl_name) 或 None。

        策略：
        1. 先查战斗底部技能区裁切版 xs_guide_fan_battle（ROI 仅 316×120，耗时 <0.5ms）；
        2. 再用蓝金像素连通域在全图筛选候选区域，仅在候选局部窗口内做掩码 TM_CCOEFF_NORMED，
           消除背景干扰且单帧耗时 <5ms。
        """
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return None
        sh, sw = screen.shape[:2]
        dx, dy = self.XS_FAN_CLICK_OFFSET

        # 1) 底部战斗技能区贴边折扇（#015/#070 等）
        btpl = self.imgs.get('xs_guide_fan_battle')
        if btpl is not None and isinstance(btpl[0], np.ndarray):
            b_hit = action.locate_ordered(screen, [('xs_guide_fan_battle', btpl)], multiscale=False)
            if b_hit is not None:
                _, pts, th, tw = b_hit
                tl_x = int(pts[0] - tw // 2)
                tl_y = int(pts[1] - th // 2)
                cx = max(20, min(sw - 20, tl_x + dx))
                cy = max(20, min(sh - 20, tl_y + dy))
                return cx, cy, 1.0, 'xs_guide_fan_battle'

        # 2) 全图蓝色折扇扇尖（蓝像素候选预筛 + 掩码 RGB 匹配）
        ftpl = self.imgs.get('xs_guide_fan')
        if ftpl is None or not isinstance(ftpl[0], np.ndarray):
            return None
        fan_rgb = ftpl[0]
        thr = float(ftpl[1])
        fh, fw = fan_rgb.shape[:2]
        mask3 = self._get_fan_mask(fan_rgb)

        r = screen[:, :, 0].astype(np.int16)
        b = screen[:, :, 2].astype(np.int16)
        blue_mask = ((b > r + 22) & (b > 75)).astype(np.uint8) * 255
        blue_mask = cv2.dilate(blue_mask, np.ones((9, 9), np.uint8))
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(blue_mask)

        best_sc = -1.0
        best_tl = None
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 120:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            x0 = max(0, bx - 14)
            y0 = max(0, by - 14)
            x1 = min(sw, bx + bw + 14)
            y1 = min(sh, by + bh + 14)
            if x1 - x0 < fw or y1 - y0 < fh:
                continue
            sub = screen[y0:y1, x0:x1]
            res = cv2.matchTemplate(sub, fan_rgb, cv2.TM_CCOEFF_NORMED, mask=mask3)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if float(mx) > best_sc:
                best_sc = float(mx)
                best_tl = (x0 + loc[0], y0 + loc[1])

        if best_tl is not None and best_sc >= thr:
            cx = max(20, min(sw - 20, best_tl[0] + dx))
            cy = max(20, min(sh - 20, best_tl[1] + dy))
            return cx, cy, best_sc, 'xs_guide_fan'
        return None

    @staticmethod
    def _find_enemy_target(screen):
        """检测战斗画面上方敌方红血条，返回 (cx, cy+55) 敌方身体点击点；无红血条返回 None。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return None
        rx, ry, rw, rh = 250, 70, 700, 190
        sub = screen[ry:ry + rh, rx:rx + rw]
        # RGB 空间：红血条高 R、低 G/B
        red_mask = ((sub[:, :, 0] > 165) & (sub[:, :, 1] < 70) & (sub[:, :, 2] < 70)).astype(np.uint8) * 255
        if int(red_mask.sum()) // 255 < 35:
            return None
        red_mask = cv2.dilate(red_mask, np.ones((3, 9), np.uint8))
        n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(red_mask)
        if n_lbl <= 1:
            return None
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if int(stats[best, cv2.CC_STAT_AREA]) < 20:
            return None
        cx = int(rx + centroids[best][0])
        cy = int(ry + centroids[best][1]) + 55
        return max(120, min(1000, cx)), max(120, min(420, cy))

    @staticmethod
    def _is_spot_blocked(kind, px, py, bad_spots, now):
        """检查 (kind, px, py) 是否在临时屏蔽列表中。"""
        for bk, bx, by, exp in bad_spots:
            if exp > now and bk == kind and abs(px - bx) <= 24 and abs(py - by) <= 24:
                return True
        return False

    @staticmethod
    def _dot_patch_valid(screen, px, py, th, tw):
        """过滤暗背景屋檐等低对比度误匹配：真「…」气泡必有高亮白点与强明暗对比。"""
        sh, sw = screen.shape[:2]
        x0 = max(0, int(px) - tw // 2)
        y0 = max(0, int(py) - th // 2)
        x1 = min(sw, x0 + tw)
        y1 = min(sh, y0 + th)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return False
        patch = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        p_max = int(patch.max())
        p_min = int(patch.min())
        return p_max >= 165 and (p_max - p_min) >= 90 and float(patch.std()) >= 25.0

    @staticmethod
    def _find_latest_chapter_pos(screen):
        """在探索大地图右侧「主线」栏定位最下方（最新已解锁）章节卡片的点击坐标。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return (1020, 445)
        gray = cv2.cvtColor(screen[200:495, 942:1015], cv2.COLOR_RGB2GRAY)
        bright_per_row = (gray > 170).sum(axis=1)
        rows = np.where(bright_per_row >= 6)[0] + 200
        if len(rows) == 0:
            return (1020, 445)
        bands = []
        s = e = int(rows[0])
        for r in rows[1:]:
            if int(r) - e <= 18:
                e = int(r)
            else:
                if e - s >= 7:
                    bands.append((s, e))
                s = e = int(r)
        if e - s >= 7:
            bands.append((s, e))
        if not bands:
            return (1020, 445)
        return (1020, min(485, bands[-1][0] + 35))

    def _find_edge_dot(self, screen, bad_spots, now):
        """检测左右 56px 屏幕边缘被裁切一半的「…」气泡（仅露出 2 个白点），直接点击。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return None
        tpl = self.imgs.get('xs_icon_dot')
        if tpl is None or not isinstance(tpl[0], np.ndarray):
            return None
        tgray = cv2.cvtColor(tpl[0], cv2.COLOR_RGB2GRAY) if tpl[0].ndim == 3 else tpl[0]
        th, tw = tgray.shape[:2]
        if tw < 24:
            return None
        sgray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        y0, y1 = 120, 480
        # 右边缘露出左半 18px（实测仅露 18px 时 22px 切片会错位），左边缘露出右半 18px
        strips = (
            (tgray[:, :18], 1080, 1136),
            (tgray[:, -18:], 0, 56),
        )
        for sub_tpl, x0, x1 in strips:
            roi = sgray[y0:y1, x0:x1]
            if sub_tpl.shape[0] > roi.shape[0] or sub_tpl.shape[1] > roi.shape[1]:
                continue
            res = cv2.matchTemplate(roi, sub_tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if float(mx) < 0.84:
                continue
            px = x0 + loc[0] + sub_tpl.shape[1] // 2
            py = y0 + loc[1] + th // 2
            if self._is_spot_blocked('xs_icon_dot', px, py, bad_spots, now):
                continue
            patch = roi[loc[1]:loc[1] + th, loc[0]:loc[0] + sub_tpl.shape[1]]
            p_max, p_min = int(patch.max()), int(patch.min())
            if p_max >= 165 and (p_max - p_min) >= 90 and float(patch.std()) >= 25.0:
                return 'xs_icon_dot', [px, py], th, sub_tpl.shape[1]
        return None

    def _find_world_icon(self, screen, bad_spots, now):
        """按优先级查找庭院/探索世界图标，支持多候选跳过被屏蔽点、暗背景误匹配及边缘半气泡。"""
        multiscale = not (isinstance(screen, np.ndarray) and screen.shape[:2] == (640, 1136))
        for name in self.XS_P4_WORLD_ICONS:
            tpl = self.imgs.get(name)
            if tpl is None or not isinstance(tpl[0], np.ndarray):
                continue
            th, tw = tpl[0].shape[:2]
            pts_list = action.locate(screen, tpl, 0, multiscale=multiscale)
            for pts in pts_list:
                px, py = int(pts[0]), int(pts[1])
                if self._is_spot_blocked(name, px, py, bad_spots, now):
                    continue
                if name == 'xs_icon_dot' and not self._dot_patch_valid(screen, px, py, th, tw):
                    continue
                return name, [px, py], th, tw
        return self._find_edge_dot(screen, bad_spots, now)
    def _match_first(self, screen, names):
        """按顺序匹配一组模板（原生 1136×640 关闭多尺度），返回 (name, pts, h, w) 或 None。"""
        wants = [(n, self.imgs[n]) for n in names if n in self.imgs]
        if not wants:
            return None
        multiscale = not (isinstance(screen, np.ndarray) and screen.shape[:2] == (640, 1136))
        return action.locate_ordered(screen, wants, multiscale=multiscale)

    def _decide_newbie_action(self, screen, ctx, now=None):
        """纯决策函数：根据当前画面与轻量上下文 ctx，返回下一步动作字典。

        返回格式：
          {'action': 'click', 'kind': str, 'pos': (x, y), 'jitter': (w, h), 'delay': (lo, hi), 'score': float}
          {'action': 'swipe', 'kind': str, 'p1': (x, y), 'p2': (x, y), 'duration': int, 'delay': (lo, hi), 'score': float}
          {'action': 'wait',  'kind': str, 'delay': (lo, hi)}
        """
        if now is None:
            now = time.time()

        # ---------- P1: 高优弹窗 / 跳过 ----------
        hit = self._match_first(screen, self.XS_P1_POPUPS)
        if hit is not None:
            name, pts, h, w = hit
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if name in self.XS_SAFE_TAP_POPUPS:
                return {
                    'action': 'click', 'kind': name,
                    'pos': self.XS_SAFE_TAP_POS, 'jitter': (80, 40),
                    'delay': (0.35, 0.65),
                }
            delay = (0.6, 1.0) if name in ('xs_close_personal', 'xs_cutscene_confirm', 'xs_summon_ok', 'xs_unlock_close', 'xs_churu_close') else (0.3, 0.55)
            return {
                'action': 'click', 'kind': name,
                'pos': (int(pts[0]), int(pts[1])), 'jitter': (max(10, w), max(10, h)),
                'delay': delay,
            }

        # ---------- P1.5: 探索大地图（主线受限后直选最新章节 / 打完退回庭院复查主线） ----------
        if self._match_first(screen, ('k28_world_zhuxian',)) is not None:
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if ctx.get('just_finished_explore'):
                ctx['just_finished_explore'] = False
                ctx['world_scrolled'] = False
                return {
                    'action': 'click', 'kind': 'xs_world_back_courtyard',
                    'pos': (36, 36), 'jitter': (14, 14),
                    'delay': (0.8, 1.2),
                }
            if not ctx.get('world_scrolled'):
                ctx['world_scrolled'] = True
                return {
                    'action': 'swipe', 'kind': 'xs_world_scroll_latest',
                    'p1': (1020, 470), 'p2': (1020, 210), 'duration': 350,
                    'delay': (0.6, 0.9),
                }
            return {
                'action': 'click', 'kind': 'xs_world_latest_ch',
                'pos': self._find_latest_chapter_pos(screen), 'jitter': (40, 18),
                'delay': (0.8, 1.2),
            }

        # ---------- P1.6: 探索章节详情页（进入副本 / 打完首领后退回大地图→庭院） ----------
        tansuo_btn = self._match_first(screen, ('xs_tansuo_btn',))
        if tansuo_btn is not None:
            _, tpts, th, tw = tansuo_btn
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if ctx.get('just_finished_explore'):
                return {
                    'action': 'click', 'kind': 'xs_detail_back_world',
                    'pos': (36, 36), 'jitter': (14, 14),
                    'delay': (0.8, 1.2),
                }
            ctx['world_scrolled'] = False
            # 探索副本阵容与剧情战独立，进本重置上阵校验标记以便自动上阵待宵姑获鸟
            ctx['guhuoniao_deployed'] = False
            ctx['lineup_checked_no_borrow'] = False
            return {
                'action': 'click', 'kind': 'xs_tansuo_btn',
                'pos': (int(tpts[0]), int(tpts[1])), 'jitter': (max(16, tw), max(16, th)),
                'delay': (1.0, 1.5),
            }

        # ---------- P2: 强制引导（教学遮罩 / 折扇指针 / 召唤画符） ----------
        tut = self._match_first(screen, ('xs_tut_basic_skill', 'xs_tut_select_enemy'))
        if tut is not None:
            name, _, _, _ = tut
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            pos = self.XS_TUT_SKILL1_POS if name == 'xs_tut_basic_skill' else self.XS_TUT_ENEMY_POS
            return {
                'action': 'click', 'kind': name,
                'pos': pos, 'jitter': (28, 28),
                'delay': (0.7, 1.1),
            }

        fan = self._find_guide_fan(screen)
        if fan is not None:
            cx, cy, sc, fname = fan
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            return {
                'action': 'click', 'kind': fname,
                'pos': (cx, cy), 'jitter': (18, 18),
                'delay': (0.7, 1.1), 'score': sc,
            }

        # 折扇引导完成后，若仍在「初入平安京/唤妖借处」页面则点击左上角 < 返回庭院
        churu_back = self._match_first(screen, ('xs_churu_back',))
        if churu_back is not None:
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if self._match_first(screen, ('xs_borrow_page',)) is not None:
                ctx['need_deploy_guhuoniao'] = True
                ctx['lineup_checked_no_borrow'] = False
            return {
                'action': 'click', 'kind': 'xs_churu_back',
                'pos': (38, 36), 'jitter': (16, 16),
                'delay': (0.6, 1.0),
            }

        tal = self._match_first(screen, ('xs_summon_talisman', 'xs_summon_talisman2'))
        if tal is not None:
            name, _, _, _ = tal
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            p1, p2, dur = self.XS_TALISMAN_SWIPE
            return {
                'action': 'swipe', 'kind': name,
                'p1': p1, 'p2': p2, 'duration': dur,
                'delay': (2.5, 3.5),
            }

        # ---------- P3: 战前准备（含 7 级自动上阵待宵姑获鸟）& 战斗结算 ----------
        bedge = self._match_first(screen, self.XS_P3_BATTLE_EDGE)
        if bedge is not None:
            name, pts, h, w = bedge
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if name in ('lt_win', 'lt_reward'):
                return {
                    'action': 'click', 'kind': name,
                    'pos': self.XS_SETTLE_TAP_POS, 'jitter': (120, 36),
                    'delay': (0.8, 1.3),
                }
            # 战前准备：检查是否需要展开底栏并上阵借用的待宵姑获鸟
            deploy_open = self._match_first(screen, ('xs_deploy_all',)) is not None
            if deploy_open:
                bcard = self._match_first(screen, ('xs_borrow_card',))
                if bcard is not None:
                    _, bpts, _, _ = bcard
                    bx, by = int(bpts[0]), int(bpts[1])
                    # 检测该助战卡顶部是否已出现金双剑出战标记
                    sword_tpl = self.imgs.get('xs_deployed_sword')
                    is_deployed = False
                    if sword_tpl is not None and isinstance(sword_tpl[0], np.ndarray):
                        sw_pts = action.locate(screen, sword_tpl, 0, multiscale=False)
                        is_deployed = any(abs(int(sp[0]) - bx) <= 55 for sp in sw_pts)
                    if not is_deployed:
                        return {
                            'action': 'swipe', 'kind': 'xs_deploy_guhuoniao',
                            'p1': (min(1080, bx + 36), min(580, by + 40)),
                            'p2': self.XS_DEPLOY_CENTER_POS,
                            'duration': 450,
                            'delay': (1.0, 1.5),
                        }
                    ctx['guhuoniao_deployed'] = True
                    ctx['need_deploy_guhuoniao'] = False
                else:
                    ctx['lineup_checked_no_borrow'] = True
            elif ctx.get('need_deploy_guhuoniao') or (
                    not ctx.get('guhuoniao_deployed') and not ctx.get('lineup_checked_no_borrow')):
                return {
                    'action': 'click', 'kind': 'xs_open_lineup',
                    'pos': self.XS_LINEUP_OPEN_POS, 'jitter': (40, 30),
                    'delay': (0.8, 1.2),
                }
            # 战前准备：重置新战斗的切自动/2倍速冷却
            ctx['manual_try_ts'] = 0.0
            ctx['x1_try_ts'] = 0.0
            return {
                'action': 'click', 'kind': name,
                'pos': (int(pts[0]), int(pts[1])), 'jitter': (max(16, w), max(16, h)),
                'delay': (1.0, 1.6),
            }

        # ---------- P4: 庭院与探索世界交互图标 ----------
        # 若在探索章节副本走廊内（固定阵容锚点可见），优先清宝箱/首领/小怪
        if self._match_first(screen, ('xs_explore_anchor',)) is not None:
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            chest = self._match_first(screen, ('k28_chest',))
            if chest is not None:
                _, pts, h, w = chest
                return {
                    'action': 'click', 'kind': 'xs_explore_chest',
                    'pos': (int(pts[0]), int(pts[1])), 'jitter': (16, 16),
                    'delay': (0.8, 1.2),
                }
            boss = self._match_first(screen, ('k28_boss',))
            if boss is not None:
                _, pts, h, w = boss
                ctx['just_finished_explore'] = True
                return {
                    'action': 'click', 'kind': 'xs_explore_boss',
                    'pos': (int(pts[0]), int(pts[1])), 'jitter': (16, 16),
                    'delay': (1.2, 1.8),
                }
            if self._match_first(screen, ('k28_boss_banner',)) is not None:
                return {'action': 'wait', 'kind': 'k28_boss_banner', 'delay': (0.5, 0.8)}
            mon_tpl = self.imgs.get('k28_monster')
            if mon_tpl is not None and isinstance(mon_tpl[0], np.ndarray):
                mon_pts = action.locate(screen, mon_tpl, 0, multiscale=False)
                if mon_pts:
                    pick = self._k28_pick_monster(mon_pts)
                    if pick is not None:
                        return {
                            'action': 'click', 'kind': 'xs_explore_monster',
                            'pos': (int(pick[0]), int(pick[1])), 'jitter': (16, 16),
                            'delay': (1.2, 1.8),
                        }
            if ctx.get('just_finished_explore'):
                return {'action': 'wait', 'kind': 'xs_explore_anchor', 'delay': (0.7, 1.0)}
            return {
                'action': 'click', 'kind': 'xs_explore_move',
                'pos': (960, 420), 'jitter': (40, 24),
                'delay': (1.0, 1.4),
            }

        bad_spots = ctx.get('bad_spots', ())
        world = self._find_world_icon(screen, bad_spots, now)
        if world is not None:
            name, pts, h, w = world
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            delay = (1.2, 2.0) if name == 'xs_icon_fight' else (0.6, 1.0)
            return {
                'action': 'click', 'kind': name,
                'pos': (int(pts[0]), int(pts[1])), 'jitter': (max(12, w), max(12, h)),
                'delay': delay,
            }

        # 庭院中无主线「…」气泡与折扇引导（主线等级受限）→ 点击「探索」灯笼去打最新章节升级
        ty_ts = self._match_first(screen, ('xs_tingyuan_tansuo',))
        if ty_ts is not None:
            _, pts, h, w = ty_ts
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            ctx['just_finished_explore'] = False
            ctx['world_scrolled'] = False
            return {
                'action': 'click', 'kind': 'xs_tingyuan_tansuo',
                'pos': (int(pts[0]), int(pts[1])), 'jitter': (14, 14),
                'delay': (1.0, 1.5),
            }

        # ---------- P5: 战斗中状态（自动 / 手动 / ×1 倍速） ----------
        b_auto = self._match_first(screen, ('xs_battle_auto',))
        if b_auto is not None:
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            if now - ctx.get('x1_try_ts', 0.0) >= self.XS_MANUAL_TRY_CD:
                bx1 = self._match_first(screen, ('xs_battle_x1',))
                if bx1 is not None:
                    _, pts, h, w = bx1
                    ctx['x1_try_ts'] = now
                    return {
                        'action': 'click', 'kind': 'xs_battle_x1',
                        'pos': (int(pts[0]), int(pts[1])), 'jitter': (14, 14),
                        'delay': (0.5, 0.8),
                    }
            return {'action': 'wait', 'kind': 'xs_battle_auto', 'delay': (1.5, 2.2)}

        b_man = self._match_first(screen, ('xs_battle_manual',))
        if b_man is not None:
            ctx['idle_no_match'] = 0
            ctx['idle_tap_n'] = 0
            _, m_pts, mh, mw = b_man
            # 先在冷却外尝试切自动（第二章解锁自动后会立刻切入 xs_battle_auto）
            if now - ctx.get('manual_try_ts', 0.0) >= self.XS_MANUAL_TRY_CD:
                ctx['manual_try_ts'] = now
                return {
                    'action': 'click', 'kind': 'xs_battle_manual',
                    'pos': (int(m_pts[0]), int(m_pts[1])), 'jitter': (18, 18),
                    'delay': (0.5, 0.8),
                }
            # 顺带尝试切 2 倍速
            if now - ctx.get('x1_try_ts', 0.0) >= self.XS_MANUAL_TRY_CD:
                bx1 = self._match_first(screen, ('xs_battle_x1',))
                if bx1 is not None:
                    _, x_pts, _, _ = bx1
                    ctx['x1_try_ts'] = now
                    return {
                        'action': 'click', 'kind': 'xs_battle_x1',
                        'pos': (int(x_pts[0]), int(x_pts[1])), 'jitter': (14, 14),
                        'delay': (0.5, 0.8),
                    }
            # 序章/第一章仍锁定手动：有敌方红血条则直接点敌方释放当前技能；无红血条则为暗色讲解遮罩
            enemy_pos = self._find_enemy_target(screen)
            if enemy_pos is not None:
                return {
                    'action': 'click', 'kind': 'xs_manual_attack',
                    'pos': enemy_pos, 'jitter': (24, 24),
                    'delay': (0.9, 1.4), 'score': 1.0,
                }
            return {
                'action': 'click', 'kind': 'xs_tut_dark_tip',
                'pos': self.XS_SAFE_TAP_POS, 'jitter': (80, 40),
                'delay': (0.5, 0.8), 'score': 1.0,
            }

        # ---------- P6: 无按钮早期对话 / 角色介绍页 / 过场兜底 ----------
        ctx['idle_no_match'] = ctx.get('idle_no_match', 0) + 1
        if ctx['idle_no_match'] >= self.XS_IDLE_TAP_FRAMES:
            ctx['idle_no_match'] = 0
            return {
                'action': 'click', 'kind': 'xs_idle_tap',
                'pos': self.XS_SAFE_TAP_POS, 'jitter': (80, 40),
                'delay': (0.45, 0.75), 'score': 0.0,
            }
        return {'action': 'wait', 'kind': 'xs_idle_wait', 'delay': (0.35, 0.55)}

    def aotoNewbiePlot_func(self):
        fsm = self._new_fsm()
        fsm.native_no_multiscale = True
        fsm.poll_distract_p = 0.0
        ctx = {
            'manual_try_ts': 0.0,
            'x1_try_ts': 0.0,
            'idle_no_match': 0,
            'prev_kind': None,
            'last_wait_log': 0.0,
            'bad_spots': [],
            'last_spot': None,
            'same_spot_n': 0,
            'need_deploy_guhuoniao': False,
            'guhuoniao_deployed': False,
            'lineup_checked_no_borrow': False,
            'world_scrolled': False,
            'just_finished_explore': False,
        }

        def on_frame(f, screen):
            now = time.time()
            # 清理过期的临时屏蔽点
            if ctx['bad_spots']:
                ctx['bad_spots'] = [s for s in ctx['bad_spots'] if s[3] > now]
            decision = self._decide_newbie_action(screen, ctx, now=now)
            kind = decision['kind']
            act = decision['action']

            # 每次从非奖励切入达摩奖励结算，计一次战斗完成
            if kind == 'lt_reward' and ctx['prev_kind'] != 'lt_reward':
                f.count += 1
                f.worker.message_output(f'新手剧情完成第 {f.count} 场战斗结算')
            ctx['prev_kind'] = kind

            if act == 'wait':
                ctx['last_spot'] = None
                ctx['same_spot_n'] = 0
                if kind == 'xs_battle_auto' and now - ctx['last_wait_log'] >= 8.0:
                    f.worker.message_output('自动战斗进行中，等待结算...')
                    ctx['last_wait_log'] = now
                dlo, dhi = decision['delay']
                if f.worker.sleep_fast(action.human_delay(dlo, dhi, 0.0, (0.0, 0.0))):
                    f.stop()
                return 'plot'

            label = self.CLICK_NAME.get(kind, kind)
            if act == 'swipe':
                ctx['last_spot'] = None
                ctx['same_spot_n'] = 0
                p1, p2, dur = decision['p1'], decision['p2'], decision['duration']
                f.worker.message_output(f'{label} [{p1[0]}, {p1[1]}] -> [{p2[0]}, {p2[1]}]')
                action.swipe_xy(p1, p2, f.worker.thread_id, duration=dur)
                f.mark_clicked(kind)
            else:
                px, py = decision['pos']
                jw, jh = decision['jitter']
                # 世界图标同一点位连续点击超限 → 临时屏蔽该点避免背景误匹配死循环
                if kind in self.XS_P4_WORLD_ICONS:
                    last = ctx['last_spot']
                    if last and last[0] == kind and abs(px - last[1]) <= 18 and abs(py - last[2]) <= 18:
                        ctx['same_spot_n'] += 1
                    else:
                        ctx['last_spot'] = (kind, px, py)
                        ctx['same_spot_n'] = 1
                    if ctx['same_spot_n'] >= self.XS_SAME_SPOT_LIMIT:
                        ctx['bad_spots'].append((kind, px, py, now + self.XS_BAD_SPOT_TTL))
                        ctx['last_spot'] = None
                        ctx['same_spot_n'] = 0
                        f.worker.message_output(f'警告：{label} [{px}, {py}] 连续点击无效，临时屏蔽 {int(self.XS_BAD_SPOT_TTL)}s 并重寻目标')
                        return 'plot'
                else:
                    ctx['last_spot'] = None
                    ctx['same_spot_n'] = 0
                f.worker.message_output(f'{label} [{px}, {py}]')
                action.touch(action.cheat((px, py), jw, jh), f.worker.thread_id)
                f.mark_clicked(kind)

            if f.count >= self.cishu_max and kind == 'lt_reward':
                f.stop(f'新手主线剧情已完成目标 {f.count} 场战斗，任务结束')

            dlo, dhi = decision['delay']
            if f.worker.sleep_fast(action.human_delay(dlo, dhi, 0.02, (0.8, 1.5))):
                f.stop()
            return 'plot'

        fsm.add_state('plot', targets=[], on_frame=on_frame,
                      no_match_sleep=(0.0, 0.0), diag_timeout=None)
        fsm.run('plot', self.cishu_max)
