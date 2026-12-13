# -*- coding: utf-8 -*-
"""yys/tasks/tansuofunc.py - 探索困28单刷（全入口自适应 + 困难校验 + BOSS优先 + 右优先折返 + 可选满票自动清个人突破）"""
import time

import numpy as np

import action


class TansuoMixin:
    """4 探索困28单刷"""

    CLICK_NAME = {
        'k28_tingyuan_tansuo': '庭院探索灯笼',
        'k28_world_zhuxian': '大地图主线列表',
        'k28_world_jjtp': '结界突破入口',
        'k28_chapter28': '第二十八章',
        'k28_detail_ch28': '第二十八章标题',
        'k28_tansuo_btn': '探索',
        'k28_map_anchor': '困28地图',
        'k28_boss': '首领面灵气',
        'k28_monster': '探索小怪',
        'k28_chest': '场内宝箱',
        'k28_boss_banner': '首领出现',
    }

    # ============ 探索困28单刷 配置 ============
    # 优先级：体力/悬赏弹窗 > 开箱获得奖励 > 战斗结算 > 场内宝箱/首领出现/BOSS/小怪 > 结界突破页 > 入口导航 > 副本内巡逻
    K28_MAIN_TARGETS = [
        'notili', 'ld_xuanshang_popup', 'jujue',
        'pz_reward_popup',
        'lt_win', 'ying', 'lt_reward', 'jiangli', 'lt_lose', 'shibai', 'jixu',
        'k28_chest', 'k28_boss_banner', 'k28_boss', 'k28_monster',
        'gr_tab_geren', 'lt_tab_liao',
        'k28_tansuo_btn', 'k28_chapter28', 'k28_world_zhuxian',
        'k28_tingyuan_tansuo', 'zhunbei',
        'k28_map_anchor',
    ]
    K28_BATTLE_TARGETS = [
        'notili', 'ld_xuanshang_popup', 'jujue', 'zhunbei',
        'lt_win', 'ying', 'lt_reward', 'jiangli', 'lt_lose', 'shibai', 'jixu',
        'k28_map_anchor', 'k28_chest', 'k28_boss', 'k28_monster',
    ]
    K28_WORLD_TICKET_ROI = (652, 14, 92, 26)              # 探索大地图顶栏突破券「X/30」区域 (x, y, w, h)
    K28_DETAIL_TICKET_ROI = (825, 14, 70, 24)             # 第二十八章详情页顶栏突破券「X/30」区域 (x, y, w, h)
    K28_TICKET_FULL = 30
    K28_WORLD_JJTP_CLICK_Y_OFFSET = -25                   # 大地图底部「结界突破」文字向上偏移点圆形图标中心
    K28_WORLD_JJTP_FALLBACK_POS = (257, 592)              # 大地图底部「结界突破」圆形图标默认中心
    K28_WORLD_SWIPE_POS = (1020, 440)                     # 大地图右侧主线章节列表上滑位置
    K28_WORLD_ZHUXIAN_POS = (988, 167)                    # 大地图右侧「主线」标签中心
    K28_KUNNAN_SLICE = (275, 315, 20, 130)                # 详情页左侧「困难」按钮红度采样区 y0, y1, x0, x1
    K28_KUNNAN_RB_MIN = 45.0                              # 选中红条 R-B ~97.1，未选中 ~9.5
    K28_KUNNAN_BTN = (75, 295)                            # 详情页左侧「困难」按钮中心
    K28_DETAIL_BACK_BTN = (35, 35)                        # 详情页左上角返回大地图按钮中心
    K28_MAP_BRIGHTNESS_SLICE = (10, 60, 15, 75)           # 副本内左上角返回键亮度采样区（正常 ~104，暗色遮罩 ~26）
    K28_MAP_BRIGHTNESS_MIN = 65.0
    K28_BLANK_DISMISS_POS = (568, 595)                    # 结算页/开箱弹窗安全空白点击区
    K28_WALK_RIGHT_POS = (990, 455)                       # 走廊向右移动安全地面点击区（靠右大步推进，避开底部出战消耗条）
    K28_WALK_LEFT_POS = (300, 440)                        # 走廊向左回扫安全地面点击区（避开左侧 x<=260 图标）
    K28_CORRIDOR_ROI = (120, 120, 900, 380)               # 走廊背景+地面帧差撞墙检测区
    K28_WALK_WALL_DIFF = 0.015                            # 低于此帧差视为疑似撞墙（需连续 2 次确认防起步误判）
    K28_WALK_WALL_CONFIRM = 2                             # 连续确认撞墙次数后才掉头
    K28_WALK_RIGHT_MAX_STEPS = 6                          # 向右连续推进步数上限（主要向右走）
    K28_WALK_LEFT_MAX_STEPS = 3                           # 向左回扫兜底步数上限（回扫后迅速恢复向右）
    K28_MAX_EMPTY_WALKS = 20                              # 连续无目标巡逻上限（防卡图死循环）
    K28_MAX_CONSEC_FAILS = 3                              # 连续战败停机上限

    @classmethod
    def _k28_is_kunnan_selected(cls, screen):
        """判断第二十八章详情页左侧「困难」按钮是否处于红色高亮选中态（选中 R-B ~97，未选中 ~9.5）。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return True
        y0, y1, x0, x1 = cls.K28_KUNNAN_SLICE
        patch = screen[y0:y1, x0:x1]
        rb = float((patch[:, :, 0].astype(np.float32) - patch[:, :, 2].astype(np.float32)).mean())
        return rb >= cls.K28_KUNNAN_RB_MIN

    @classmethod
    def _k28_map_brightness(cls, screen):
        """返回困28副本左上角返回键区域平均亮度（正常 ~104，开箱获得奖励/未知弹窗暗色遮罩 ~26）。"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return 255.0
        y0, y1, x0, x1 = cls.K28_MAP_BRIGHTNESS_SLICE
        return float(screen[y0:y1, x0:x1].mean())

    @staticmethod
    def _k28_pick_monster(pts_list):
        """多只小怪同时命中时，优先从非贴边范围 [100, 1036] 选取最接近画面中心 x=568 的目标。"""
        if not pts_list:
            return None
        safe = [p for p in pts_list if 100 <= p[0] <= 1036]
        pool = safe if safe else pts_list
        return min(pool, key=lambda p: abs(p[0] - 568))

    def tansuofunc(self):
        """探索困28单刷状态机：支持庭院/大地图/28章详情/副本内/战斗/结界突破任意界面启动，
        自动校验28章与困难难度、BOSS优先打怪、走廊撞墙双向折返、连续拾取场内宝箱；
        开启「满票清突破」时，检测到突破券 30/30 自动转战个人突破清至 0/30 后返回续刷困28。"""
        auto_grtp_init = bool(getattr(self, 'k28_auto_grtp', True))
        self.message_output(
            f'探索困28单刷启动：目标 {self.cishu_max} 轮，满票自动清个人突破='
            f'{"开启" if auto_grtp_init else "关闭"}'
        )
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
            'k28_tingyuan_tansuo': 2.5,
            'k28_chapter28': 2.0,
            'k28_world_jjtp': 2.0,
            'k28_tansuo_btn': 2.5,
            'k28_boss': 2.5,
            'k28_monster': 2.5,
            'k28_map_anchor': 2.0,
            'k28_chest': 2.0,
            'pz_reward_popup': 1.5,
            'lt_win': 1.2,
            'ying': 1.2,
            'lt_reward': 1.5,
            'jiangli': 1.5,
            'jixu': 1.5,
            'lt_lose': 1.5,
            'shibai': 1.5,
            'zhunbei': 2.0,
            'ld_xuanshang_popup': 1.2,
            'jujue': 1.2,
        }
        fsm.wait_gone_interrupts = (
            'notili', 'ld_xuanshang_popup', 'jujue',
            'pz_reward_popup', 'lt_reward', 'jixu', 'k28_chest',
        )
        fsm.reuse_gone_map = {
            'lt_win': {'lt_reward', 'jiangli', 'jixu'},
            'ying': {'lt_reward', 'jiangli', 'jixu'},
            'pz_reward_popup': {'k28_chest'},
            'ld_xuanshang_popup': {
                'pz_reward_popup', 'lt_reward', 'jixu', 'k28_chest',
                'k28_boss', 'k28_monster', 'k28_tansuo_btn', 'k28_chapter28',
            },
        }
        fsm.click_delay = {
            'k28_tingyuan_tansuo': (0.5, 0.9),
            'k28_chapter28': (0.35, 0.65),
            'k28_tansuo_btn': (0.6, 1.0),
            'k28_boss': (0.4, 0.7),
            'k28_monster': (0.4, 0.7),
            'k28_chest': (0.20, 0.38),
            'pz_reward_popup': (0.12, 0.24),
            'lt_win': (0.06, 0.14),
            'ying': (0.06, 0.14),
            'lt_reward': (0.10, 0.20),
            'jiangli': (0.10, 0.20),
            'jixu': (0.10, 0.20),
            'lt_lose': (0.15, 0.30),
            'shibai': (0.15, 0.30),
            'zhunbei': (0.25, 0.50),
            'ld_xuanshang_popup': (0.10, 0.20),
            'jujue': (0.10, 0.20),
        }
        fsm._screen = None
        fsm.walk_dir = 1              # +1 向右（主方向），-1 向左（右尽头兜底回扫）
        fsm.walk_steps_in_dir = 0
        fsm.wall_hits = 0
        fsm.empty_walks = 0
        fsm.world_swipes = 0
        fsm.consec_fails = 0
        fsm.battle_fail_counted = False

        def custom_click(f, name, pos, w=30, h=30, roi=None, verify=True, gone=None,
                         timeout=1.0, retries=2):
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

        def _is_grtp_panel_open(f, screen):
            if not isinstance(screen, np.ndarray):
                return False
            ms_c = f._use_multiscale(screen)
            for k in ('gr_tab_geren', 'lt_tab_liao'):
                tpl = f._want_for(k, screen)
                if tpl is not None and action.locate(screen, tpl, 0, multiscale=ms_c):
                    return True
            return False

        def _close_grtp_panel(f):
            """点击结界突破面板右上角红「X」关闭，确认退回探索大地图。"""
            for _ in range(3):
                if not f.worker.isRunning:
                    f.stop()
                xy = action.cheat(self.GRTP_CLOSE_BTN, 20, 20)
                action.touch(xy, f.worker.thread_id)
                deadline = time.time() + 1.5
                first = True
                while time.time() < deadline:
                    if f.worker.sleep_fast(0.08 if first else 0.12):
                        f.stop()
                    first = False
                    cur = action.screenshot(f.worker.thread_id)
                    if isinstance(cur, np.ndarray) and not _is_grtp_panel_open(f, cur):
                        f._screen = cur
                        if f.worker.sleep_fast(0.25):
                            f.stop()
                        return True
            return False

        def _enter_grtp_from_world(f, screen):
            """在探索大地图点击底栏「结界突破」进入结界突破面板。"""
            jj_tpl = f._want_for('k28_world_jjtp', screen)
            pts = (action.locate(screen, jj_tpl, 0, multiscale=f._use_multiscale(screen))
                   if jj_tpl is not None else [])
            if pts:
                click_pos = (int(pts[0][0]), int(pts[0][1]) + self.K28_WORLD_JJTP_CLICK_Y_OFFSET)
                gone_info = ('k28_world_jjtp', pts[0], jj_tpl[0].shape[1], jj_tpl[0].shape[0])
            else:
                click_pos = self.K28_WORLD_JJTP_FALLBACK_POS
                gone_info = None
            ok = custom_click(f, 'k28_world_jjtp', click_pos, w=36, h=36,
                              roi=(195, 540, 120, 96), gone=gone_info, timeout=1.5)
            if ok and f.worker.sleep_fast(0.25):
                f.stop()
            return ok

        def _run_linked_grtp(f):
            """运行联动个人突破清理全部突破券，清至 0/30（或运行中关闭开关）后关闭面板返回继续刷困28。"""
            res = self._grtp_loop(float('inf'), return_on_zero=True)
            if not f.worker.isRunning or res == 'user_stop':
                f.stop()
            if res in ('zero_tickets', 'user_disabled'):
                if res == 'zero_tickets':
                    f.worker.message_output('个人突破券已清完（0/30），关闭结界突破返回继续刷困28')
                else:
                    f.worker.message_output('检测到已关闭「满票清突破」开关，退出个人突破返回继续刷困28')
                _close_grtp_panel(f)
                f.world_swipes = 0
                f.empty_walks = 0
                f.goto('main')
                return True
            f.stop('个人突破联动异常中止，探索困28同步停止')

        def _handle_settlement(f, name, pts, w, h, goto_main=False):
            if name in ('lt_lose', 'shibai'):
                if not f.battle_fail_counted:
                    f.battle_fail_counted = True
                    f.consec_fails += 1
                    f.worker.message_output(
                        f'探索困28战斗失败（连续 {f.consec_fails}/{self.K28_MAX_CONSEC_FAILS} 次）'
                    )
                if f.consec_fails >= self.K28_MAX_CONSEC_FAILS:
                    action.alarm(2)
                    f.stop(
                        f'探索困28连续失败 {f.consec_fails} 次（已完成 {f.count} 轮），脚本停止'
                    )
                ok = custom_click(f, name, self.K28_BLANK_DISMISS_POS, w=140, h=24,
                                  roi=(260, 120, 620, 480), gone=(name, pts, w, h))
                if ok and goto_main:
                    f.goto('main')
                return True
            if name in ('lt_win', 'ying'):
                f.consec_fails = 0
                f.battle_fail_counted = False
                f.worker.message_output('探索困28战斗胜利，点击继续打开达摩')
                custom_click(f, name, self.K28_BLANK_DISMISS_POS, w=140, h=24,
                             roi=(260, 80, 660, 500), gone=(name, pts, w, h))
                return True
            if name in ('lt_reward', 'jiangli', 'jixu'):
                f.consec_fails = 0
                f.battle_fail_counted = False
                f.worker.message_output('关闭探索困28战斗结算界面')
                ok = custom_click(f, name, self.K28_BLANK_DISMISS_POS, w=140, h=24,
                                  roi=(260, 140, 620, 480), gone=(name, pts, w, h))
                if ok and goto_main:
                    f.goto('main')
                return True
            return False

        def _click_corridor_enemy(f, name, target_pt):
            """点击走廊内移动中的小怪/首领：以底部静态「固定阵容」锚点消失确认真正进入战斗。
            不以移动目标自身做局部帧差（避免小怪走动造成假生效），且 retries=0 不盲点旧坐标，
            未进战时留在 main 立即重新定位最新坐标。"""
            anc_tpl = f._want_for('k28_map_anchor', f._screen)
            anc_pts = (action.locate(f._screen, anc_tpl, 0, multiscale=False)
                       if anc_tpl is not None and isinstance(f._screen, np.ndarray) else [])
            if anc_pts:
                ah, aw = anc_tpl[0].shape[:2]
                gone_info = ('k28_map_anchor', anc_pts[0], aw, ah)
            else:
                gone_info = ('k28_map_anchor', (868, 592), 84, 38)
            ok = custom_click(
                f, name, target_pt, w=28, h=28,
                roi=(795, 555, 145, 75), gone=gone_info,
                timeout=1.2, retries=0,
            )
            if ok and 'k28_map_anchor' not in f._unconfirmed:
                f.battle_fail_counted = False
                f.goto('battle')
                return True
            f.worker.message_output('点击目标未进入战斗（目标可能移位），重新定位')
            return False

        def on_frame(f, screen):
            f._screen = screen
            return None

        def on_main_match(f, name, pts, h, w, score):
            # 1. 体力不足弹窗直接报警停机
            if name == 'notili':
                action.alarm(2)
                f.stop(f'检测到体力不足弹窗（已完成 {f.count} 轮困28），脚本停止')

            # 2. 协助悬赏封印弹窗：点击右上角关闭
            if name == 'ld_xuanshang_popup':
                close_pos = (min(1120, int(pts[0]) + 142), min(620, int(pts[1]) + 17))
                f.worker.message_output(f'检测到协助悬赏封印：点击右上角关闭 {close_pos}')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, close_pos, w=24, h=24, roi=txt_roi, gone=(name, pts, w, h))
                return True
            if name == 'jujue':
                f.worker.message_output('探索困28点击：拒绝悬赏')
                return None

            # 3. 场内开箱「获得奖励」弹窗：优先级高于场内宝箱与地图锚点，点安全空白区关闭
            if name == 'pz_reward_popup':
                f.worker.message_output('关闭场内宝箱「获得奖励」弹窗')
                pop_roi = (max(0, pts[0] - w // 2 - 20), max(0, pts[1] - h // 2 - 20), w + 40, h + 40)
                custom_click(f, name, self.K28_BLANK_DISMISS_POS, w=140, h=24,
                             roi=pop_roi, gone=(name, pts, w, h))
                return True

            # 4. 战后胜利/达摩/失败结算界面
            if _handle_settlement(f, name, pts, w, h, goto_main=False):
                return True

            # 5. 副本内高优先级目标：场内宝箱 > 首领出现等待 > BOSS > 普通小怪
            if name == 'k28_chest':
                f.empty_walks = 0
                f.walk_dir = 1
                f.walk_steps_in_dir = 0
                f.wall_hits = 0
                f.worker.message_output(f'拾取场内宝箱 {pts}')
                custom_click(f, 'k28_chest', pts, w=34, h=34,
                             roi=(60, 140, 1016, 420), gone=('k28_chest', pts, w, h), timeout=1.2)
                return True

            if name == 'k28_boss_banner':
                f.empty_walks = 0
                f.worker.message_output('首领出现，等待首领现身...')
                if f.worker.sleep_fast(0.45):
                    f.stop()
                return True

            if name == 'k28_boss':
                f.empty_walks = 0
                f.walk_dir = 1
                f.walk_steps_in_dir = 0
                f.wall_hits = 0
                f.worker.message_output(f'发现首领面灵气，优先发起挑战 {pts}')
                _click_corridor_enemy(f, 'k28_boss', pts)
                return True

            if name == 'k28_monster':
                f.empty_walks = 0
                f.walk_dir = 1
                f.walk_steps_in_dir = 0
                f.wall_hits = 0
                mon_tpl = f._want_for('k28_monster', f._screen)
                all_pts = (action.locate(f._screen, mon_tpl, 0, multiscale=f._use_multiscale(f._screen))
                           if mon_tpl is not None else [])
                target_pt = self._k28_pick_monster(all_pts) or pts
                f.worker.message_output(f'挑战探索小怪 {target_pt}（视野内 {max(1, len(all_pts))} 只）')
                _click_corridor_enemy(f, 'k28_monster', target_pt)
                return True

            # 6. 结界突破界面（由满票自动切入，或直接在突破界面启动）
            if name in ('gr_tab_geren', 'lt_tab_liao'):
                auto_grtp = bool(getattr(self, 'k28_auto_grtp', True))
                if not auto_grtp:
                    f.worker.message_output('当前处于结界突破界面且已关闭满票清突破，关闭返回探索大地图')
                    _close_grtp_panel(f)
                    return True
                if (name == 'gr_tab_geren'
                        and self._grtp_board_brightness(f._screen) >= self.GRTP_BOARD_BRIGHTNESS_MIN
                        and self._read_grtp_tickets(f._screen, self.imgs) == 0):
                    f.worker.message_output('突破券已为 0/30，关闭结界突破界面返回刷困28')
                    _close_grtp_panel(f)
                    return True
                return _run_linked_grtp(f)

            # 7. 第二十八章详情页「探索」按钮
            if name == 'k28_tansuo_btn':
                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(f'探索困28已达设定轮数上限（{f.count}/{f.worker.cishu_max}），脚本停止')

                # 校验确为第二十八章，避免误进其他章节
                ch28_tpl = f._want_for('k28_detail_ch28', f._screen)
                if (ch28_tpl is not None
                        and not action.locate(f._screen, ch28_tpl, 0,
                                              multiscale=f._use_multiscale(f._screen))):
                    f.worker.message_output('当前章节详情页非第二十八章，返回探索大地图重选')
                    custom_click(f, 'k28_detail_back', self.K28_DETAIL_BACK_BTN, w=28, h=28,
                                 roi=(0, 0, 320, 80), gone=('k28_tansuo_btn', pts, w, h), timeout=1.2)
                    return True

                tickets = self._read_grtp_tickets(f._screen, self.imgs, roi=self.K28_DETAIL_TICKET_ROI)
                if (getattr(self, 'k28_auto_grtp', True)
                        and tickets is not None and tickets >= self.K28_TICKET_FULL):
                    f.worker.message_output(
                        f'详情页检测到突破券已满（{tickets}/30），返回大地图前往结界突破清理'
                    )
                    custom_click(f, 'k28_detail_back', self.K28_DETAIL_BACK_BTN, w=28, h=28,
                                 roi=(0, 0, 320, 80), gone=('k28_tansuo_btn', pts, w, h), timeout=1.2)
                    return True

                # 校验并自动切换至「困难」难度
                if not self._k28_is_kunnan_selected(f._screen):
                    f.worker.message_output('当前未选中「困难」难度，点击切换至「困难」')
                    custom_click(f, 'k28_kunnan', self.K28_KUNNAN_BTN, w=60, h=24,
                                 roi=(15, 260, 140, 70), timeout=1.0)
                    return True

                ticket_txt = f' | 突破券 {tickets}/30' if tickets is not None else ''
                if custom_click(f, 'k28_tansuo_btn', pts, w=max(24, w - 20), h=max(24, h - 20),
                                gone=('k28_tansuo_btn', pts, w, h), timeout=1.5):
                    f.count += 1
                    f.walk_dir = 1
                    f.walk_steps_in_dir = 0
                    f.wall_hits = 0
                    f.empty_walks = 0
                    f.world_swipes = 0
                    f.battle_fail_counted = False
                    f.worker.message_output(
                        f'进入困28探索：第 {f.count}/{f.worker.cishu_max} 轮{ticket_txt}'
                    )
                else:
                    f.worker.message_output('点击「探索」未生效，重试')
                return True

            # 8. 探索大地图右侧「第二十八章」
            if name == 'k28_chapter28':
                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(f'探索困28已达设定轮数上限（{f.count}/{f.worker.cishu_max}），脚本停止')

                tickets = self._read_grtp_tickets(f._screen, self.imgs, roi=self.K28_WORLD_TICKET_ROI)
                if (getattr(self, 'k28_auto_grtp', True)
                        and tickets is not None and tickets >= self.K28_TICKET_FULL):
                    f.worker.message_output(
                        f'探索大地图检测到突破券已满（{tickets}/30），点击「结界突破」清理个人突破'
                    )
                    _enter_grtp_from_world(f, f._screen)
                    return True

                f.world_swipes = 0
                ticket_txt = f'（突破券 {tickets}/30）' if tickets is not None else ''
                f.worker.message_output(f'探索大地图点击：第二十八章{ticket_txt}')
                custom_click(f, 'k28_chapter28', pts, w=max(24, w - 16), h=max(16, h - 6),
                             gone=('k28_chapter28', pts, w, h), timeout=1.2)
                return True

            # 9. 探索大地图右侧栏在视野但「第二十八章」尚未滚出
            if name == 'k28_world_zhuxian':
                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(f'探索困28已达设定轮数上限（{f.count}/{f.worker.cishu_max}），脚本停止')

                tickets = self._read_grtp_tickets(f._screen, self.imgs, roi=self.K28_WORLD_TICKET_ROI)
                if (getattr(self, 'k28_auto_grtp', True)
                        and tickets is not None and tickets >= self.K28_TICKET_FULL):
                    f.worker.message_output(
                        f'探索大地图检测到突破券已满（{tickets}/30），点击「结界突破」清理个人突破'
                    )
                    _enter_grtp_from_world(f, f._screen)
                    return True

                f.world_swipes += 1
                if f.world_swipes % 5 == 0:
                    f.worker.message_output('大地图未找到第二十八章，点击「主线」标签重置列表')
                    action.touch(action.cheat(self.K28_WORLD_ZHUXIAN_POS, 24, 14), f.worker.thread_id)
                else:
                    f.worker.message_output(f'大地图右侧列表上滑寻找第二十八章（第 {f.world_swipes} 次）')
                    action.swipe(self.K28_WORLD_SWIPE_POS, f.worker.thread_id, dy=200, duration=350)
                if f.worker.sleep_fast(0.35):
                    f.stop()
                return True

            # 10. 庭院「探索」灯笼
            if name == 'k28_tingyuan_tansuo':
                if f.count >= f.worker.cishu_max:
                    action.alarm(2)
                    f.stop(f'探索困28已达设定轮数上限（{f.count}/{f.worker.cishu_max}），脚本停止')
                f.worker.message_output('庭院点击：探索灯笼')
                return None

            # 11. 未锁阵容时的战斗准备按钮
            if name == 'zhunbei':
                f.worker.message_output('探索困28点击：准备')
                f.goto('battle')
                return None

            # 12. 困28副本内无目标（无宝箱/无BOSS/无小怪/无弹窗）→ 亮度守卫 + 双向撞墙折返巡逻
            if name == 'k28_map_anchor':
                bright = self._k28_map_brightness(f._screen)
                if bright < self.K28_MAP_BRIGHTNESS_MIN:
                    f.worker.message_output(
                        f'检测到困28副本上方存在暗色弹窗遮罩（亮度 {bright:.0f}），点击空白处关闭'
                    )
                    action.touch(action.cheat(self.K28_BLANK_DISMISS_POS, 80, 20), f.worker.thread_id)
                    if f.worker.sleep_fast(0.30):
                        f.stop()
                    return True

                if f.empty_walks >= self.K28_MAX_EMPTY_WALKS:
                    path = action.save_diag(f._screen, f.worker.game_name,
                                            f.worker.thread_id, 'k28_empty_walks')
                    action.alarm(2)
                    f.stop(
                        f'困28副本内连续巡逻 {f.empty_walks} 次未发现目标，现场图已保存 {path}，脚本停止'
                    )

                prev_scr = f._screen
                walk_pos = self.K28_WALK_RIGHT_POS if f.walk_dir > 0 else self.K28_WALK_LEFT_POS
                dir_txt = '右' if f.walk_dir > 0 else '左'
                xy = action.cheat(walk_pos, 40, 18)
                f.worker.message_output(f'副本内向{dir_txt}移动寻怪 {xy}')
                action.touch(xy, f.worker.thread_id)
                if f.worker.sleep_fast(0.75):
                    f.stop()
                after_scr = action.screenshot(f.worker.thread_id)
                f.empty_walks += 1
                f.walk_steps_in_dir += 1
                low_diff = (isinstance(after_scr, np.ndarray)
                            and action.frame_diff(prev_scr, after_scr, roi=self.K28_CORRIDOR_ROI)
                            < self.K28_WALK_WALL_DIFF)
                f.wall_hits = f.wall_hits + 1 if low_diff else 0
                max_steps = (self.K28_WALK_RIGHT_MAX_STEPS
                             if f.walk_dir > 0 else self.K28_WALK_LEFT_MAX_STEPS)
                hit_wall = f.wall_hits >= self.K28_WALK_WALL_CONFIRM
                if hit_wall or f.walk_steps_in_dir >= max_steps:
                    f.walk_dir *= -1
                    f.walk_steps_in_dir = 0
                    f.wall_hits = 0
                    new_dir_txt = '右' if f.walk_dir > 0 else '左'
                    reason = '走廊尽头' if hit_wall else '步数达上限'
                    f.worker.message_output(f'到达{reason}，调头向{new_dir_txt}继续寻怪')
                return True

            return None

        def on_battle_match(f, name, pts, h, w, score):
            if name == 'notili':
                action.alarm(2)
                f.stop(f'检测到体力不足弹窗（已完成 {f.count} 轮困28），脚本停止')
            if name == 'ld_xuanshang_popup':
                close_pos = (min(1120, int(pts[0]) + 142), min(620, int(pts[1]) + 17))
                f.worker.message_output(f'战斗中检测到协助悬赏封印：点击右上角关闭 {close_pos}')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, close_pos, w=24, h=24, roi=txt_roi, gone=(name, pts, w, h))
                return True
            if name == 'jujue':
                f.worker.message_output('战斗中点击：拒绝悬赏')
                return None
            if name == 'zhunbei':
                f.worker.message_output('探索困28战斗点击：准备')
                return None
            if _handle_settlement(f, name, pts, w, h, goto_main=True):
                return True
            if name in ('k28_map_anchor', 'k28_chest', 'k28_boss', 'k28_monster'):
                # 已返回（或仍处于）副本走廊 → 交回 main 状态处理下一目标、宝箱或巡逻
                f.goto('main')
                return True
            return None

        fsm.add_state(
            'main', targets=self.K28_MAIN_TARGETS,
            on_match=on_main_match, on_frame=on_frame,
            match_mode='order', delay=(0.12, 0.25),
            no_match_sleep=(0.12, 0.24),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=1.0, verify_retries=2, verify_threshold=0.02,
            diag_timeout=60,
        )
        fsm.add_state(
            'battle', targets=self.K28_BATTLE_TARGETS,
            on_match=on_battle_match, on_frame=on_frame,
            match_mode='order', delay=(0.10, 0.20),
            no_match_sleep=(0.35, 0.55),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=1.0, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', float('inf'))
