# -*- coding: utf-8 -*-
"""yys/tasks/liudaofunc.py - 六道之门（净佛刹）自动刷本"""
import random
import time

import numpy as np

import action


class LiudaoMixin:
    """6 六道之门(净佛刹)"""

    CLICK_NAME = {
        'ld_kaiqi_entry': '六道入口开启',
        'ld_queding': '试炼式神确定',
        'ld_kaiqi_start': '六道编队开启(x60)',
        'ld_xuanze_faqi': '法器随机选择',
        'ld_xuanze_skill': '技能选择',
        'ld_map_cuilian': '淬炼之屿',
        'ld_map_shenmi': '神秘之屿',
        'ld_map_ningxi': '宁息之屿',
        'ld_map_aozhan': '鏖战之屿',
        'ld_map_hundun': '混沌之屿',
        'ld_title_shenmi': '神秘之屿返回',
        'ld_putong': '普通怪',
        'ld_jingying': '精英怪',
        'ld_tiaozhan': '挑战',
        'ld_chongxin_tz': '重新挑战',
        'ld_huanxi_popup': '唤息弹窗取消',
        'ld_buy_popup': '购买弹窗取消',
        'ld_xuanshang_popup': '悬赏封印关闭',
        'ld_retreat_popup': '退战弹窗',
        'ld_popup_queren': '弹窗确认',
        'ld_likai': '离开',
        'ld_jiangli': '获得奖励关闭',
        'ld_end_shiyong': '万相赐福使用',
        'ld_end_jiangli': '结算奖励',
        'ld_end_ji': '结算退出',
        'ld_end_stat': '结算退出',
    }

    # ============ 六道之门（净佛刹）配置 ============
    # 优先级：系统/弹窗(唤息取消优先于通用确认) > 关底结算 > 战后弹窗/选择 > 岛内操作 > 选岛(淬炼>神秘>宁息>鏖战>混沌) > 开局三步
    LIUDAO_TARGETS = [
        'notili', 'ld_xuanshang_popup', 'jujue', 'ld_huanxi_popup', 'ld_buy_popup', 'ld_retreat_popup',
        'ld_chongxin_tz', 'ld_popup_queren',
        'ld_end_shiyong', 'ld_end_jiangli', 'ld_end_ji', 'ld_end_stat',
        'ld_jiangli',
        'ld_xuanze_faqi', 'ld_xuanze_skill',
        'ld_likai', 'ld_tiaozhan', 'ld_jingying', 'ld_putong', 'ld_title_shenmi',
        'ld_map_cuilian', 'ld_map_shenmi', 'ld_map_ningxi', 'ld_map_aozhan', 'ld_map_hundun',
        'ld_kaiqi_start', 'ld_queding', 'ld_kaiqi_entry',
        'zhunbei',
    ]
    # 单场战斗连续重新挑战上限（覆盖战败重打与阵亡退战重打；达上限后停止脚本并蜂鸣）
    LIUDAO_MAX_BATTLE_RETRIES = 10

    def liudaofunc(self):
        fsm = self._new_fsm()
        # 提速节拍：点击生效后先等待按钮在原位消失（wait_gone），再加紧凑缓冲（click_delay）。
        # 非重叠按钮确认消失后即可快速衔接，右下角重叠敏感按钮（离开/唤息、开启/确定）保留更稳的缓冲
        fsm.click_delay = {
            'ld_kaiqi_entry': (0.18, 0.28),
            'ld_queding': (0.18, 0.28),
            'ld_kaiqi_start': (0.20, 0.32),
            'ld_xuanze_faqi': (0.05, 0.12),
            'ld_xuanze_skill': (0.05, 0.12),
            'ld_map_cuilian': (0.08, 0.15),
            'ld_map_shenmi': (0.08, 0.15),
            'ld_map_ningxi': (0.15, 0.25),
            'ld_map_aozhan': (0.08, 0.15),
            'ld_map_hundun': (0.08, 0.15),
            'ld_title_shenmi': (0.08, 0.15),
            'ld_putong': (0.05, 0.12),
            'ld_jingying': (0.05, 0.12),
            'ld_tiaozhan': (0.15, 0.25),
            'ld_tiaozhan_mark': (0.10, 0.18),
            'ld_chongxin_tz': (0.15, 0.25),
            'ld_likai': (0.20, 0.32),
            'ld_huanxi_popup': (0.10, 0.18),
            'ld_xuanshang_popup': (0.10, 0.18),
            'ld_buy_popup': (0.10, 0.18),
            'ld_retreat_popup': (0.12, 0.22),
            'ld_popup_queren': (0.08, 0.15),
            'ld_jiangli': (0.05, 0.12),
            'ld_end_shiyong': (0.35, 0.55),
            'ld_end_jiangli': (0.12, 0.20),
            'ld_end_ji': (0.10, 0.18),
            'ld_end_stat': (0.10, 0.18),
            'zhunbei': (0.15, 0.25),
        }
        # 点击后等待按钮在原位消失的超时（秒）：配合融合验证，避免未生效时无谓空等 3 秒
        fsm.wait_gone = {
            'ld_kaiqi_entry': 1.5, 'ld_queding': 1.5, 'ld_kaiqi_start': 1.8,
            'ld_xuanze_faqi': 1.2, 'ld_xuanze_skill': 1.2,
            'ld_map_cuilian': 2.0, 'ld_map_shenmi': 2.0, 'ld_map_ningxi': 2.0,
            'ld_map_aozhan': 2.0, 'ld_map_hundun': 2.0,
            'ld_title_shenmi': 1.5, 'ld_putong': 1.2, 'ld_jingying': 1.2,
            'ld_tiaozhan': 1.8, 'ld_chongxin_tz': 1.8, 'ld_likai': 1.8,
            'ld_huanxi_popup': 1.2, 'ld_xuanshang_popup': 1.2, 'ld_buy_popup': 1.2, 'ld_retreat_popup': 1.5, 'ld_popup_queren': 1.2,
            'ld_jiangli': 1.2, 'ld_end_shiyong': 1.5, 'ld_end_jiangli': 1.2, 'ld_end_ji': 1.5, 'ld_end_stat': 1.5,
        }
        # 暗色遮罩弹窗中断：点击离开/开启弹出确认窗、悬赏/购买/退战/赐福弹窗或体力弹窗时立刻结束 _wait_gone，避免白等
        fsm.wait_gone_interrupts = (
            'ld_xuanshang_popup', 'ld_huanxi_popup', 'ld_buy_popup', 'ld_retreat_popup',
            'ld_end_shiyong', 'ld_popup_queren', 'notili', 'jujue',
        )
        # 未确认消失时禁止重戳的冷却：覆盖位置重叠风险按钮（离开/唤息、开局右下三步）、万相赐福与选岛飞入动画（防补点砸中宁息商品卡）
        fsm.reclick_cd = {
            'ld_likai': 2.0, 'ld_kaiqi_entry': 1.2,
            'ld_queding': 1.2, 'ld_kaiqi_start': 1.5,
            'ld_end_shiyong': 1.5,
            'ld_map_cuilian': 2.0, 'ld_map_shenmi': 2.0, 'ld_map_ningxi': 2.0,
            'ld_map_aozhan': 2.0, 'ld_map_hundun': 2.0,
        }
        # 六道专属 ROI 覆盖（仅 1136x640 原生画面生效，不影响御魂/探索等其他模式）
        fsm.roi_overrides = {
            'zhunbei': (850, 400, 286, 240),
            'notili': (250, 120, 640, 400),
            'jujue': (500, 200, 500, 360),
        }
        fsm.native_no_multiscale = True
        # 消失帧安全复用白名单：严格限定安全下一目标，绝不包含弹窗关闭/结算卷轴或 ld_likai 等重叠敏感按钮
        _map_targets = {
            'ld_map_cuilian', 'ld_map_shenmi', 'ld_map_ningxi',
            'ld_map_aozhan', 'ld_map_hundun',
        }
        fsm.reuse_gone_map = {
            'ld_putong': {'ld_tiaozhan'},
            'ld_jingying': {'ld_tiaozhan'},
            'ld_xuanze_faqi': {'ld_xuanze_skill'},
            'ld_xuanze_skill': _map_targets | {'ld_jiangli'},
            'ld_jiangli': _map_targets | {'ld_xuanze_skill'},
        }
        # 六道节奏紧凑：点击后分心长停顿降为 1% 且更短，无匹配轮询不额外分心（消除战斗结束检测卡顿）
        fsm.distract_p = 0.01
        fsm.distract = (0.5, 1.5)
        fsm.poll_distract_p = 0.0
        fsm._screen = None
        # 混沌精英与鏖战小怪开局标记状态：命中怪物 → 点挑战进战 → 检测到战斗图标后点击最中间小怪标红标（关底Boss不标）
        fsm.pending_mark = ''
        fsm.pending_mark_ts = 0.0
        fsm.in_mark_battle = ''
        fsm.need_mark_mid = False
        MID_MOB_POS = (548, 235)      # 敌方前排最中间小怪胸口（避开后排主怪与我方中位）
        SAFE_BLANK_POS = (568, 618)   # 底部安全空白恢复位（避开 04_选择 2 号禁选位 y<=566 与右下离开/唤息）
        BATTLE_RET_POS = (33, 29)     # 战斗界面左上角返回箭头中心
        RETREAT_COOLDOWN_SEC = 2.5    # 点完左上角返回后的防连点冷却
        fsm.battle_retries = 0        # 当前单场战斗已执行的重新挑战次数（胜利后清零）
        fsm.retreat_pending_reenter = False  # 已触发退战，下次进入挑战/重新挑战视为同一场重试
        fsm.retreat_sent_ts = 0.0     # 上次点击左上角返回的时间戳
        # 单轮耗时统计
        fsm.round_start_ts = None
        fsm.round_done = 0
        fsm.round_total_sec = 0.0

        def _fmt_dur(sec):
            sec = max(0.0, float(sec))
            if sec >= 60:
                m, s = divmod(int(round(sec)), 60)
                return f'{m}分{s:02d}秒'
            return f'{sec:.1f}秒'

        def _finish_round(f):
            if f.round_start_ts is None:
                return
            cost = time.time() - f.round_start_ts
            f.round_start_ts = None
            f.round_done += 1
            f.round_total_sec += cost
            if f.round_done >= 2:
                avg = f.round_total_sec / f.round_done
                f.worker.message_output(
                    f'本轮（第{f.round_done}轮）完成，耗时 {_fmt_dur(cost)}（平均 {_fmt_dur(avg)}）')
            else:
                f.worker.message_output(f'本轮（第{f.round_done}轮）完成，耗时 {_fmt_dur(cost)}')

        def _pick_first_or_third(all_pts, fallback):
            """三选一仅在 1 号（左）与 3 号（右）之间随机选，排除 2 号（居中 x≈569）"""
            pts_list = sorted(all_pts, key=lambda p: p[0]) if all_pts else [fallback]
            if len(pts_list) >= 3:
                pool = [pts_list[0], pts_list[-1]]
            else:
                edge = [p for p in pts_list if not (450 < p[0] < 700)]
                pool = edge if edge else pts_list
            return random.choice(pool)

        def _monster_click_and_roi(tag_pos):
            """由名牌顶端“普通/精英”坐标推算怪物本体点击位，并返回静态名牌文字局部 ROI。
            名牌始终挂在怪物模型左上方，往右下偏移 (+85, +85) 落在怪物胸腹中心，
            验证区域仍监控相对静止的名牌顶端，避免被怪物自身呼吸晃动误判生效。"""
            tx, ty = int(tag_pos[0]), int(tag_pos[1])
            body = (min(1060, tx + 85), min(520, ty + 85))
            tag_roi = (max(0, tx - 25), max(0, ty - 25), 50, 50)
            return body, tag_roi

        def custom_click(f, name, pos, w=30, h=30, roi=None, verify=True, gone=None):
            """执行自定义位置点击（用于多目标随机/最右选点、返回箭头、空白关闭、结算点击）。
            gone=(模板名, 命中坐标, 宽, 高)：生效后等待该模板在原位消失再短缓冲"""
            if gone is not None and f.reclick_blocked(gone[0]):
                if f.worker.sleep_fast(f.gone_poll):
                    f.stop()
                return False
            f.slow_poll = False
            xy = action.cheat(pos, w, h)
            action.pop_verify_frame(f.worker.thread_id)
            if verify:
                # 严禁回退全屏帧差（3D 场景云雾/呼吸/公告会导致点空也误判生效）
                if roi is None:
                    rx = max(0, int(pos[0]) - w // 2 - 20)
                    ry = max(0, int(pos[1]) - h // 2 - 20)
                    roi = (rx, ry, w + 40, h + 40)
                gw = (f._gone_want(gone[0], gone[1], f._screen.shape)
                      if gone is not None and isinstance(f._screen, np.ndarray) else None)
                ok = action.click_and_verify(
                    xy, f.worker.thread_id, f._screen, roi=roi,
                    timeout=1.5, retries=0, poll=0.10, threshold=0.03,
                    interrupt=lambda: not f.worker.isRunning,
                    first_poll=0.02, gone_want=gw)
                if not f.worker.isRunning:
                    f.stop()
                if not ok:
                    f.record_click_fail(name, f._screen)
                    f.stuck_fails = f.stuck_fails + 1 if name == f.last_fail else 1
                    f.last_fail = name
                    if f.stuck_fails >= 5:
                        f.worker.message_output(f'警告：连续{f.stuck_fails}次点击{name}无效，点击空白尝试恢复')
                        action.touch(action.cheat(SAFE_BLANK_POS, 80, 14), f.worker.thread_id)
                        f.stuck_fails = 0
                        f.last_fail = None
                        if f.worker.sleep_fast(1.2):
                            f.stop()
                    else:
                        f.worker.message_output(f'点击 {name} 未生效（画面无变化），重试')
                    return False
            else:
                action.touch(xy, f.worker.thread_id)
            g_name, g_pts, g_w, g_h = gone if gone is not None else (name, None, 0, 0)
            f.mark_clicked(g_name)
            if f.after_click(g_name, g_pts, g_w, g_h, delay_key=name, default_delay=(0.2, 0.35)):
                f.stop()
            return True

        def _is_in_battle(f, screen):
            ms = f._use_multiscale(screen)
            for k in ('ld_battle_ret', 'ld_battle_auto'):
                t = f._want_for(k, screen)
                # ld_battle_ret 仅 75x65 ROI（非战斗图 <=0.38 不触发多尺度），保留多尺度以兼容孔雀等缩放皮肤（0.85x→0.94）
                if t is not None and action.locate(screen, t, 0, multiscale=(True if k == 'ld_battle_ret' else ms)):
                    return True
            return False

        def _stop_if_retry_limit(f, reason_suffix=''):
            if f.battle_retries >= self.LIUDAO_MAX_BATTLE_RETRIES:
                tail = f'（{reason_suffix}）' if reason_suffix else ''
                f.worker.message_output(
                    f'单场重新挑战连续失败达到上限（{f.battle_retries}/{self.LIUDAO_MAX_BATTLE_RETRIES} 次）{tail}，脚本停止')
                action.alarm(2)
                f.stop()

        def on_frame(f, screen):
            f._screen = screen
            ms = f._use_multiscale(screen)
            # 战斗快路径：命中跨皮肤左上角返回箭头（或兜底自动图标）时切入轻量 battle 状态，
            # 跳过 20+ 个非战斗模板扫描；战斗结束当帧切回 main 无缝接管结算/选技能
            if _is_in_battle(f, screen):
                # 战斗中若有弹窗/未锁准备，先交由 battle 状态点击处理，不标怪也不重复点退战
                for guard_k in ('ld_xuanshang_popup', 'jujue', 'zhunbei', 'ld_retreat_popup', 'ld_chongxin_tz', 'ld_popup_queren'):
                    gt = f._want_for(guard_k, screen)
                    if gt is not None and action.locate(screen, gt, 0, multiscale=ms):
                        return 'battle'
                if f.need_mark_mid:
                    if f.worker.sleep_fast(0.65):
                        f.stop()
                    xy = action.cheat(MID_MOB_POS, 20, 14)
                    action.touch(xy, f.worker.thread_id)
                    f.need_mark_mid = False
                    f.worker.message_output(f'{f.in_mark_battle or "战斗"}：标记最中间小怪 {xy}')
                    return 'battle'
                # 全战斗（含关底 Boss）翻车检测：出现我方式神阵亡即点击左上角返回退出并重新挑战
                now = time.time()
                if now - f.retreat_sent_ts >= RETREAT_COOLDOWN_SEC:
                    dead_tpl = f._want_for('ld_ally_dead', screen)
                    if dead_tpl is not None and action.locate(screen, dead_tpl, 0, multiscale=ms):
                        ret_xy = action.cheat(BATTLE_RET_POS, 14, 14)
                        action.touch(ret_xy, f.worker.thread_id)
                        f.retreat_sent_ts = now
                        f.retreat_pending_reenter = True
                        tag = f.in_mark_battle or '战斗'
                        if f.battle_retries >= self.LIUDAO_MAX_BATTLE_RETRIES:
                            f.worker.message_output(
                                f'{tag}：检测到我方式神阵亡（已达重打上限 {f.battle_retries}/{self.LIUDAO_MAX_BATTLE_RETRIES} 次），'
                                f'点击左上角返回退出后停止 {ret_xy}')
                        else:
                            f.worker.message_output(
                                f'{tag}：检测到我方式神阵亡，点击左上角返回退出重打 {ret_xy}'
                                f'（当前已重试 {f.battle_retries}/{self.LIUDAO_MAX_BATTLE_RETRIES} 次）')
                return 'battle'
            if f.state == 'battle':
                return 'main'
            return None

        def on_match(f, name, pts, h, w, score):
            ms = f._use_multiscale(f._screen)
            if f.slow_poll:
                f.worker.message_output('战斗结束，恢复检测')
            # 非战斗/非选怪过渡界面出现时，重置开局标中间小怪与单场重新挑战上下文（胜利后清零，下一场重新计数）
            if name not in ('ld_jingying', 'ld_putong', 'ld_tiaozhan', 'ld_chongxin_tz',
                            'ld_retreat_popup', 'ld_xuanshang_popup', 'zhunbei', 'jujue',
                            'queding', 'queren', 'ld_popup_queren'):
                f.pending_mark = ''
                f.pending_mark_ts = 0.0
                f.in_mark_battle = ''
                f.need_mark_mid = False
                f.battle_retries = 0
                f.retreat_pending_reenter = False
                f.retreat_sent_ts = 0.0
            # 战斗内确认退战弹窗：刷新退战冷却，避免确认后淡出瞬间重复点击左上角返回
            if name == 'ld_popup_queren' and f.state == 'battle':
                f.retreat_sent_ts = time.time()
            # 1. 体力不足双帧复核
            if name == 'notili':
                screen2 = action.screenshot(f.worker.thread_id)
                nt_tpl = f._want_for('notili', screen2)
                pts2 = (action.locate(screen2, nt_tpl, 0, multiscale=f._use_multiscale(screen2))
                        if isinstance(screen2, np.ndarray) and nt_tpl is not None else [])
                if pts2:
                    f.worker.message_output('体力不足，六道之门脚本停止')
                    action.alarm(2)
                    f.stop()
                return True

            # 1.2 协助悬赏封印弹窗：点击右上角关闭“×”(相对标题中心 +142, +17 → 约 720, 77)，保留协作不拒绝
            if name == 'ld_xuanshang_popup':
                close_pos = (min(1120, int(pts[0]) + 142), min(620, int(pts[1]) + 17))
                f.worker.message_output(f'检测到协助悬赏封印：点击右上角关闭 {close_pos}')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, close_pos, w=24, h=24, roi=txt_roi,
                             gone=(name, pts, w, h))
                return True

            # 1.5 误触唤息弹窗（“召唤宁息之屿”）：点击左侧红色“取消”按钮关闭，避免误花万相铃
            if name == 'ld_huanxi_popup':
                f.worker.message_output('检测到唤息弹窗：点击取消关闭')
                custom_click(f, name, (467, 389), w=90, h=28, roi=(540, 255, 220, 50),
                             gone=(name, pts, w, h))
                return True

            # 1.6 宁息之屿误触购买道具弹窗（“是否购买...”）：点击左侧红色“取消”按钮关闭，随后由下帧点右下角“离开”
            if name == 'ld_buy_popup':
                f.worker.message_output('检测到购买道具弹窗：点击取消关闭')
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                custom_click(f, name, (467, 389), w=90, h=28, roi=txt_roi,
                             gone=(name, pts, w, h))
                return True

            # 1.7 战斗中“确认退出战斗吗?”弹窗：
            # 仍在战斗中（底层有战斗返回图标）→ 点右侧黄色“确定”(669,389)退回岛屿重打；若已达重打上限则在确认退出后立刻停机；
            # 战斗已结算（底层已切到选技能/奖励）→ 点左侧红色“取消”(467,389)保留奖励继续
            if name == 'ld_retreat_popup':
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                if _is_in_battle(f, f._screen):
                    f.worker.message_output('检测到退战确认弹窗（仍在战斗中）：点击确定退回重打')
                    f.retreat_sent_ts = time.time()
                    f.retreat_pending_reenter = True
                    if custom_click(f, name, (669, 389), w=90, h=28, roi=txt_roi,
                                    gone=(name, pts, w, h)):
                        _stop_if_retry_limit(f, '已退出战斗')
                else:
                    f.worker.message_output('检测到退战确认弹窗（战斗已结算）：点击取消保留奖励')
                    f.retreat_pending_reenter = False
                    custom_click(f, name, (467, 389), w=90, h=28, roi=txt_roi,
                                 gone=(name, pts, w, h))
                return True

            # 2. 净佛刹入口：先结清上一轮耗时；达到次数上限时直接停留在入口页，不再开新局
            if name == 'ld_kaiqi_entry':
                _finish_round(f)
                if f.count >= f.worker.cishu_max:
                    f.stop('六道之门次数已达上限')

            # 3. 编队开启（扣60体力）：正式计次并开始本轮计时（防 jujue 打断后重回开启页重复计次）
            if name == 'ld_kaiqi_start':
                if ((f.round_start_ts is None or time.time() - f.round_start_ts > 20.0)
                        and (f.prev_match != 'ld_kaiqi_start' or f.match_gap > 10.0)):
                    _finish_round(f)
                    f.count += 1
                    f.round_start_ts = time.time()
                    f.worker.message_output(f'六道之门次数：{f.count}/{f.worker.cishu_max}（开始计时）')
                return None

            # 4. 法器三选一（04）：仅在 1 号与 3 号之间随机选（若卡片仍在淡入少于 3 项，短等复查）
            if name == 'ld_xuanze_faqi':
                all_pts = action.locate(f._screen, f.worker.imgs['ld_xuanze_faqi'], 0, multiscale=ms)
                if len(all_pts) < 3:
                    if f.worker.sleep_fast(0.25):
                        f.stop()
                    screen2 = action.screenshot(f.worker.thread_id)
                    if isinstance(screen2, np.ndarray):
                        f._screen = screen2
                        ms2 = f._use_multiscale(screen2)
                        for hi_name in ('ld_xuanshang_popup', 'ld_retreat_popup', 'jujue'):
                            hi_tpl = f._want_for(hi_name, screen2)
                            if hi_tpl is not None and action.locate(screen2, hi_tpl, 0, multiscale=ms2):
                                return True
                        pts2 = action.locate(screen2, f.worker.imgs['ld_xuanze_faqi'], 0, multiscale=ms2)
                        if not pts2:
                            return True
                        all_pts = pts2
                pick = _pick_first_or_third(all_pts, pts)
                btn_roi = (max(0, pick[0] - w // 2 - 10), max(0, pick[1] - h // 2 - 10), w + 20, h + 20)
                f.worker.message_output(f'法器(1/3随机)选择：{pick}（共{len(all_pts) or 1}项）')
                custom_click(f, name, pick, w=w, h=max(10, h - 8), roi=btn_roi,
                             gone=(name, pick, w, h))
                return True

            # 5. 技能选择：按列位横坐标严格区分战后四选一(195/438/681/966)与开局三选一(288/569/850)
            # 防四张卡片从左到右错峰淡入时，第4张(x≈966万相之赐)尚未出现就被误判成三选一点了前3项
            if name == 'ld_xuanze_skill':
                all_pts = action.locate(f._screen, f.worker.imgs['ld_xuanze_skill'], 0, multiscale=ms)
                if not all_pts:
                    all_pts = [pts]
                _FOUR_COLS = (195, 438, 681, 966)
                is_four_col = (
                    len(all_pts) >= 4
                    or any(min(abs(p[0] - x4) for x4 in _FOUR_COLS) <= 35 for p in all_pts)
                )
                rightmost = max(all_pts, key=lambda p: p[0])
                if is_four_col:
                    if rightmost[0] < 880:
                        if f.worker.sleep_fast(0.25):
                            f.stop()
                        screen2 = action.screenshot(f.worker.thread_id)
                        if not isinstance(screen2, np.ndarray):
                            return True
                        f._screen = screen2
                        ms2 = f._use_multiscale(screen2)
                        for hi_name in ('ld_xuanshang_popup', 'ld_retreat_popup', 'jujue'):
                            hi_tpl = f._want_for(hi_name, screen2)
                            if hi_tpl is not None and action.locate(screen2, hi_tpl, 0, multiscale=ms2):
                                return True
                        pts2 = action.locate(screen2, f.worker.imgs['ld_xuanze_skill'], 0, multiscale=ms2)
                        if not pts2:
                            return True
                        rightmost = max(pts2, key=lambda p: p[0])
                        if rightmost[0] < 880:
                            # 第4张卡仍未淡入，交还主循环等待，绝不误点前3项技能
                            return True
                    pick = rightmost
                    f.worker.message_output(f'技能四选一点最右侧：{pick}')
                else:
                    if len(all_pts) < 3:
                        if f.worker.sleep_fast(0.25):
                            f.stop()
                        screen2 = action.screenshot(f.worker.thread_id)
                        if isinstance(screen2, np.ndarray):
                            f._screen = screen2
                            ms2 = f._use_multiscale(screen2)
                            for hi_name in ('ld_xuanshang_popup', 'ld_retreat_popup', 'jujue'):
                                hi_tpl = f._want_for(hi_name, screen2)
                                if hi_tpl is not None and action.locate(screen2, hi_tpl, 0, multiscale=ms2):
                                    return True
                            pts2 = action.locate(screen2, f.worker.imgs['ld_xuanze_skill'], 0, multiscale=ms2)
                            if not pts2:
                                return True
                            if (len(pts2) >= 4 or max(pts2, key=lambda p: p[0])[0] >= 880
                                    or any(min(abs(p[0] - x4) for x4 in _FOUR_COLS) <= 35 for p in pts2)):
                                return True
                            all_pts = pts2
                    pick = _pick_first_or_third(all_pts, pts)
                    f.worker.message_output(f'开局技能(1/3随机)选择：{pick}（共{len(all_pts)}项）')
                btn_roi = (max(0, pick[0] - w // 2 - 10), max(0, pick[1] - h // 2 - 10), w + 20, h + 20)
                custom_click(f, name, pick, w=w, h=max(10, h - 8), roi=btn_roi,
                             gone=(name, pick, w, h))
                return True

            # 6. 选怪分流：LIUDAO_TARGETS 已保证 ld_jingying 优先于 ld_putong；鏖战之屿打最右侧普通怪
            if name == 'ld_putong':
                if f.retreat_pending_reenter:
                    _stop_if_retry_limit(f)
                all_pts = action.locate(f._screen, f.worker.imgs['ld_putong'], 0, multiscale=ms)
                if not all_pts:
                    all_pts = [pts]
                # 防进岛动画抢跑：若仅检出 1 只且坐标偏左（x < 520），短暂等待后再截一帧复查，
                # 避免右侧普通怪/精英怪标签尚未淡入、瞬时粒子遮挡、或切入挑战页过渡帧时误点左侧小怪
                if len(all_pts) == 1 and all_pts[0][0] < 520:
                    if f.worker.sleep_fast(0.28):
                        f.stop()
                    screen2 = action.screenshot(f.worker.thread_id)
                    if isinstance(screen2, np.ndarray):
                        f._screen = screen2
                        ms2 = f._use_multiscale(screen2)
                        # 若已切入挑战页或出现离开按钮，立即交还主循环走高优先级分支
                        for hi_name in ('ld_tiaozhan', 'ld_likai'):
                            hi_tpl = f.worker.imgs.get(hi_name)
                            if hi_tpl is not None and action.locate(screen2, hi_tpl, 0, multiscale=ms2):
                                return True
                        title_hd = f.worker.imgs.get('ld_title_hundun')
                        jy_tpl = f.worker.imgs.get('ld_jingying')
                        if (title_hd is not None and jy_tpl is not None
                                and action.locate(screen2, title_hd, 0, multiscale=ms2)):
                            jy_pts = action.locate(screen2, jy_tpl, 0, multiscale=ms2)
                            if jy_pts:
                                pick = jy_pts[0]
                                body, tag_roi = _monster_click_and_roi(pick)
                                f.worker.message_output(f'混沌之屿复查命中精英怪：标签{pick} → 本体{body}')
                                if custom_click(f, 'ld_jingying', body, w=36, h=42, roi=tag_roi,
                                                gone=('ld_jingying', pick, 36, 38)):
                                    f.pending_mark = '混沌精英战'
                                    f.pending_mark_ts = time.time()
                                return True
                        pts2 = action.locate(screen2, f.worker.imgs['ld_putong'], 0, multiscale=ms2)
                        if not pts2:
                            return True
                        all_pts = pts2
                pick = max(all_pts, key=lambda p: p[0])
                body, tag_roi = _monster_click_and_roi(pick)
                f.pending_mark = ''
                f.pending_mark_ts = 0.0
                f.in_mark_battle = ''
                f.need_mark_mid = False
                f.worker.message_output(f'点击最右侧普通怪：标签{pick} → 本体{body}（共{len(all_pts)}只，候选{all_pts}）')
                if custom_click(f, name, body, w=36, h=42, roi=tag_roi,
                                gone=(name, pick, 36, 38)):
                    f.pending_mark = '鏖战小怪'
                    f.pending_mark_ts = time.time()
                return True

            if name == 'ld_jingying':
                if f.retreat_pending_reenter:
                    _stop_if_retry_limit(f)
                # 挑战详情页名牌偏左（x≈390）：若命中偏左（<480）先复查是否正在淡入挑战/离开按钮
                if pts[0] < 480:
                    if f.worker.sleep_fast(0.28):
                        f.stop()
                    screen2 = action.screenshot(f.worker.thread_id)
                    if isinstance(screen2, np.ndarray):
                        f._screen = screen2
                        ms2 = f._use_multiscale(screen2)
                        for hi_name in ('ld_tiaozhan', 'ld_likai'):
                            hi_tpl = f.worker.imgs.get(hi_name)
                            if hi_tpl is not None and action.locate(screen2, hi_tpl, 0, multiscale=ms2):
                                return True
                        jy2 = action.locate(screen2, f.worker.imgs['ld_jingying'], 0, multiscale=ms2)
                        if not jy2:
                            return True
                        pts = jy2[0]
                body, tag_roi = _monster_click_and_roi(pts)
                f.worker.message_output(f'点击精英怪：标签{pts} → 本体{body}')
                if custom_click(f, name, body, w=36, h=42, roi=tag_roi,
                                gone=(name, pts, 36, 38)):
                    f.pending_mark = '混沌精英战'
                    f.pending_mark_ts = time.time()
                return True

            # 6.5 进入战斗（挑战 / 失败重新挑战）：
            # - 混沌精英与鏖战小怪开启开局标中间小怪（关底Boss不标）
            # - 退战重进或点击“重新挑战”时统一累计单场重试次数，达到上限后报警停止脚本
            if name == 'ld_tiaozhan':
                if f.retreat_pending_reenter:
                    _stop_if_retry_limit(f)
                if f.pending_mark and time.time() - f.pending_mark_ts > 15.0:
                    f.pending_mark = ''
                    f.pending_mark_ts = 0.0
                mark_tag = f.pending_mark
                if not mark_tag:
                    # 兜底识别：若从挑战页直接启动或因过渡帧跳过了选怪点击，按挑战页名牌区分小怪/精英与关底Boss
                    jy_tpl = f.worker.imgs.get('ld_jingying')
                    pt_tpl = f.worker.imgs.get('ld_putong')
                    if jy_tpl is not None and action.locate(f._screen, jy_tpl, 0, multiscale=ms):
                        mark_tag = '混沌精英战'
                    elif pt_tpl is not None and action.locate(f._screen, pt_tpl, 0, multiscale=ms):
                        mark_tag = '鏖战小怪'
                if mark_tag or f.retreat_pending_reenter:
                    is_retry = f.retreat_pending_reenter
                    tag = mark_tag or '当前战斗'
                    if is_retry:
                        suffix = '并准备重新标记最中间小怪' if mark_tag else ''
                        f.worker.message_output(
                            f'{tag}：退战后点击挑战重新进入（第 {f.battle_retries + 1}/{self.LIUDAO_MAX_BATTLE_RETRIES} 次）{suffix}')
                    else:
                        f.worker.message_output(f'{mark_tag}：点击挑战并准备标记最中间小怪')
                    btn_roi = (max(0, pts[0] - w // 2 - 20), max(0, pts[1] - h // 2 - 20), w + 40, h + 40)
                    delay_key = 'ld_tiaozhan_mark' if mark_tag else 'ld_tiaozhan'
                    if custom_click(f, delay_key, pts, w=w, h=max(10, h - 10), roi=btn_roi,
                                    gone=('ld_tiaozhan', pts, w, h)):
                        if is_retry:
                            f.battle_retries += 1
                            f.retreat_pending_reenter = False
                        if mark_tag:
                            f.pending_mark = ''
                            f.pending_mark_ts = 0.0
                            f.in_mark_battle = mark_tag
                            f.need_mark_mid = True
                        f.retreat_sent_ts = 0.0
                    return True

            if name == 'ld_chongxin_tz':
                _stop_if_retry_limit(f)
                tag = f.in_mark_battle or '当前战斗'
                suffix = '并准备重新标记最中间小怪' if f.in_mark_battle else ''
                f.worker.message_output(
                    f'{tag}失败：点击重新挑战（第 {f.battle_retries + 1}/{self.LIUDAO_MAX_BATTLE_RETRIES} 次）{suffix}')
                btn_roi = (max(0, pts[0] - w // 2 - 20), max(0, pts[1] - h // 2 - 20), w + 40, h + 40)
                delay_key = 'ld_tiaozhan_mark' if f.in_mark_battle else 'ld_chongxin_tz'
                if custom_click(f, delay_key, pts, w=w, h=max(10, h - 10), roi=btn_roi,
                                gone=('ld_chongxin_tz', pts, w, h)):
                    f.battle_retries += 1
                    f.retreat_pending_reenter = False
                    if f.in_mark_battle:
                        f.need_mark_mid = True
                    f.retreat_sent_ts = 0.0
                return True

            # 7. 神秘之屿（无右下角离开按钮，如背包仿造）：点左上角返回箭头，监控静态标题变化
            if name == 'ld_title_shenmi':
                f.worker.message_output('神秘之屿：点击左上角返回箭头')
                custom_click(f, name, (36, 40), w=14, h=14, roi=(60, 10, 160, 55),
                             gone=(name, pts, w, h))
                return True

            # 8. 战后获得奖励弹窗（13）：点下方空白处关闭，监控中央“获得奖励”标题消失
            if name == 'ld_jiangli':
                f.worker.message_output('点击空白处关闭获得奖励')
                custom_click(f, name, (568, 565), w=120, h=30, roi=(460, 105, 220, 75),
                             gone=(name, pts, w, h))
                return True

            # 9. 关底结算（18）：第1次点击验证关闭奖励卷轴，随后交由下一帧 ld_end_ji 验证退出结算页
            if name == 'ld_end_jiangli':
                f.worker.message_output('关底结算：点击左侧关闭奖励卷轴')
                custom_click(f, name, (155, 160), w=50, h=50, roi=(455, 100, 225, 70),
                             gone=(name, pts, w, h))
                return True

            if name in ('ld_end_ji', 'ld_end_stat'):
                f.worker.message_output('关底结算底页：点击左侧退出结算')
                end_roi = (75, 80, 165, 150) if name == 'ld_end_ji' else (70, 305, 210, 70)
                custom_click(f, name, (155, 160), w=50, h=50, roi=end_roi,
                             gone=(name, pts, w, h))
                return True

            f.worker.message_output(f'六道点击：{name}({self.CLICK_NAME.get(name, name)})')
            return None

        def on_timeout(f):
            if not f.slow_poll:
                f.worker.message_output('进入战斗等待模式')
                f.slow_poll = True

        def on_stuck(f):
            f.worker.message_output(
                f'警告：连续{f.stuck_fails}次点击{f.last_fail}无效，点击空白尝试恢复')
            action.touch(action.cheat(SAFE_BLANK_POS, 80, 14), f.worker.thread_id)
            f.stuck_fails = 0
            f.last_fail = None
            if f.worker.sleep_fast(1.2):
                f.stop()

        # verify_retries=0：禁止不重新识图就盲目重戳原坐标，防止“离开”切回大地图时误触同位置的“唤息”
        fsm.add_state('main', targets=self.LIUDAO_TARGETS, on_match=on_match,
                      on_frame=on_frame, match_mode='order',
                      delay=(0.15, 0.25), no_match_sleep=(0.06, 0.12),
                      timeout=15.0, on_timeout=on_timeout, slow_poll_sleep=0.30,
                      verify_poll=0.10, verify_first_poll=0.02,
                      verify_timeout=1.5, verify_retries=0, verify_threshold=0.03,
                      stuck_limit=5, on_stuck=on_stuck, diag_timeout=120)
        # 战斗快路径状态：仅扫描战斗中可能出现的少量模板（~5ms），保持轻快轮询以秒级感知战斗结束与退战弹窗
        fsm.add_state('battle', targets=['ld_xuanshang_popup', 'jujue', 'zhunbei', 'ld_retreat_popup', 'ld_chongxin_tz', 'ld_popup_queren'],
                      on_match=on_match, on_frame=on_frame, match_mode='order',
                      delay=(0.12, 0.22), no_match_sleep=(0.16, 0.24),
                      verify_poll=0.10, verify_first_poll=0.02,
                      verify_timeout=1.5, verify_retries=0, verify_threshold=0.03,
                      stuck_limit=5, on_stuck=on_stuck, diag_timeout=180)
        fsm.run('main', self.cishu_max)
