# -*- coding: utf-8 -*-
"""yys.py - 阴阳师游戏模块
任务基于 TaskFSM 状态机：状态 = 关注的模板集合 + 匹配回调 + 超时/卡死恢复。
框架内置：验证点击（帧差）、计次、无匹配诊断（截图+得分）、拟人化等待。
"""
from collections import deque
import random
import time

import cv2
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

import action


class TaskStopped(Exception):
    """任务正常结束（次数达标/体力不足等）"""


class TaskFSM:
    """轻量任务状态机

    add_state(name, targets, on_match=..., ...) 注册状态，状态参数：
      targets       该状态关注的模板名列表
      on_match      匹配命中回调 (fsm, name, pts, h, w, score)，可跳转/计次/停止
      on_frame      每帧回调 (fsm, screen) → 返回状态名则强制切换（探索地图判定用）
      on_no_match   本帧无匹配回调 (fsm)（探索地图随机移动用）
      on_timeout    持续无匹配超时回调 (fsm)（新号剧情降频轮询用）
      on_stuck      同一按钮连续验证点击失败过多回调 (fsm)（卡死恢复用）
      match_mode    'best' 取最高分 / 'order' 按列表顺序取首个命中
      delay         点击后等待 (lo, hi)，可被 fsm.click_delay 按模板名覆盖
      verify        点击后是否验证画面变化（帧差）
      timeout       持续无匹配多久触发 on_timeout（秒）
      stuck_limit   同一按钮连续验证点击失败上限（触发 on_stuck，需verify=True）
      no_match_sleep 无匹配轮询间隔 (lo, hi)
      pause_every   每隔N次无匹配随机长停顿，N在(lo,hi)随机
      pause_sleep   长停顿时长 (lo, hi)
      diag_timeout  无匹配多久保存诊断截图+得分（秒，None=关闭）
    """
    def __init__(self, worker):
        self.worker = worker
        self.state = None
        self.states = {}
        self.count = 0            # 任务计次
        self.prev_match = None    # 上一帧命中的模板名（计次沿判定用）
        self.last_match = None    # 本帧命中的模板名
        self.match_gap = 0.0      # 距上次任意命中的秒数（整轮无命中时辅助计次沿判定）
        self.last_click = None    # 上一次验证成功的点击模板名
        self.stuck_fails = 0      # 同一按钮连续验证点击失败次数（卡死检测）
        self.last_fail = None     # 上次验证点击失败的模板名
        self.slow_poll = False    # 长无匹配后的降频轮询（新号战斗等待）
        self.click_delay = {}     # 模板名 → (lo, hi) 点击后等待覆盖
        # 模板名 → 超时秒：点击生效后轮询直到该按钮在原位置消失再进入短缓冲
        # （用“消失即继续”替代长固定等待：更快，且根本上杜绝对淡出残影的连点）
        self.wait_gone = {}
        # 模板名元组：_wait_gone 中原按钮未消失时，若命中任意高优先级弹窗（如暗色遮罩下的确认/唤息/体力弹窗）即立即结束等待
        self.wait_gone_interrupts = ()
        # 模板名 → 秒：上次点击后未确认消失时，该时间内禁止再次点击同一按钮（防离开→唤息误触）
        self.reclick_cd = {}
        self._unconfirmed = {}    # 模板名 → 未确认消失的点击时间戳
        self.distract_p = 0.03    # 点击后小概率长迟疑（分心）概率
        self.distract = (1.0, 3.0)
        self.poll_distract_p = 0.03  # 无匹配轮询时的分心概率（高频模式可设 0 消除战斗检测卡顿）
        self.gone_poll = 0.08     # 等待消失轮询间隔
        self.roi_overrides = {}   # 模板名 → (x,y,w,h)：仅在 1136x640 原生画面下覆盖 ROI（不污染其他模式）
        self.native_no_multiscale = False  # 模拟器原生 1136x640 下关闭 6x 灰度区多尺度重试
        self.reuse_gone_map = {}  # 刚点完的模板名 → 允许复用消失帧的下一目标集合（或 '*' 表示任意非自身）
        self._gone_frame = None   # _wait_gone 确认消失时的最后一帧（白名单安全复用，省一次截屏）
        self._gone_from = None
        self._next_pause = None
        self._last_match_ts = None

    def add_state(self, name, targets, on_match=None, delay=(0.3, 0.7),
                  verify=True, match_mode='best', timeout=None, on_timeout=None,
                  no_match_sleep=(0.15, 0.5), pause_every=None, pause_sleep=(1.0, 2.5),
                  stuck_limit=None, on_stuck=None, diag_timeout=None,
                  on_no_match=None, on_frame=None,
                  verify_poll=0.25, verify_timeout=3.0, verify_retries=2,
                  verify_first_poll=None, verify_threshold=0.003,
                  slow_poll_sleep=2.5):
        self.states[name] = {
            'targets': targets, 'on_match': on_match, 'delay': delay,
            'verify': verify, 'match_mode': match_mode, 'timeout': timeout,
            'on_timeout': on_timeout, 'no_match_sleep': no_match_sleep,
            'pause_every': pause_every, 'pause_sleep': pause_sleep,
            'stuck_limit': stuck_limit, 'on_stuck': on_stuck,
            'diag_timeout': diag_timeout, 'on_no_match': on_no_match,
            'on_frame': on_frame,
            'verify_poll': verify_poll, 'verify_timeout': verify_timeout,
            'verify_retries': verify_retries,
            'verify_first_poll': verify_first_poll,
            'verify_threshold': verify_threshold,
            'slow_poll_sleep': slow_poll_sleep,
        }

    def goto(self, name):
        """切换状态（跳转到未注册状态时给出明确错误提示）"""
        if name not in self.states:
            raise ValueError(f'状态机不存在状态: {name}')
        self.state = name

    def stop(self, msg=None):
        """终止任务（正常结束路径）"""
        if msg:
            self.worker.message_output(msg)
        raise TaskStopped()

    def _use_multiscale(self, screen):
        """模拟器原生 1136x640 分辨率且启用 native_no_multiscale 时关闭多尺度重试"""
        if not self.native_no_multiscale:
            return True
        return not (isinstance(screen, np.ndarray) and screen.shape[:2] == (640, 1136))

    def _want_for(self, name, screen=None):
        """获取模板条目；1136x640 画面下应用 roi_overrides（不修改共享 imgs 原条目）"""
        tpl = self.worker.imgs.get(name)
        if tpl is None:
            return None
        if (self.roi_overrides and name in self.roi_overrides
                and isinstance(screen, np.ndarray) and screen.shape[:2] == (640, 1136)):
            return [tpl[0], tpl[1], tpl[2], self.roi_overrides[name]]
        return tpl

    def _gone_want(self, name, pts, shape):
        """构造仅在原位置 pts 附近检测模板 name 是否消失的局部 want（贴边自动向内补齐模板尺寸）"""
        tpl = self.worker.imgs.get(name)
        if tpl is None or pts is None or shape is None:
            return None
        th, tw = tpl[0].shape[:2]
        sh, sw = shape[:2]
        pad_x = tw // 2 + 20
        pad_y = th // 2 + 20
        px, py = int(pts[0]), int(pts[1])
        x0 = max(0, px - pad_x)
        y0 = max(0, py - pad_y)
        x1 = min(sw, px + pad_x)
        y1 = min(sh, py + pad_y)
        # 贴边时向内补齐模板尺寸，避免 _apply_roi 因 ROI 小于模板回退全图匹配
        if x1 - x0 < tw:
            x0 = max(0, x1 - tw)
            x1 = min(sw, x0 + tw)
        if y1 - y0 < th:
            y0 = max(0, y1 - th)
            y1 = min(sh, y0 + th)
        return [tpl[0], tpl[1], tpl[2], (x0, y0, x1 - x0, y1 - y0)]

    def mark_clicked(self, name):
        """记录点击成功并清理其他按钮残留的未确认冷却，避免跨界面误锁"""
        self.stuck_fails = 0
        self.last_fail = None
        self.last_click = name
        if self._unconfirmed:
            for k in list(self._unconfirmed):
                if k != name:
                    self._unconfirmed.pop(k, None)

    def after_click(self, tpl_name, pts, w, h, delay_key=None, default_delay=(0.3, 0.7)):
        """点击生效后的统一收尾：按 wait_gone 等待按钮消失 → 拟人短缓冲。
        返回 True 表示任务已停止。"""
        first_frame = action.pop_verify_frame(self.worker.thread_id)
        self._gone_frame = None
        self._gone_from = None
        timeout = self.wait_gone.get(tpl_name)
        if timeout and pts is not None:
            gone = self._wait_gone(tpl_name, pts, timeout, first_frame=first_frame)
            if gone is None:
                return True
            if gone:
                self._unconfirmed.pop(tpl_name, None)
                if tpl_name not in self.reuse_gone_map:
                    self._gone_frame = None
                    self._gone_from = None
            else:
                self._unconfirmed[tpl_name] = time.time()
                self._gone_frame = None
                self._gone_from = None
        dlo, dhi = self.click_delay.get(delay_key or tpl_name, default_delay)
        return self.worker.sleep_fast(action.human_delay(dlo, dhi, self.distract_p, self.distract))

    def _wait_gone(self, name, pts, timeout, first_frame=None):
        """轮询截图直到模板 name 在原位置(pts 周围)不再命中。
        优先复用 click_and_verify 已截取的确认帧，按钮已消失时零额外截图开销。
        返回 True=已消失，False=超时仍在，None=任务停止"""
        if self.worker.imgs.get(name) is None:
            return True
        deadline = time.time() + timeout
        screen = first_frame
        while True:
            if not self.worker.isRunning:
                return None
            if not isinstance(screen, np.ndarray):
                screen = action.screenshot(self.worker.thread_id)
            if isinstance(screen, np.ndarray):
                want = self._gone_want(name, pts, screen.shape)
                if want is None or not action.locate(screen, want, 0, multiscale=False):
                    self._gone_frame = screen
                    self._gone_from = name
                    return True
                # 暗色弹窗遮罩下 TM_CCOEFF_NORMED 具有亮度不变性，底层按钮仍可能命中：
                # 仅在未消失时检查高优先级中断弹窗，命中立即退出避免白等满 wait_gone
                if self.wait_gone_interrupts:
                    intr = [(k, w) for k in self.wait_gone_interrupts
                            if k != name and (w := self._want_for(k, screen)) is not None]
                    if intr and action.locate_ordered(screen, intr, multiscale=False):
                        self._gone_frame = None
                        self._gone_from = None
                        return True
            screen = None
            if time.time() >= deadline:
                return False
            if self.worker.sleep_fast(self.gone_poll):
                return None

    def reclick_blocked(self, name):
        """上次点击后未确认消失且仍在冷却期内 → 禁止再次点击（重叠按钮防误触）"""
        cd = self.reclick_cd.get(name)
        ts = self._unconfirmed.get(name)
        return bool(cd and ts and time.time() - ts < cd)

    # ------------------------------------------------------------
    def run(self, initial, cishu_max):
        """运行状态机；cishu_max 为次数上限（inf=不限）"""
        try:
            self._loop(initial, cishu_max)
        except TaskStopped:
            pass
        except Exception as e:
            import traceback
            self.worker.message_output(f'错误：{type(e).__name__}: {e}')
            self.worker.message_output(traceback.format_exc())

    def _warn_missing(self):
        all_names = set()
        for st in self.states.values():
            all_names.update(st['targets'])
        missing = sorted(n for n in all_names if n not in self.worker.imgs)
        if missing:
            self.worker.message_output(f'警告：以下模板不存在，已跳过：{missing}')

    def _match(self, screen, names, mode):
        """按模式匹配：'order' 按顺序取首个命中，'best' 取最高分"""
        wants = [(n, w) for n in names if (w := self._want_for(n, screen)) is not None]
        ms = self._use_multiscale(screen)
        if mode == 'order':
            # 共享一次灰度转换，按列表优先级取首个命中
            hit = action.locate_ordered(screen, wants, multiscale=ms)
            return (hit[0], hit[1], hit[2], hit[3], None) if hit else None
        return action.locate_best(screen, wants, multiscale=ms)

    def _loop(self, initial, cishu_max):
        self.goto(initial)
        self._warn_missing()
        no_match_since = time.time()
        no_match_n = 0
        diag_done = False
        while self.worker.isRunning:
            st = self.states[self.state]
            reused = False
            screen = None
            best = None
            # 白名单安全复用 _wait_gone 最终帧：仅当允许的下一目标已出现时跳过截屏，无副作用
            if self._gone_frame is not None:
                cand = self._gone_frame
                from_name = self._gone_from
                self._gone_frame = None
                self._gone_from = None
                allowed = self.reuse_gone_map.get(from_name)
                if allowed:
                    cand_hit = self._match(cand, st['targets'], st['match_mode'])
                    if (cand_hit is not None and cand_hit[0] != from_name
                            and cand_hit[0] not in self.reclick_cd
                            and (allowed == '*' or cand_hit[0] in allowed)):
                        screen = cand
                        if st['on_frame'] is not None:
                            new_state = st['on_frame'](self, screen)
                            if new_state and new_state in self.states:
                                if new_state != self.state:
                                    self.state = new_state
                                    no_match_since = time.time()
                                    no_match_n = 0
                                    diag_done = False
                                    self.slow_poll = False
                                st = self.states[self.state]
                                cand_hit = self._match(screen, st['targets'], st['match_mode'])
                        best = cand_hit
                        reused = best is not None
            if not reused:
                screen = action.screenshot(self.worker.thread_id)
                if not isinstance(screen, np.ndarray):
                    self.worker.message_output('截图失败，等待重试')
                    if self.worker.sleep_fast(0.5):
                        return
                    continue
                # 帧钩子：按画面内容强制切换状态（如探索的地图/菜单判定、六道战斗快路径）
                if st['on_frame'] is not None:
                    new_state = st['on_frame'](self, screen)
                    if new_state and new_state in self.states:
                        if new_state != self.state:
                            self.state = new_state
                            no_match_since = time.time()
                            no_match_n = 0
                            diag_done = False
                            self.slow_poll = False
                        st = self.states[self.state]
                best = self._match(screen, st['targets'], st['match_mode'])
            if best is not None:
                name, pts, h, w, score = best
                now = time.time()
                # 距上次命中的间隔：整轮战斗无任何模板命中时 prev_match 不更新，
                # 配合 match_gap>阈值 作为计次沿的补充判据（防止漏计次数）
                self.match_gap = (now - self._last_match_ts
                                  if self._last_match_ts else float('inf'))
                self._last_match_ts = now
                no_match_since = now
                no_match_n = 0
                diag_done = False
                self.prev_match = self.last_match
                self.last_match = name
                # 状态回调：可能跳转/计次/停止；返回True表示否决本次点击
                if st['on_match'] is not None:
                    if st['on_match'](self, name, pts, h, w, score) is True:
                        continue
                self.slow_poll = False
                st = self.states[self.state]  # 回调可能切换了状态
                # 计次在回调中更新：超过上限时在点击前停止，
                # 与旧版行为一致（最后一轮完整走完，第N+1轮不再点击）
                if self.count > cishu_max:
                    self.worker.message_output('次数已达上限')
                    return
                if self.reclick_blocked(name):
                    # 上次点击后按钮未确认消失：冷却期内不重戳（淡出残影/重叠按钮）
                    if self.worker.sleep_fast(action.human_delay(*st['no_match_sleep'], 0)):
                        return
                    continue
                xy = action.cheat(pts, w, h - 10)
                action.pop_verify_frame(self.worker.thread_id)
                if st['verify']:
                    # 以按钮区域为ROI验证画面变化：点击生效的客观判据
                    rx = max(0, pts[0] - w // 2 - 20)
                    ry = max(0, pts[1] - h // 2 - 20)
                    roi = (rx, ry, w + 40, h + 40)
                    gw = self._gone_want(name, pts, screen.shape) if name in self.wait_gone else None
                    ok = action.click_and_verify(
                        xy, self.worker.thread_id, screen, roi=roi,
                        timeout=st['verify_timeout'], retries=st['verify_retries'],
                        poll=st['verify_poll'], threshold=st['verify_threshold'],
                        interrupt=lambda: not self.worker.isRunning,
                        first_poll=st['verify_first_poll'], gone_want=gw)
                    if not self.worker.isRunning:
                        return
                    if not ok:
                        # 卡死检测：同一按钮连续验证点击失败（画面始终无变化）
                        # 与"连续命中同一模板"不同——后者在对话翻页等正常流程中经常出现
                        self.stuck_fails = self.stuck_fails + 1 if name == self.last_fail else 1
                        self.last_fail = name
                        if st['stuck_limit'] and self.stuck_fails >= st['stuck_limit'] and st['on_stuck']:
                            st['on_stuck'](self)
                            self.stuck_fails = 0
                            self.last_fail = None
                            continue
                        self.worker.message_output(f'点击 {name} 未生效（画面无变化），重试')
                        continue
                else:
                    action.touch(xy, self.worker.thread_id)
                self.mark_clicked(name)
                if self.after_click(name, pts, w, h, default_delay=st['delay']):
                    return
            else:
                no_match_n += 1
                elapsed = time.time() - no_match_since
                # 持续无匹配超时 → 恢复动作
                if st['timeout'] and elapsed > st['timeout'] and st['on_timeout']:
                    no_match_since = time.time()
                    st['on_timeout'](self)
                    continue
                # 本帧无匹配动作（如探索地图随机移动）
                if st['on_no_match'] is not None:
                    st['on_no_match'](self)
                    no_match_since = time.time()
                # 诊断：长时间无匹配 → 保存截图 + 各模板得分
                if st['diag_timeout'] and elapsed > st['diag_timeout'] and not diag_done:
                    diag_done = True
                    wants = [(n, self.worker.imgs[n]) for n in st['targets']
                             if n in self.worker.imgs]
                    path = action.save_diag(screen, self.worker.game_name,
                                            self.worker.thread_id, self.state)
                    scores = action.locate_scores(screen, wants)
                    self.worker.message_output(
                        f'诊断：连续 {no_match_n} 次无匹配，画面已保存 {path}')
                    self.worker.message_output(f'诊断：各模板最高得分 {scores}')
                # 轮询间隔：长时间无匹配时降频
                if self.slow_poll:
                    if self.worker.sleep_fast(st['slow_poll_sleep']):
                        return
                elif st['pause_every'] and (self._next_pause is None
                                            or no_match_n >= self._next_pause):
                    self._next_pause = no_match_n + random.randint(*st['pause_every'])
                    if self.worker.sleep_fast(action.human_delay(*st['pause_sleep'])):
                        return
                else:
                    if self.worker.sleep_fast(action.human_delay(
                            *st['no_match_sleep'], self.poll_distract_p, self.distract)):
                        return


class Worker(QObject):
    finished = pyqtSignal(int)
    progress = pyqtSignal(str, int)

    # 事件点击名（日志显示用）
    CLICK_NAME = {
        'qiling_tz': '挑战', 'qiling_jl': '奖励结算', 'qiling_sj': '点击空白区域',
        'qiling_fq': '放弃结契', 'lt_xz': '选择', 'lt_ks': '开始',
        'lt_jg': '进攻', 'lt_jl': '结算', 'lt_tab_liao': '寮突破列表',
        'lt_win': '胜利结算', 'lt_lose': '失败结算', 'lt_reward': '达摩奖励',
        'ld_kaiqi_entry': '六道入口开启', 'ld_queding': '试炼式神确定',
        'ld_kaiqi_start': '六道编队开启(x60)', 'ld_xuanze_faqi': '法器随机选择',
        'ld_xuanze_skill': '技能选择', 'ld_map_cuilian': '淬炼之屿',
        'ld_map_shenmi': '神秘之屿', 'ld_map_ningxi': '宁息之屿',
        'ld_map_aozhan': '鏖战之屿', 'ld_map_hundun': '混沌之屿',
        'ld_title_shenmi': '神秘之屿返回',
        'ld_putong': '普通怪', 'ld_jingying': '精英怪',
        'ld_tiaozhan': '挑战', 'ld_chongxin_tz': '重新挑战',
        'ld_huanxi_popup': '唤息弹窗取消', 'ld_buy_popup': '购买弹窗取消',
        'ld_xuanshang_popup': '悬赏封印关闭',
        'ld_retreat_popup': '退战弹窗', 'ld_popup_queren': '弹窗确认',
        'ld_likai': '离开',
        'ld_jiangli': '获得奖励关闭', 'ld_end_shiyong': '万相赐福使用',
        'ld_end_jiangli': '结算奖励',
        'ld_end_ji': '结算退出', 'ld_end_stat': '结算退出',
        'pz_entry_tingyuan': '版本活动入口', 'pz_entry_main': '牌中幻境入口',
        'pz_board_badge': '牌中幻境棋盘', 'pz_guide_continue': '新手引导关闭',
        'pz_battle_tiaozhan': '战斗事件挑战', 'pz_reward_popup': '获得奖励关闭',
        'pz_next_confirm': '前往下一层确定',
        'zy_entry_main': '罪狱试炼入口', 'zy_tiaozhan': '罪狱试炼挑战',
        'gr_tab_geren': '个人突破列表', 'gr_broken': '已攻破标记',
        'gr_zaici_tz': '再次挑战', 'gr_retry_popup': '再次挑战确认弹窗',
        'k28_tingyuan_tansuo': '庭院探索灯笼', 'k28_world_zhuxian': '大地图主线列表',
        'k28_world_jjtp': '结界突破入口', 'k28_chapter28': '第二十八章',
        'k28_detail_ch28': '第二十八章标题', 'k28_tansuo_btn': '探索',
        'k28_map_anchor': '困28地图', 'k28_boss': '首领面灵气',
        'k28_monster': '探索小怪', 'k28_chest': '场内宝箱',
        'k28_boss_banner': '首领出现',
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
    PZHJ_DIGIT_W = 12
    PZHJ_DIGIT_H = 17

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
        'k28_map_anchor',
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
    K28_WALK_RIGHT_POS = (890, 475)                       # 走廊向右移动安全地面点击区
    K28_WALK_LEFT_POS = (320, 475)                        # 走廊向左移动安全地面点击区（避开左侧 x<=260 图标）
    K28_CORRIDOR_ROI = (200, 120, 740, 320)               # 走廊背景帧差撞墙检测区
    K28_WALK_WALL_DIFF = 0.03                             # 低于此帧差判定到达走廊尽头
    K28_WALK_STEPS_PER_DIR = 3                            # 单方向连续步数上限，满则自动折返
    K28_MAX_EMPTY_WALKS = 20                              # 连续无目标巡逻上限（防卡图死循环）
    K28_MAX_CONSEC_FAILS = 3                              # 连续战败停机上限

    # ============ 御魂/御灵/活动爬塔 配置 ============
    YUHUN_COMMON_IMG = ['jujue', 'querenyuhun', 'zhidao', 'ying', 'jiangli', 'jiangli2',
                        'jixu', 'zhunbei', 'guanbi', 'queding', 'shibai']
    # 挑战按钮模板：匹配到代表进入新一轮挑战（用于计次和加载等待）
    YUHUN_CHALLENGE_IMG = {'tiaozhan', 'tiaozhan2', 'tiaozhan3', 'tancha', 'yj_tz', 'hd_tz'}
    # 体力不足：直接停止脚本并蜂鸣提醒
    YUHUN_STOP_IMG = {'notili'}

    # ============ 新号主线剧情 配置 ============
    # 模板按游戏阶段分组，按出现频率排序——高频模板优先匹配
    NEWBIE_DIALOG = ['t_jump', 't_kongbai', 't_dot', 't_dot2', 't_dot3', 't_dotcommon', 't_dotmini']
    NEWBIE_BATTLE_START = ['t_zh', 't_preparation']
    NEWBIE_SPECIAL = ['t_quick2', 't_quick', 't_continue', 't_fight', 't_eyes', 't_question']
    NEWBIE_BATTLE_END = ['t_win', 't_reward1', 't_end', 't_end2', 't_end3']
    # 按优先级合并：对话 > 战斗准备 > 特殊交互 > 战斗结算
    NEWBIE_ALL = NEWBIE_DIALOG + NEWBIE_BATTLE_START + NEWBIE_SPECIAL + NEWBIE_BATTLE_END
    # 不同阶段点击后的等待时间范围（秒）
    NEWBIE_DELAY = {
        'dialog': (0.3, 0.6),       # 对话翻页快
        'battle_start': (1.5, 2.5),  # 进入战斗加载长
        'special': (0.8, 1.2),       # 特殊交互中等
        'battle_end': (1.0, 1.8),    # 结算动画
    }

    def __init__(self, thread_id=None, index=None, cishu_max=None):
        super().__init__()
        self.game_name = 'yys'
        self.thread_id = thread_id
        # 设置默认功能和次数
        self.func = [
            {'description': '0 屏幕截图并保存', 'func_name': self.screenshotShowFunc, 'count_default': 'inf'},
            {'description': '1 寮突', 'func_name': self.liaotufunc, 'count_default': 240},
            {'description': '2 个人突破', 'func_name': self.grtpfunc, 'count_default': 30, 'retreat_default': 4},
            {'description': '3 御魂/御灵/活动爬塔', 'func_name': self.yuhunfunc, 'count_default': 240},
            {'description': '4 探索困28单刷', 'func_name': self.tansuofunc,
             'count_default': 240, 'retreat_default': 4, 'auto_grtp_default': True},
            {'description': '5 契灵单刷', 'func_name': self.qilingfunc, 'count_default': 240},
            # {'description': '6 新号自动主线剧情', 'func_name': self.aotoNewbiePlot_func, 'count_default': 'inf'},
            {'description': '6 六道之门(净佛刹)', 'func_name': self.liudaofunc, 'count_default': 10},
            {'description': '7 牌中幻境', 'func_name': self.pzhjfunc, 'count_default': 100},
            {'description': '8 罪狱试炼', 'func_name': self.zyslfunc, 'count_default': 900},
        ]
        # 功能序号
        self.index = index
        self.cishu_max = cishu_max
        self.grtp_retreat_count = 4
        self.k28_auto_grtp = True
        self.isRunning = False
        # 读取文件
        self.imgs = action.load_imgs(self.game_name)

    def run(self):
        try:
            if self.index is None or not (0 <= self.index < len(self.func)):
                self.message_output(f'错误：无效的任务序号 {self.index}')
                return
            command = self.func[self.index]['func_name']
            self.message_output(f'任务线程启动：{command.__name__}，次数上限 {self.cishu_max}')
            command()
        finally:
            # 异常时也保证发出完成信号，避免界面按钮卡在"停止"
            self.finished.emit(self.thread_id)

    def message_output(self, msg):
        self.progress.emit(msg, self.thread_id)

    def sleep_fast(self, t=0):
        """暂停并支持提前停止，返回True表示被中断"""
        if not self.isRunning:
            return True
        if t <= 0:
            return False
        end = time.time() + t
        while True:
            if not self.isRunning:
                return True
            rem = end - time.time()
            if rem <= 0:
                return False
            time.sleep(min(0.1, rem))

    def _new_fsm(self):
        return TaskFSM(self)

    # ------------------------------------------------------------
    # 截取模拟器屏幕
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

    # ------------------------------------------------------------
    # 寮突（从上往下顺序清理，跳过失败/不可打结界，0/6冷却自动等待，触底停止蜂鸣）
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
            raw_cards.append({
                'cx': cx, 'cy': cy, 'col': col,
                'medals': on_c, 'slots': total,
                'has_fail': has_fail,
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

        def _left_panel_brightness(screen):
            """测量寮突左侧面板平均亮度（正常列表≈138，弹窗暗色遮罩≈57），防止在弹窗遮罩下误点背景卡片"""
            if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
                return 138.0
            return float(screen[150:320, 140:300].mean())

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

                cards = self._parse_liaotu_cards(f._screen, f.worker.imgs, multiscale=ms)
                if not cards:
                    f.empty_hits += 1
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
                    f.worker.message_output(
                        f'寮突破列表持续无可攻打结界（可能已全部击破），现场图已保存 {path}，脚本停止')
                    action.alarm(2)
                    f.stop()
                f.empty_hits = 0

                target_card = None
                n_fail = 0
                n_temp = 0
                for c in cards:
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

                # 当前屏所有结界均已失败或跳过 → 匀速下滑寻找新结界（起点落在左列卡片内，避开列间缝隙）
                f.worker.message_output(
                    f'当前屏 {len(cards)} 个结界均已跳过（失败 {n_fail}，临时跳过 {n_temp}），向下滑动列表')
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
                            f.worker.message_output(
                                f'已滑至寮突破列表底部且无可攻打结界，现场图已保存 {path}，脚本停止')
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

    # ------------------------------------------------------------
    # 御魂/御灵/活动爬塔 单刷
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

    # ------------------------------------------------------------
    # 契灵单刷
    # 操作逻辑：1.点击挑战 2.结契失败（放弃结契）3.结契成功（继续挑战）
    def qilingfunc(self):
        fsm = self._new_fsm()
        fsm.click_delay = {'qiling_tz': (0.5, 1.0), 'qiling_sj': (0.5, 1.0),
                           'qiling_fq': (0.5, 1.0), 'qiling_jl': (0.6, 1.0)}

        def on_match(f, name, pts, h, w, score):
            f.worker.message_output(f'当前点击事件：{name}({self.CLICK_NAME.get(name, name)})')
            f.worker.message_output(f'识别到的坐标点:{pts}')
            # 只在画面切换到挑战按钮时计次：点击未生效（画面未变）时不重复计数。
            # match_gap>10s：整轮结契无任何模板命中时 prev_match 沿失效的补充判据
            if name == 'qiling_tz' and (f.prev_match != 'qiling_tz'
                                        or f.match_gap > 10.0):
                f.count += 1
                f.worker.message_output(f'挑战次数：{f.count}/{f.worker.cishu_max}')

        fsm.add_state('main', targets=['qiling_tz', 'qiling_sj', 'qiling_fq', 'qiling_jl'],
                      on_match=on_match, match_mode='order', diag_timeout=120)
        fsm.run('main', self.cishu_max)

    # ------------------------------------------------------------
    # 新号自动主线剧情
    def aotoNewbiePlot_func(self):
        fsm = self._new_fsm()
        for group, names in (('dialog', self.NEWBIE_DIALOG),
                             ('battle_start', self.NEWBIE_BATTLE_START),
                             ('special', self.NEWBIE_SPECIAL),
                             ('battle_end', self.NEWBIE_BATTLE_END)):
            for n in names:
                fsm.click_delay[n] = self.NEWBIE_DELAY[group]

        def on_match(f, name, pts, h, w, score):
            if f.slow_poll:
                f.worker.message_output('战斗结束，恢复检测')
            f.worker.message_output(f'点击{name}')

        def on_timeout(f):
            # 长时间未匹配→可能在自动战斗中，降低检测频率
            if not f.slow_poll:
                f.worker.message_output('进入战斗等待模式')
                f.slow_poll = True

        def on_stuck(f):
            # 同一按钮连续多次点击无效（画面无变化）→界面可能无响应，点击屏幕中央空白区域恢复
            f.worker.message_output(f'警告：连续{f.stuck_fails}次点击{f.last_fail}无效，尝试点击屏幕中央恢复')
            action.touch(action.cheat((500, 400), 80, 40), f.worker.thread_id)
            f.stuck_fails = 0
            f.last_fail = None
            if f.worker.sleep_fast(1.5):
                f.stop()

        fsm.add_state('plot', targets=self.NEWBIE_ALL, on_match=on_match,
                      match_mode='order', no_match_sleep=(0.3, 0.5),
                      timeout=8.0, on_timeout=on_timeout,
                      stuck_limit=5, on_stuck=on_stuck, diag_timeout=90)
        fsm.run('plot', self.cishu_max)

    # ------------------------------------------------------------
    # 六道之门（净佛刹）自动刷本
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

    # ============================================================
    # 探索困28单刷（全入口自适应 + 困难校验 + BOSS优先 + 双向撞墙折返 + 场内多宝箱 + 可选满票自动清个人突破）
    # ============================================================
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
        fsm.walk_dir = 1              # +1 向右，-1 向左
        fsm.walk_steps_in_dir = 0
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
                f.worker.message_output(f'发现首领面灵气，优先发起挑战 {pts}')
                if custom_click(f, 'k28_boss', pts, w=34, h=34,
                                gone=('k28_boss', pts, w, h), timeout=1.5):
                    f.battle_fail_counted = False
                    f.goto('battle')
                return True

            if name == 'k28_monster':
                f.empty_walks = 0
                mon_tpl = f._want_for('k28_monster', f._screen)
                all_pts = (action.locate(f._screen, mon_tpl, 0, multiscale=f._use_multiscale(f._screen))
                           if mon_tpl is not None else [])
                target_pt = self._k28_pick_monster(all_pts) or pts
                f.worker.message_output(f'挑战探索小怪 {target_pt}（视野内 {max(1, len(all_pts))} 只）')
                if custom_click(f, 'k28_monster', target_pt, w=34, h=34,
                                gone=('k28_monster', target_pt, w, h), timeout=1.5):
                    f.battle_fail_counted = False
                    f.goto('battle')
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
                xy = action.cheat(walk_pos, 50, 18)
                f.worker.message_output(f'副本内向{dir_txt}移动寻怪 {xy}')
                action.touch(xy, f.worker.thread_id)
                if f.worker.sleep_fast(0.45):
                    f.stop()
                after_scr = action.screenshot(f.worker.thread_id)
                f.empty_walks += 1
                f.walk_steps_in_dir += 1
                hit_wall = (isinstance(after_scr, np.ndarray)
                            and action.frame_diff(prev_scr, after_scr, roi=self.K28_CORRIDOR_ROI)
                            < self.K28_WALK_WALL_DIFF)
                if hit_wall or f.walk_steps_in_dir >= self.K28_WALK_STEPS_PER_DIR:
                    f.walk_dir *= -1
                    f.walk_steps_in_dir = 0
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
            if name == 'k28_map_anchor':
                # 已返回副本走廊 → 交回 main 状态处理下一目标或宝箱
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
            no_match_sleep=(0.18, 0.30),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=1.0, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', float('inf'))

    # ------------------------------------------------------------
    # 牌中幻境（40格六边形棋盘解析 + BFS 最短路径探索 + 自动爬层）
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
    def _read_top_digits(cls, screen, imgs, roi):
        """使用 pz_digits 0~9 字模读取顶栏指定 ROI 内的整数，无法可靠识别时返回 None。"""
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

    @classmethod
    def _read_pzhj_tickets(cls, screen, imgs):
        """读取牌中幻境右上角剩余挑战次数（整数），无法可靠识别时返回 None。"""
        return cls._read_top_digits(screen, imgs, cls.PZHJ_TICKET_ROI)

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
            no_match_sleep=(0.25, 0.45),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', self.cishu_max)

    # ------------------------------------------------------------
    # 罪狱试炼（入口自适应 + 顶栏剩余次数识别 + 挑战/达摩结算双状态循环 + 归零/连败报警停机）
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
            no_match_sleep=(0.25, 0.45),
            verify=True, verify_poll=0.06, verify_first_poll=0.02,
            verify_timeout=0.9, verify_retries=2, verify_threshold=0.02,
            diag_timeout=120,
        )
        fsm.run('main', self.cishu_max)

    # ------------------------------------------------------------
    # 个人突破（3x3 九宫格识别 + 场剩 1 个未突破自动退战 N 次保级再攻破 + 0 票/达上限报警停机）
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
