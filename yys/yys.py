# -*- coding: utf-8 -*-
"""yys.py - 阴阳师游戏模块
任务基于 TaskFSM 状态机：状态 = 关注的模板集合 + 匹配回调 + 超时/卡死恢复。
框架内置：验证点击（帧差）、计次、无匹配诊断（截图+得分）、拟人化等待。
"""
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
        self.native_no_multiscale = False  # ADB 原生 1136x640 下关闭 6x 灰度区多尺度重试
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
        """ADB 原生 1136x640 分辨率且启用 native_no_multiscale 时关闭多尺度重试"""
        if not self.native_no_multiscale:
            return True
        tid = self.worker.thread_id
        is_adb = (tid is not None and 0 <= tid < len(action.adb_enable)
                  and action.adb_enable[tid])
        return not (is_adb and isinstance(screen, np.ndarray)
                    and screen.shape[:2] == (640, 1136))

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
        'lt_jg': '进攻', 'lt_jl': '结算',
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
    # 非关底 Boss 翻车退战参数（顶部血条持续掉血宽限秒数 / 同一怪连续自动退战上限）
    LIUDAO_HP_DROP_RETREAT_SEC = 6.5
    LIUDAO_MAX_RETREAT_RETRIES = 3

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
            {'description': '2 御魂/御灵/活动爬塔', 'func_name': self.yuhunfunc, 'count_default': 240},
            {'description': '3 探索单刷', 'func_name': self.tansuofunc, 'count_default': 240},
            {'description': '4 契灵单刷', 'func_name': self.qilingfunc, 'count_default': 240},
            {'description': '5 新号自动主线剧情', 'func_name': self.aotoNewbiePlot_func, 'count_default': 'inf'},
            {'description': '6 六道之门(净佛刹)', 'func_name': self.liudaofunc, 'count_default': 10},
        ]
        # 功能序号
        self.index = index
        self.cishu_max = cishu_max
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
    # 寮突
    def liaotufunc(self):
        fsm = self._new_fsm()
        fsm.click_delay = {'lt_ks': (0.5, 1.0), 'lt_xz': (0.5, 1.0),
                           'lt_jg': (0.5, 1.0), 'qiling_jl': (0.6, 1.0)}

        def on_match(f, name, pts, h, w, score):
            f.worker.message_output(f'当前点击事件：{name}({self.CLICK_NAME.get(name, name)})')
            f.worker.message_output(f'识别到的坐标点:{pts}')
            # 开始/选择：计次并进入战斗（此后不再匹配开始/选择，避免误点）
            if name in ('lt_ks', 'lt_xz'):
                f.count += 1
                f.worker.message_output('挑战次数：' + str(f.count))
                f.goto('battle')
            elif name == 'qiling_jl':
                # 结算：回到菜单状态
                f.goto('menu')

        fsm.add_state('menu', targets=['lt_ks', 'lt_xz', 'lt_jg', 'qiling_jl'],
                      on_match=on_match, match_mode='order', diag_timeout=90)
        fsm.add_state('battle', targets=['lt_jg', 'qiling_jl'],
                      on_match=on_match, match_mode='order', diag_timeout=180)
        fsm.run('menu', self.cishu_max)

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
    @staticmethod
    def _boss_hp_dropped(screen):
        """检测战斗顶部主怪血条右端 [724..750, 5..15] 是否掉血（跨皮肤通用，<0.1ms）。
        返回 True=明确掉血（右端呈中性暗槽，抗暗色弹窗误判），False=满血红条，None=非标准分辨率或被闪光特效遮挡"""
        if not isinstance(screen, np.ndarray) or screen.shape[:2] != (640, 1136):
            return None
        tail = screen[5:15, 724:750]
        r = tail[:, :, 0].astype(np.int16)
        g = tail[:, :, 1].astype(np.int16)
        b = tail[:, :, 2].astype(np.int16)
        red_ratio = float(np.mean((r > 110) & ((r - g) > 45) & ((r - b) > 45)))
        if red_ratio >= 0.70:
            return False
        dark_ratio = float(np.mean(
            (r < 75) & (g < 65) & (b < 65) & ((r - g) <= 25) & ((r - b) <= 25)
        ))
        if red_ratio < 0.25 and dark_ratio >= 0.70:
            return True
        return None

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
        fsm.hp_drop_since = None      # 顶部主怪血条连续掉血起始时间戳
        fsm.retreat_retries = 0       # 同一怪连续自动退战次数（胜利后清零，防死循环）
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
                        f.hp_drop_since = None
                        return 'battle'
                if f.need_mark_mid:
                    if f.worker.sleep_fast(0.65):
                        f.stop()
                    xy = action.cheat(MID_MOB_POS, 20, 14)
                    action.touch(xy, f.worker.thread_id)
                    f.need_mark_mid = False
                    f.hp_drop_since = None
                    f.worker.message_output(f'{f.in_mark_battle or "战斗"}：标记最中间小怪 {xy}')
                    return 'battle'
                # 非关底 Boss（in_mark_battle 非空）翻车检测：我方阵亡秒退 或 主怪血量持续减少超时退战重打
                if f.in_mark_battle and f.retreat_retries < self.LIUDAO_MAX_RETREAT_RETRIES:
                    now = time.time()
                    if now - f.retreat_sent_ts >= RETREAT_COOLDOWN_SEC:
                        reason = None
                        dead_tpl = f._want_for('ld_ally_dead', screen)
                        if dead_tpl is not None and action.locate(screen, dead_tpl, 0, multiscale=ms):
                            reason = '检测到我方式神阵亡'
                        else:
                            hp_drop = self._boss_hp_dropped(screen)
                            if hp_drop is True:
                                if f.hp_drop_since is None:
                                    f.hp_drop_since = now
                                elif now - f.hp_drop_since >= self.LIUDAO_HP_DROP_RETREAT_SEC:
                                    reason = f'怪物血量持续减少 {now - f.hp_drop_since:.1f}秒 未清场'
                            elif hp_drop is False:
                                f.hp_drop_since = None
                        if reason:
                            ret_xy = action.cheat(BATTLE_RET_POS, 14, 14)
                            action.touch(ret_xy, f.worker.thread_id)
                            f.retreat_retries += 1
                            f.retreat_sent_ts = now
                            f.hp_drop_since = None
                            f.worker.message_output(
                                f'{f.in_mark_battle}：{reason}，点击左上角返回重打 {ret_xy}'
                                f'（第{f.retreat_retries}/{self.LIUDAO_MAX_RETREAT_RETRIES}次）')
                            if f.retreat_retries >= self.LIUDAO_MAX_RETREAT_RETRIES:
                                f.worker.message_output(
                                    f'{f.in_mark_battle}：已达连续退战上限，下次重进后改为正常打完')
                return 'battle'
            f.hp_drop_since = None
            if f.state == 'battle':
                return 'main'
            return None

        def on_match(f, name, pts, h, w, score):
            ms = f._use_multiscale(f._screen)
            if f.slow_poll:
                f.worker.message_output('战斗结束，恢复检测')
            # 非战斗/非选怪过渡界面出现时，重置开局标中间小怪与连续退战上下文（避免串到关底Boss）
            if name not in ('ld_jingying', 'ld_putong', 'ld_tiaozhan', 'ld_chongxin_tz',
                            'ld_retreat_popup', 'ld_xuanshang_popup', 'zhunbei', 'jujue',
                            'queding', 'queren', 'ld_popup_queren'):
                f.pending_mark = ''
                f.pending_mark_ts = 0.0
                f.in_mark_battle = ''
                f.need_mark_mid = False
                f.hp_drop_since = None
                f.retreat_retries = 0
                f.retreat_sent_ts = 0.0
            # 战斗内确认退战弹窗：刷新退战冷却，避免确认后淡出瞬间重复点击左上角返回
            if name == 'ld_popup_queren' and f.state == 'battle':
                f.hp_drop_since = None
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
            # 仍在战斗中（底层有战斗返回图标）→ 点右侧黄色“确定”(669,389)退回岛屿重打；
            # 战斗已结算（底层已切到选技能/奖励）→ 点左侧红色“取消”(467,389)保留奖励继续
            if name == 'ld_retreat_popup':
                txt_roi = (max(0, pts[0] - w // 2 - 15), max(0, pts[1] - h // 2 - 15), w + 30, h + 30)
                if _is_in_battle(f, f._screen):
                    f.worker.message_output('检测到退战确认弹窗（仍在战斗中）：点击确定退回重打')
                    f.hp_drop_since = None
                    f.retreat_sent_ts = time.time()
                    custom_click(f, name, (669, 389), w=90, h=28, roi=txt_roi,
                                 gone=(name, pts, w, h))
                else:
                    f.worker.message_output('检测到退战确认弹窗（战斗已结算）：点击取消保留奖励')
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

            # 6.5 混沌精英 / 鏖战小怪进入战斗（挑战 / 失败重新挑战）：缩短进战等待并开启开局标中间小怪（关底Boss不触发）
            if name == 'ld_tiaozhan':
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
                if mark_tag:
                    f.worker.message_output(f'{mark_tag}：点击挑战并准备标记最中间小怪')
                    btn_roi = (max(0, pts[0] - w // 2 - 20), max(0, pts[1] - h // 2 - 20), w + 40, h + 40)
                    if custom_click(f, 'ld_tiaozhan_mark', pts, w=w, h=max(10, h - 10), roi=btn_roi,
                                    gone=('ld_tiaozhan', pts, w, h)):
                        f.pending_mark = ''
                        f.pending_mark_ts = 0.0
                        f.in_mark_battle = mark_tag
                        f.need_mark_mid = True
                        f.hp_drop_since = None
                        f.retreat_sent_ts = 0.0
                    return True

            if name == 'ld_chongxin_tz' and f.in_mark_battle:
                f.worker.message_output(f'{f.in_mark_battle}失败：点击重新挑战并准备重新标记最中间小怪')
                btn_roi = (max(0, pts[0] - w // 2 - 20), max(0, pts[1] - h // 2 - 20), w + 40, h + 40)
                if custom_click(f, 'ld_tiaozhan_mark', pts, w=w, h=max(10, h - 10), roi=btn_roi,
                                gone=('ld_chongxin_tz', pts, w, h)):
                    f.need_mark_mid = True
                    f.hp_drop_since = None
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
    # 探索模块
    # ============================================================
    # 探索单刷（已接入功能列表）
    def tansuofunc(self):
        self._tansuo_loop(self.TansuoMode.SINGLE)

    class TansuoMode:
        """探索模式配置"""
        SINGLE = 0      # 单刷
        DRIVER = 1      # 司机
        FIGHTER = 2     # 打手

    # 探索模式配置表
    TANSUO_CONFIG = {
        TansuoMode.SINGLE: {
            'count_key': 'tansuo',          # 计次图标
            'map_targets': ['kb', 'jian2', 'boss', 'jian', 'boss2', 'ts_baoxiang', 'hdjl'],
            'menu_targets': ['tansuo', 'jujue', 'querenyuhun', 'ying', 'jiangli', 'jixu', 'c28', 'c5', 'c3', 'c4', 'c2', 'ditu', 'ts_baoxiang', 'ts_hdjl', 'zd_qd', 'zd_tz', 'kb', 'zd_tz2', 'hdjl'],
            'need_move': True,              # 需要随机移动
            'max_refresh': 3000,
        },
        TansuoMode.DRIVER: {
            'count_key': 'tansuo',
            'map_targets': ['kb', 'jian2', 'boss', 'jian', 'boss2', 'ts_baoxiang', 'hdjl'],
            'menu_targets': ['tansuo', 'jujue', 'querenyuhun', 'ying', 'jiangli', 'jixu', 'c28', 'c5', 'c3', 'c4', 'c2', 'ditu', 'ts_baoxiang', 'ts_hdjl', 'zd_qd', 'zd_tz', 'kb', 'zd_tz2', 'hdjl'],
            'need_move': True,
            'max_refresh': 3000,
        },
        TansuoMode.FIGHTER: {
            'count_key': 'tansuo',
            'map_targets': ['ts_baoxiang', 'hdjl'],
            'menu_targets': ['jujue', 'querenyuhun', 'ying', 'jiangli', 'jixu', 'ditu', 'ts_baoxiang', 'ts_hdjl', 'zd_qd', 'hdjl'],
            'need_move': False,
            'max_refresh': 3000,
        },
    }

    def _tansuo_loop(self, mode):
        """探索主循环（状态机版）：guding出现=地图界面，否则=菜单/结算界面"""
        cfg = self.TANSUO_CONFIG[mode]
        fsm = self._new_fsm()
        fsm.cfg = cfg
        fsm.refresh = 0
        move_directions = [(600, 520), (600, 540), (600, 520), (650, 540),
                           (700, 520), (750, 540), (800, 520), (800, 540)]

        def on_frame(f, screen):
            # 地图判定：guding 出现 → 地图界面，否则菜单/结算界面
            want = f.worker.imgs.get('guding')
            return 'map' if want is not None and action.locate(screen, want, 0) else 'menu'

        def on_map_match(f, name, pts, h, w, score):
            f.worker.message_output(f'点击{name}')

        def on_map_no_match(f):
            # 地图中未找到目标 → 随机移动
            direction = random.choice(move_directions)
            f.worker.message_output(f'移动至:{direction}')
            action.touch(action.cheat(direction, 30, 30), f.worker.thread_id)

        def on_menu_match(f, name, pts, h, w, score):
            new_refresh = f.refresh + 1 if f.last_click == name else 0
            # 计次
            if cfg['count_key'] and name == cfg['count_key'] and new_refresh == 0:
                f.count += 1
                f.worker.message_output(f'探索次数：{f.count}/{f.worker.cishu_max}')
            if new_refresh > cfg['max_refresh']:
                f.stop('重复点击过多，退出')
            f.refresh = new_refresh
            f.worker.message_output(name)

        fsm.add_state('map', targets=cfg['map_targets'], on_match=on_map_match,
                      on_frame=on_frame, on_no_match=on_map_no_match,
                      match_mode='order', delay=(0.5, 0.5),
                      no_match_sleep=(0.3, 0.6), diag_timeout=120)
        fsm.add_state('menu', targets=cfg['menu_targets'], on_match=on_menu_match,
                      on_frame=on_frame, match_mode='order',
                      delay=(0.15, 0.3), diag_timeout=120)
        fsm.run('menu', self.cishu_max)
