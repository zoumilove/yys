# -*- coding: utf-8 -*-
"""yys/fsm.py - 任务状态机核心框架
状态 = 关注的模板集合 + 匹配回调 + 超时/卡死恢复。
内置：验证点击（帧差）、计次、无匹配诊断（截图+得分）、拟人化等待。
"""
import gc
import random
import time

import cv2
import numpy as np

import action


def _is_oom_error(exc):
    """判断是否为瞬时系统/OpenCV 内存不足异常（可经 GC 休眠自愈）"""
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, cv2.error):
        msg = str(exc).lower()
        return 'insufficient memory' in msg or 'outofmemory' in msg or '(-4:' in msg
    if isinstance(exc, SystemError):
        return isinstance(exc.__cause__, MemoryError) or isinstance(exc.__context__, MemoryError)
    return False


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
        self._total_click_fails = 0  # 跨按钮累计连续验证点击失败次数（超限停机防死循环）
        self.max_shot_fails = 10  # 连续截图失败上限（超限自动停止当前实例，None/0=关闭）
        self.max_click_fails = 15  # 连续点击未生效上限（超限保存诊断图并停止当前实例，None/0=关闭）
        self.max_oom_fails = 5    # 连续 OOM 内存不足上限（超限自动停止当前实例）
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
        self._total_click_fails = 0
        self.last_click = name
        if self._unconfirmed:
            for k in list(self._unconfirmed):
                if k != name:
                    self._unconfirmed.pop(k, None)

    def record_click_fail(self, name, screen=None):
        """累计连续点击未生效次数；超过 max_click_fails 时保存诊断图并停止当前实例"""
        self._total_click_fails += 1
        if self.max_click_fails and self._total_click_fails >= self.max_click_fails:
            path = (action.save_diag(screen, self.worker.game_name,
                                     self.worker.thread_id, f'{self.state}_click_fail')
                    if isinstance(screen, np.ndarray) else None)
            tail = f'，现场图已保存 {path}' if path else ''
            self.stop(
                f'连续 {self._total_click_fails} 次点击 {name} 未生效（界面可能卡死无响应）{tail}，当前实例停止运行'
            )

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
        shot_fails = 0
        oom_streak = 0
        while self.worker.isRunning:
            st = self.states[self.state]
            reused = False
            screen = None
            best = None
            try:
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
                    cand = None
                if not reused:
                    screen = action.screenshot(self.worker.thread_id)
                    if not isinstance(screen, np.ndarray):
                        shot_fails += 1
                        if self.max_shot_fails and shot_fails >= self.max_shot_fails:
                            self.stop(
                                f'连续截图失败 {shot_fails} 次（模拟器可能已断开或崩溃），当前实例停止运行'
                            )
                        cap_txt = f'（{shot_fails}/{self.max_shot_fails}）' if self.max_shot_fails else ''
                        self.worker.message_output(f'截图失败，等待重试{cap_txt}')
                        if self.worker.sleep_fast(0.5):
                            return
                        continue
                    shot_fails = 0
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
                oom_streak = 0
            except Exception as e:
                if not _is_oom_error(e):
                    raise
                screen = None
                self._gone_frame = None
                self._gone_from = None
                oom_streak += 1
                gc.collect()
                if self.max_oom_fails and oom_streak >= self.max_oom_fails:
                    self.stop(
                        f'系统内存持续不足（连续 {oom_streak} 次），当前实例停止运行'
                    )
                self.worker.message_output(
                    f'检测到系统内存紧张，已回收缓存并等待 2.5s 后重试（第 {oom_streak}/{self.max_oom_fails} 次）'
                )
                if self.worker.sleep_fast(2.5):
                    return
                continue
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
                        self.record_click_fail(name, screen)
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
