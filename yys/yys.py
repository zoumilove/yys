# -*- coding: utf-8 -*-
"""yys.py - 阴阳师游戏模块入口
核心状态机位于 yys/fsm.py，共享图像工具位于 yys/common.py，
各玩法任务按方法名独立拆分在 yys/tasks/<方法名>.py，此处仅负责组装 Worker 与注册任务列表。
"""
import time

from PyQt6.QtCore import QObject, pyqtSignal

import action
if __package__:
    from .common import CommonMixin
    from .fsm import TaskFSM, TaskStopped
    from .tasks import (
        ALL_TASK_MIXINS,
        AutoNewbiePlotMixin,
        GrtpMixin,
        LiaotuMixin,
        LiudaoMixin,
        PzhjMixin,
        QilingMixin,
        ScreenshotShowMixin,
        TansuoMixin,
        YuhunMixin,
        ZyslMixin,
    )
else:
    from common import CommonMixin
    from fsm import TaskFSM, TaskStopped
    from tasks import (
        ALL_TASK_MIXINS,
        AutoNewbiePlotMixin,
        GrtpMixin,
        LiaotuMixin,
        LiudaoMixin,
        PzhjMixin,
        QilingMixin,
        ScreenshotShowMixin,
        TansuoMixin,
        YuhunMixin,
        ZyslMixin,
    )


def _merge_click_names():
    merged = {}
    for mixin in ALL_TASK_MIXINS:
        merged.update(getattr(mixin, 'CLICK_NAME', {}))
    return merged


class Worker(
    QObject,
    CommonMixin,
    ScreenshotShowMixin,
    LiaotuMixin,
    GrtpMixin,
    YuhunMixin,
    TansuoMixin,
    QilingMixin,
    AutoNewbiePlotMixin,
    LiudaoMixin,
    PzhjMixin,
    ZyslMixin,
):
    finished = pyqtSignal(int)
    progress = pyqtSignal(str, int)

    # 汇总所有任务模块的事件点击名（日志显示用，支持跨模块共用模板名查询）
    CLICK_NAME = _merge_click_names()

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
            {'description': '6 六道之门(净佛刹)', 'func_name': self.liudaofunc, 'count_default': 240},
            {'description': '7 新号自动主线剧情', 'func_name': self.aotoNewbiePlot_func, 'count_default': 'inf'},
            {'description': '8 牌中幻境', 'func_name': self.pzhjfunc, 'count_default': 240},
            {'description': '9 罪狱试炼', 'func_name': self.zyslfunc, 'count_default': 900},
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


__all__ = ['TaskFSM', 'TaskStopped', 'Worker', 'time']
