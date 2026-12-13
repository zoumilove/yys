# -*- coding: utf-8 -*-
"""yys/tasks - 按任务方法名拆分的游戏任务模块集合"""
from .screenshotShowFunc import ScreenshotShowMixin
from .liaotufunc import LiaotuMixin
from .grtpfunc import GrtpMixin
from .yuhunfunc import YuhunMixin
from .tansuofunc import TansuoMixin
from .qilingfunc import QilingMixin
from .aotoNewbiePlot_func import AutoNewbiePlotMixin
from .liudaofunc import LiudaoMixin
from .pzhjfunc import PzhjMixin
from .zyslfunc import ZyslMixin

ALL_TASK_MIXINS = (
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
)

__all__ = [
    'ALL_TASK_MIXINS',
    'ScreenshotShowMixin',
    'LiaotuMixin',
    'GrtpMixin',
    'YuhunMixin',
    'TansuoMixin',
    'QilingMixin',
    'AutoNewbiePlotMixin',
    'LiudaoMixin',
    'PzhjMixin',
    'ZyslMixin',
]
