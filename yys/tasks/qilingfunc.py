# -*- coding: utf-8 -*-
"""yys/tasks/qilingfunc.py - 契灵单刷"""


class QilingMixin:
    """5 契灵单刷"""

    CLICK_NAME = {
        'qiling_tz': '挑战',
        'qiling_jl': '奖励结算',
        'qiling_sj': '点击空白区域',
        'qiling_fq': '放弃结契',
    }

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
