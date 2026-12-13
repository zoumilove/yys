# -*- coding: utf-8 -*-
"""重构回归测试：无需模拟器/显示器，python extra/test_refactor.py 运行
覆盖：模板匹配、ROI、帧差、点击验证、拟人化参数、诊断、TaskFSM 状态机全流程
"""
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'yys'))

import cv2
import numpy as np
import action
from yys import TaskFSM, TaskStopped, Worker

PASS = []


def ok(name):
    PASS.append(name)
    print(f'[PASS] {name}')


def main():
    # ---- 1. load_imgs ----
    imgs = action.load_imgs('yys')
    assert len(imgs) > 0, '模板加载失败'
    ok(f'load_imgs 加载 {len(imgs)} 个模板')

    rng = np.random.default_rng(42)
    tpl = rng.integers(0, 255, (60, 100, 3), dtype=np.uint8)      # 纹理模板
    tpl2 = rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
    target = rng.integers(0, 255, (700, 1136, 3), dtype=np.uint8)
    target[300:360, 500:600] = tpl

    # ---- 2. locate 坐标与误匹配 ----
    want = [tpl, 0.95, 'test_tpl', None]
    pts = action.locate(target, want)
    assert pts and abs(pts[0][0] - 550) <= 2 and abs(pts[0][1] - 330) <= 2, f'locate坐标错误 {pts[:1]}'
    assert len(pts) == 1, f'噪声背景误匹配 {len(pts)}'
    ok('locate 单一命中且坐标正确')

    # ---- 3. locate_best / locate_ordered ----
    want2 = [tpl2, 0.95, 'noise', None]
    best = action.locate_best(target, [('noise', want2), ('real', want)])
    assert best[0] == 'real', 'locate_best 选错模板'
    # locate_ordered 按列表顺序跳过未命中继续找
    hit = action.locate_ordered(target, [('noise', want2), ('real', want)])
    assert hit and hit[0] == 'real', 'locate_ordered 应跳过未命中的noise继续找到real'
    hit = action.locate_ordered(target, [('real', want), ('noise', want2)])
    assert hit[0] == 'real' and abs(hit[1][0] - 550) <= 2, 'locate_ordered 顺序/坐标错误'
    assert hit[2] == 60 and hit[3] == 100, f'locate_ordered 返回尺寸错误 {hit[2:]}'
    # 双命中时按列表优先级（而非得分）取首个
    hit2 = action.locate_ordered(target, [('real2', [tpl, 0.95, 'real2', None]), ('real', want)])
    assert hit2[0] == 'real2', 'locate_ordered 未按列表优先级取首个'
    ok('locate_best / locate_ordered')

    # ---- 4. ROI ----
    roi_want = [tpl, 0.95, 'roi_tpl', (400, 200, 300, 300)]
    pts2 = action.locate(target, roi_want)
    assert pts2 and abs(pts2[0][0] - 550) <= 2, 'ROI偏移计算错误'
    assert action.locate(target, [tpl, 0.95, 'roi_miss', (0, 0, 300, 300)]) == [], 'ROI应无匹配'
    ok('ROI 匹配与偏移')

    # ---- 5. locate_scores ----
    scores = action.locate_scores(target, [('real', want), ('noise', want2)])
    assert scores['real'] > 0.99 and scores['noise'] < 0.5
    ok('locate_scores 诊断得分')

    # ---- 6. frame_diff ----
    a = np.zeros((300, 400, 3), dtype=np.uint8)
    b = a.copy()
    b[100:200, 100:200] = 255
    assert action.frame_diff(a, b) > 0.05
    assert action.frame_diff(a, b, roi=(100, 100, 50, 50)) > 0.2
    assert action.frame_diff(a, b, roi=(0, 0, 50, 50)) < 1e-6
    assert action.frame_diff(a, None) == 1.0 and action.frame_diff(a, b[:, :200]) == 1.0
    ok('frame_diff 全图/ROI/异常输入')

    # ---- 7. cheat / human_delay ----
    for _ in range(100):
        x, y = action.cheat((500, 500), 60, 60)
        assert isinstance(x, int) and isinstance(y, int) and 455 <= x <= 545
        t = action.human_delay(0.2, 0.6)
        assert 0.2 <= t < 3.6
    ok('cheat / human_delay 范围')

    # ---- 8. save_diag ----
    path = action.save_diag(target, 'yys', 0, 'test_state')
    assert path and os.path.exists(path)
    os.remove(path)
    ok('save_diag 保存诊断截图')

    # ---- 9. templates.json 非法值容错 ----
    t = action._load_template_cfg('nonexist_game')
    assert t == {}, '不存在的游戏配置应为空dict'
    ok('模板配置加载容错')

    # ================= TaskFSM =================
    tplA = rng.integers(0, 255, (50, 80, 3), dtype=np.uint8)
    tplB = rng.integers(0, 255, (50, 80, 3), dtype=np.uint8)
    tplG = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)

    def make_frame(t, pos):
        f = rng.integers(0, 255, (700, 1136, 3), dtype=np.uint8)
        f[pos[1]:pos[1] + t.shape[0], pos[0]:pos[0] + t.shape[1]] = t
        return f

    frameA, frameB, frameG = make_frame(tplA, (300, 300)), make_frame(tplB, (500, 300)), make_frame(tplG, (100, 100))

    class MockWorker:
        def __init__(self, imgs_):
            self.imgs = imgs_
            self.game_name = 'yys'
            self.thread_id = 0
            self.isRunning = True
            self.cishu_max = 3
            self.msgs = []

        def message_output(self, m):
            self.msgs.append(m)

        def sleep_fast(self, t=0):
            time.sleep(0.01)
            return not self.isRunning

    mimgs = {'a': [tplA, 0.95, 'a', None], 'b': [tplB, 0.95, 'b', None],
             'guding': [tplG, 0.95, 'guding', None]}

    orig_screenshot, orig_touch = action.screenshot, action.touch
    state = {'frame': frameA, 'flip': True, 'fail_once': False}
    action.screenshot = lambda tid: state['frame'].copy()

    def fake_touch(pos, tid):
        if not state['flip']:
            return
        if state['fail_once']:
            state['fail_once'] = False
            return
        state['frame'] = frameB if state['frame'] is frameA else frameA

    action.touch = fake_touch

    def on_a(f, name, pts, h, w, score):
        if f.prev_match != 'a':
            f.count += 1
        f.goto('battle')

    def on_b(f, name, pts, h, w, score):
        f.goto('menu')

    def build(fsm):
        fsm.add_state('menu', targets=['a'], on_match=on_a, match_mode='order',
                      delay=(0.05, 0.05), no_match_sleep=(0.05, 0.05))
        fsm.add_state('battle', targets=['b'], on_match=on_b, match_mode='order',
                      delay=(0.05, 0.05), no_match_sleep=(0.05, 0.05))

    # 测试A：基本流程 + 计次上限
    w1 = MockWorker(mimgs)
    fsm = TaskFSM(w1)
    build(fsm)
    fsm.run('menu', 3)
    assert any('次数已达上限' in m for m in w1.msgs), '未输出次数上限'
    assert not any(m.startswith('错误') for m in w1.msgs)
    ok('FSM 基本流程 + 计次上限')

    # 测试B：点击失败→重试→计次不膨胀
    w2 = MockWorker(mimgs)
    fsm2 = TaskFSM(w2)
    build(fsm2)
    state['frame'] = frameA
    state['fail_once'] = True
    fsm2.run('menu', 3)
    assert any('次数已达上限' in m for m in w2.msgs)
    ok('FSM 点击失败重试且计次不膨胀')

    # 测试C：click_and_verify 全失败返回False（快速参数）
    state['frame'] = frameA
    state['flip'] = False
    assert action.click_and_verify((300, 300), 0, frameA, timeout=0.3, retries=1, poll=0.1) is False
    state['flip'] = True
    ok('click_and_verify 失败路径')

    # 测试D：stop() 正常终止
    w3 = MockWorker(mimgs)
    fsm3 = TaskFSM(w3)
    fsm3.add_state('menu', targets=['a'], match_mode='order',
                   on_match=lambda f, n, p, h, w, s: f.stop('体力不足，脚本停止'),
                   no_match_sleep=(0.05, 0.05))
    fsm3.run('menu', 3)
    assert any('体力不足' in m for m in w3.msgs)
    assert not any(m.startswith('错误') for m in w3.msgs)
    ok('FSM stop() 正常终止')

    # 测试E：on_frame 状态切换 + on_no_match
    w4 = MockWorker(mimgs)
    fsm4 = TaskFSM(w4)
    state['frame'] = frameG

    def on_frame(f, screen):
        return 'map' if action.locate(screen, f.worker.imgs['guding'], 0) else 'menu'

    moved = {'n': 0}
    fsm4.add_state('menu', targets=['a'], on_frame=on_frame, on_match=on_b,
                   match_mode='order', no_match_sleep=(0.03, 0.03))
    fsm4.add_state('map', targets=['a'], on_frame=on_frame,
                   on_no_match=lambda f: moved.__setitem__('n', moved['n'] + 1),
                   match_mode='order', no_match_sleep=(0.03, 0.03))
    threading.Timer(0.5, lambda: setattr(w4, 'isRunning', False)).start()
    fsm4.run('menu', float('inf'))
    assert moved['n'] > 0, 'on_no_match 未触发'
    ok('FSM on_frame / on_no_match')

    # 测试F：缺模板警告
    w5 = MockWorker(mimgs)
    fsm5 = TaskFSM(w5)
    fsm5.add_state('s', targets=['a', 'nonexist_tpl'], on_match=lambda *a: None)
    threading.Timer(0.3, lambda: setattr(w5, 'isRunning', False)).start()
    fsm5.run('s', float('inf'))
    assert any('模板不存在' in m for m in w5.msgs)
    ok('FSM 缺模板警告')

    # 测试G：goto 未注册状态报错
    w6 = MockWorker(mimgs)
    fsm6 = TaskFSM(w6)
    fsm6.add_state('menu', targets=['a'], match_mode='order',
                   on_match=lambda f, n, p, h, w, s: f.goto('ghost'),
                   no_match_sleep=(0.03, 0.03), verify=False)
    state['frame'] = frameA  # 画面需含模板'a'才能触发on_match
    threading.Timer(0.3, lambda: setattr(w6, 'isRunning', False)).start()
    fsm6.run('menu', float('inf'))
    assert any('不存在状态' in m for m in w6.msgs), f'未输出状态错误: {w6.msgs}'
    ok('FSM goto 未注册状态明确报错')

    # 测试H：卡死恢复 on_stuck（验证点击永远失败，快速触发）
    w7 = MockWorker(mimgs)
    fsm7 = TaskFSM(w7)
    state['frame'] = frameA
    stuck = {'n': 0}

    def on_stuck(f):
        stuck['n'] += 1
        f.worker.isRunning = False

    saved_cav = action.click_and_verify
    action.click_and_verify = lambda *a, **k: False  # 模拟点击验证失败
    fsm7.add_state('menu', targets=['a'], match_mode='order', verify=True,
                   stuck_limit=3, on_stuck=on_stuck, no_match_sleep=(0.03, 0.03))
    fsm7.run('menu', float('inf'))
    action.click_and_verify = saved_cav
    assert stuck['n'] == 1, f'on_stuck 未触发 {stuck}'
    ok('FSM 卡死恢复')

    # 测试I：计次沿补充判据 match_gap（整轮无命中后挑战重现应计次）
    w8 = MockWorker(mimgs)
    fsm8 = TaskFSM(w8)

    def on_count_edge(f, name, pts, h, w, score):
        # 只依赖 match_gap：prev_match 为 None（首帧）不应影响此测试
        if f.match_gap > 10.0:
            f.count += 1
        f.worker.isRunning = False

    fsm8.add_state('s', targets=['a'], on_match=on_count_edge, match_mode='order',
                   no_match_sleep=(0.03, 0.03), verify=False)
    fsm8._last_match_ts = time.time() - 30.0  # 模拟30秒无命中
    state['frame'] = frameA
    fsm8.run('s', float('inf'))
    assert fsm8.count == 1, f'match_gap 判据失效 {fsm8.count}'
    ok('FSM match_gap 计次沿补充判据')

    # 测试J：Worker 构造 + finished 信号 + index 防护
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    worker = Worker(0)
    descs = [f['description'] for f in worker.func]
    assert descs == ['0 屏幕截图并保存', '1 寮突', '2 个人突破', '3 御魂/御灵/活动爬塔',
                     '4 探索困28单刷', '5 契灵单刷', '6 六道之门(净佛刹)', '7 新号自动主线剧情',
                     '8 牌中幻境', '9 罪狱试炼'], descs
    assert worker.func[4]['retreat_default'] == 4 and worker.func[4]['auto_grtp_default'] is True
    assert not hasattr(Worker, 'TansuoMode') and not hasattr(Worker, '_tansuo_loop')
    got = []
    worker.finished.connect(lambda tid: got.append(tid))
    worker.run()  # index=None → 报错但 finished 仍发出
    assert got == [0], 'finished 信号未发出'
    ok('Worker 构造 / func 列表 / finished 信号防护')

    # 测试K：困28辅助方法校验（贴边过滤居中优选、困难红度、亮度守卫）
    assert Worker._k28_pick_monster([[40, 260], [520, 260], [1080, 260]]) == [520, 260]
    assert Worker._k28_pick_monster([[40, 260], [1090, 260]]) == [1090, 260]
    assert Worker._k28_pick_monster([]) is None
    ok('困28 小怪居中优选辅助函数校验')

    # 测试M：六道之门（净佛刹）19张原图路由与多目标定位校验
    ld_dir = os.path.join(ROOT, 'yys', 'ldpng')
    if os.path.isdir(ld_dir):
        ld_imgs = action.load_imgs('yys')
        ld_wants = [(n, ld_imgs[n]) for n in Worker.LIUDAO_TARGETS if n in ld_imgs]
        expected_first = {
            '01_开启.png': 'ld_kaiqi_entry',
            '02_确定.png': 'ld_queding',
            '03_开启.png': 'ld_kaiqi_start',
            '04_选择.png': 'ld_xuanze_faqi',
            '05_选择.png': 'ld_xuanze_skill',
            '06_神秘.png': 'ld_map_shenmi',
            '07_神秘之屿.png': 'ld_title_shenmi',
            '08_混沌.png': 'ld_map_shenmi',  # 同图含神秘+混沌，神秘优先级高于混沌
            '09_鏖战.png': 'ld_map_aozhan',
            '10_鏖战之屿.png': 'ld_putong',
            '11_挑战.png': 'ld_tiaozhan',
            '12_点击最后一个选择.png': 'ld_xuanze_skill',
            '13_点击获得奖励.png': 'ld_jiangli',
            '14_点击淬炼之屿.png': 'ld_map_cuilian',
            '15_淬炼之屿点击右下角离开.png': 'ld_likai',
            '16_有幸运宝匣点击右下角离开.png': 'ld_likai',
            '17_点击挑战.png': 'ld_tiaozhan',
            '18_点击极点俩次.png': 'ld_end_jiangli',
            '19_混沌精英.png': 'ld_jingying',
            '20_宁息.png': 'ld_map_ningxi',
            '21_重新挑战.png': 'ld_chongxin_tz',
            '23_唤息弹窗.png': 'ld_huanxi_popup',
        }
        # 校验选岛优先级：淬炼 > 神秘 > 宁息 > 鏖战 > 混沌
        t_idx = {n: i for i, n in enumerate(Worker.LIUDAO_TARGETS)}
        assert (t_idx['ld_map_cuilian'] < t_idx['ld_map_shenmi']
                < t_idx['ld_map_ningxi'] < t_idx['ld_map_aozhan']
                < t_idx['ld_map_hundun']), '六道选岛优先级顺序错误'
        ld_frames = {}
        for fname, exp in expected_first.items():
            fpath = os.path.join(ld_dir, fname)
            bgr = cv2.imdecode(np.fromfile(fpath, np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None, f'读取失败: {fpath}'
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ld_frames[fname] = rgb
            hit = action.locate_ordered(rgb, ld_wants)
            assert hit is not None and hit[0] == exp, f'{fname}: 期望 {exp}, 实际 {hit}'
        # 多目标定位数量校验
        assert len(action.locate(ld_frames['04_选择.png'], ld_imgs['ld_xuanze_faqi'], 0)) == 3
        assert len(action.locate(ld_frames['05_选择.png'], ld_imgs['ld_xuanze_skill'], 0)) == 3
        assert len(action.locate(ld_frames['12_点击最后一个选择.png'], ld_imgs['ld_xuanze_skill'], 0)) == 4
        assert len(action.locate(ld_frames['10_鏖战之屿.png'], ld_imgs['ld_putong'], 0)) == 2
        # 校验 01/03 互斥：03_开启不应误命中 ld_kaiqi_entry，01_开启不应误命中 ld_kaiqi_start
        assert not action.locate(ld_frames['03_开启.png'], ld_imgs['ld_kaiqi_entry'], 0)
        assert not action.locate(ld_frames['01_开启.png'], ld_imgs['ld_kaiqi_start'], 0)
        ok('六道之门 19 张原图路由与多目标定位校验')

        # 测试N：六道之门 liudaofunc 完整一局端到端回放（含局部 ROI 验证、本体落点、两步结算与上限停止）
        # 构造卷轴已关掉后的结算底页帧（清除中央奖励卷轴，保留左侧“极”）
        f18_base = ld_frames['18_点击极点俩次.png'].copy()
        f18_base[80:530, 300:860] = 20
        ld_frames['18_底页.png'] = f18_base
        seq = [
            '01_开启.png', '02_确定.png', '03_开启.png', '04_选择.png', '05_选择.png',
            '14_点击淬炼之屿.png', '15_淬炼之屿点击右下角离开.png', '23_唤息弹窗.png',
            '06_神秘.png', '07_神秘之屿.png',
            '09_鏖战.png', '10_鏖战之屿.png', '11_挑战.png', '21_重新挑战.png',
            '12_点击最后一个选择.png', '13_点击获得奖励.png',
            '16_有幸运宝匣点击右下角离开.png', '19_混沌精英.png',
            '17_点击挑战.png', '18_点击极点俩次.png', '18_底页.png', '01_开启.png',
        ]
        wld = Worker(0)
        wld.cishu_max = 1
        wld.isRunning = True
        wld.imgs = ld_imgs
        ld_msgs = []
        wld.message_output = lambda m: ld_msgs.append(m)
        wld.sleep_fast = lambda t=0: not wld.isRunning  # 加速离线回放
        replay = {'idx': 0, 'clicks': [], 'rois': []}

        def ld_shot(tid):
            return ld_frames[seq[min(replay['idx'], len(seq) - 1)]].copy()

        def ld_cav(pos, tid, ref, **k):
            cur = seq[min(replay['idx'], len(seq) - 1)]
            replay['clicks'].append((cur, list(pos)))
            replay['rois'].append((cur, k.get('roi'), k.get('retries')))
            replay['idx'] += 1
            return True

        saved_shot, saved_cav2 = action.screenshot, action.click_and_verify
        action.screenshot = ld_shot
        action.click_and_verify = ld_cav
        try:
            wld.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = saved_shot, saved_cav2

        assert not any('错误' in m for m in ld_msgs), [m for m in ld_msgs if '错误' in m]
        assert any('六道之门次数：1/1' in m for m in ld_msgs), ld_msgs
        assert any('本轮（第1轮）完成，耗时' in m for m in ld_msgs), ld_msgs
        assert any('次数已达上限' in m for m in ld_msgs), ld_msgs
        # 所有点击必须携带局部 ROI 且 retries=0（严禁盲目重戳误触重叠按钮如离开→唤息）
        assert all(r is not None for _, r, _ in replay['rois']), [x for x in replay['rois'] if x[1] is None]
        assert all(rt == 0 for _, _, rt in replay['rois']), [x for x in replay['rois'] if x[2] != 0]
        clicks_by_step = {}
        for s, p in replay['clicks']:
            clicks_by_step.setdefault(s, []).append(p)
        # 回到 01_开启 时直接停止，不应触发第 2 次点击
        assert len(clicks_by_step['01_开启.png']) == 1, clicks_by_step['01_开启.png']
        # 04_法器三选一 & 05_技能三选一：仅在 1 号与 3 号位随机选，不能点 2 号位 (x ≈ 569)
        p04 = clicks_by_step['04_选择.png'][0]
        assert not (450 < p04[0] < 700), f'法器三选一误点了中间第2项: {p04}'
        p05 = clicks_by_step['05_选择.png'][0]
        assert not (450 < p05[0] < 700), f'开局技能三选一误点了中间第2项: {p05}'
        # 07_神秘之屿：点击左上角返回箭头 (36, 40) 附近
        p07 = clicks_by_step['07_神秘之屿.png'][0]
        assert p07[0] < 70 and p07[1] < 70, f'神秘之屿未点左上角返回: {p07}'
        # 10_鏖战之屿：点击最右侧普通怪本体 (x ≈ 726, y ≈ 296)
        p10 = clicks_by_step['10_鏖战之屿.png'][0]
        assert p10[0] > 690 and p10[1] > 250, f'鏖战之屿未点最右普通怪本体: {p10}'
        # 19_混沌精英：点击精英怪本体 (x ≈ 638, y ≈ 273)
        p19 = clicks_by_step['19_混沌精英.png'][0]
        assert p19[0] > 600 and p19[1] > 235, f'混沌精英未点精英怪本体: {p19}'
        # 23_唤息弹窗：必须点左侧红色“取消”按钮 (467, 389)，绝不能点右侧“确认” (669, 389)
        p23 = clicks_by_step['23_唤息弹窗.png'][0]
        assert 390 < p23[0] < 544 and 364 < p23[1] < 414, f'唤息弹窗未点取消: {p23}'
        # 21_重新挑战：点击左侧红色“重新挑战”按钮 (467, 389) 附近
        p21 = clicks_by_step['21_重新挑战.png'][0]
        assert 390 < p21[0] < 544 and 364 < p21[1] < 414, f'重新挑战落点偏移: {p21}'
        # 12_点击最后一个选择：点击最右侧第 4 个按钮 (x ≈ 966)
        p12 = clicks_by_step['12_点击最后一个选择.png'][0]
        assert p12[0] > 900, f'技能四选一未点最右: {p12}'
        # 18_结算：先经 ld_end_jiangli 关卷轴，再经 ld_end_ji 退底页，均点左侧极区域
        for step_k in ('18_点击极点俩次.png', '18_底页.png'):
            assert len(clicks_by_step[step_k]) == 1, clicks_by_step
            p18 = clicks_by_step[step_k][0]
            assert p18[0] < 240 and p18[1] < 240, f'{step_k} 未点左侧极区域: {p18}'
        ok('六道之门 liudaofunc 全流程端到端回放（本体落点/局部ROI/两步结算/上限停止）')

        # 测试O：鏖战之屿防进岛抢跑（首帧遮挡右侧普通怪只检出左侧 → 0.5s 复查后检出右侧 → 最终点击右侧本体）
        f10_left_only = ld_frames['10_鏖战之屿.png'].copy()
        f10_left_only[150:260, 580:720] = 0  # 模拟右侧普通标签尚未淡入
        wld2 = Worker(0)
        wld2.cishu_max = 1
        wld2.isRunning = True
        wld2.imgs = ld_imgs
        wld2.message_output = lambda m: None
        wld2.sleep_fast = lambda t=0: not wld2.isRunning
        recheck_state = {'shots': 0, 'clicked': None, 'roi': None}

        def shot_recheck(tid):
            recheck_state['shots'] += 1
            return f10_left_only.copy() if recheck_state['shots'] == 1 else ld_frames['10_鏖战之屿.png'].copy()

        def click_recheck(pos, tid, ref, **k):
            recheck_state['clicked'] = list(pos)
            recheck_state['roi'] = k.get('roi')
            wld2.isRunning = False
            return True

        saved_shot, saved_cav2 = action.screenshot, action.click_and_verify
        action.screenshot = shot_recheck
        action.click_and_verify = click_recheck
        try:
            wld2.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = saved_shot, saved_cav2
        assert recheck_state['shots'] >= 2, f'未触发单怪偏左复查: {recheck_state}'
        assert recheck_state['roi'] is not None, '选怪验证未传局部 ROI'
        assert recheck_state['clicked'] is not None and recheck_state['clicked'][0] > 690, (
            f'复查后仍未点最右侧普通怪本体: {recheck_state["clicked"]}'
        )
        ok('鏖战之屿单怪偏左防抢跑复查校验')

        # 测试P：切入挑战页竞态校验（首帧为过渡态仅现偏左普通标签 → 复查帧出现挑战按钮 → 跳过误戳怪，直接点挑战）
        f11_no_tz = ld_frames['11_挑战.png'].copy()
        f11_no_tz[480:635, 950:1130] = 0  # 模拟右下角挑战按钮尚未淡入
        wld3 = Worker(0)
        wld3.cishu_max = 1
        wld3.isRunning = True
        wld3.imgs = ld_imgs
        wld3.message_output = lambda m: None
        wld3.sleep_fast = lambda t=0: not wld3.isRunning
        race_state = {'shots': 0, 'clicked': None}

        def shot_race(tid):
            race_state['shots'] += 1
            return f11_no_tz.copy() if race_state['shots'] == 1 else ld_frames['11_挑战.png'].copy()

        def click_race(pos, tid, ref, **k):
            race_state['clicked'] = list(pos)
            wld3.isRunning = False
            return True

        saved_shot, saved_cav2 = action.screenshot, action.click_and_verify
        action.screenshot = shot_race
        action.click_and_verify = click_race
        try:
            wld3.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = saved_shot, saved_cav2
        assert race_state['clicked'] is not None and race_state['clicked'][0] > 960 and race_state['clicked'][1] > 480, (
            f'切入挑战页复查未让渡给挑战按钮，反而误点了: {race_state["clicked"]}'
        )
        ok('切入挑战页过渡态防误戳怪竞态校验')

        # 测试Q：混沌精英战自动标记最中间小怪（19_混沌精英 → 11_挑战 → 22_混沌精英战斗，只标 1 次不取消红标）
        f22_path = os.path.join(ld_dir, '22_混沌精英战斗.png')
        if os.path.isfile(f22_path):
            f22 = cv2.cvtColor(cv2.imdecode(np.fromfile(f22_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            assert action.locate(f22, ld_imgs['ld_battle_auto'], 0), '未识别混沌精英战斗左下角自动按钮'
            assert not action.locate_ordered(f22, ld_wants), '战斗中不应误触发任何非战斗目标'
            q_seq = ['19_混沌精英.png', '11_挑战.png', '22_battle', '22_battle', '12_点击最后一个选择.png']
            q_frames = dict(ld_frames)
            q_frames['22_battle'] = f22
            wld4 = Worker(0)
            wld4.cishu_max = 1
            wld4.isRunning = True
            wld4.imgs = ld_imgs
            wld4.message_output = lambda m: None
            wld4.sleep_fast = lambda t=0: not wld4.isRunning
            q_state = {'idx': 0, 'marks': [], 'cavs': []}

            def q_shot(tid):
                cur = q_seq[min(q_state['idx'], len(q_seq) - 1)]
                if cur == '22_battle':
                    q_state['idx'] += 1
                return q_frames[cur].copy()

            def q_cav(pos, tid, ref, **k):
                cur = q_seq[min(q_state['idx'], len(q_seq) - 1)]
                q_state['cavs'].append((cur, list(pos)))
                if cur == '12_点击最后一个选择.png':
                    wld4.isRunning = False
                else:
                    q_state['idx'] += 1
                return True

            def q_touch(pos, tid):
                q_state['marks'].append(list(pos))

            saved_shot, saved_cav2, saved_touch = action.screenshot, action.click_and_verify, action.touch
            action.screenshot = q_shot
            action.click_and_verify = q_cav
            action.touch = q_touch
            try:
                wld4.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = saved_shot, saved_cav2, saved_touch
            assert len(q_state['marks']) == 1, f'应只标记 1 次中间小怪，实际: {q_state["marks"]}'
            mx, my = q_state['marks'][0]
            assert 525 <= mx <= 570 and 215 <= my <= 255, f'中间小怪标记坐标异常: {(mx, my)}'
            ok('混沌精英战开局自动标记最中间小怪校验（仅标 1 次）')

            # 测试Q2：鏖战小怪开局自动标记最中间小怪（含直接从挑战页进入兜底，且关底Boss 17_点击挑战 不误标）
            def _run_mark_seq(seq_list):
                w_m = Worker(0)
                w_m.cishu_max = 1
                w_m.isRunning = True
                w_m.imgs = ld_imgs
                w_m.message_output = lambda m: None
                w_m.sleep_fast = lambda t=0: not w_m.isRunning
                st_m = {'idx': 0, 'marks': []}

                def m_shot(tid):
                    cur = seq_list[min(st_m['idx'], len(seq_list) - 1)]
                    if 'battle' in cur:
                        st_m['idx'] += 1
                    return q_frames[cur].copy()

                def m_cav(pos, tid, ref, **k):
                    cur = seq_list[min(st_m['idx'], len(seq_list) - 1)]
                    if cur == '12_点击最后一个选择.png':
                        w_m.isRunning = False
                    else:
                        st_m['idx'] += 1
                    return True

                sv = (action.screenshot, action.click_and_verify, action.touch)
                action.screenshot = m_shot
                action.click_and_verify = m_cav
                action.touch = lambda pos, tid: st_m['marks'].append(list(pos))
                try:
                    w_m.liudaofunc()
                finally:
                    action.screenshot, action.click_and_verify, action.touch = sv
                return st_m['marks']

            # 正常鏖战流程：10_鏖战之屿 → 11_挑战 → 战斗(2帧) → 战后技能选择
            az_marks = _run_mark_seq(['10_鏖战之屿.png', '11_挑战.png', '22_battle', '22_battle', '12_点击最后一个选择.png'])
            assert len(az_marks) == 1 and 525 <= az_marks[0][0] <= 570 and 215 <= az_marks[0][1] <= 255, (
                f'鏖战小怪应只标 1 次中间小怪，实际: {az_marks}')
            # 跨战斗主题皮肤验证（孔雀主题自动按钮浅色白底红字，ld_battle_auto 不命中，依赖 ld_battle_ret 识别）
            f24_path = os.path.join(ld_dir, '24_鏖战战斗_孔雀主题.png')
            if os.path.isfile(f24_path):
                f24 = cv2.cvtColor(cv2.imdecode(np.fromfile(f24_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                assert action.locate(f24, ld_imgs['ld_battle_ret'], 0), '孔雀主题战斗界面未命中跨皮肤模板 ld_battle_ret'
                assert not action.locate_ordered(f24, ld_wants), '孔雀主题战斗中不应误触发非战斗目标'
                q_frames['24_battle_peacock'] = f24
                # 模拟器原生 1136x640（native_no_multiscale 生效）下孔雀主题跨皮肤返回图标（0.85x）仍须命中
                action._scale_cache.pop(('ld_battle_ret', (65, 75)), None)
                peacock_marks = _run_mark_seq([
                    '10_鏖战之屿.png', '11_挑战.png', '24_battle_peacock', '24_battle_peacock', '12_点击最后一个选择.png',
                ])
                assert len(peacock_marks) == 1 and 525 <= peacock_marks[0][0] <= 570, (
                    f'孔雀主题(模拟器原生模式)鏖战未正确标中间小怪: {peacock_marks}')
            # 直接从 11_挑战.png 切入（过渡帧跳过选怪点击时的兜底识别）
            az_direct = _run_mark_seq(['11_挑战.png', '22_battle', '22_battle', '12_点击最后一个选择.png'])
            assert len(az_direct) == 1, f'挑战页直接切入鏖战未兜底标中间小怪: {az_direct}'
            # 关底Boss：16_离开 → 17_点击挑战 → 战斗(2帧) → 结算，不应标中间小怪
            boss_marks = _run_mark_seq(['16_有幸运宝匣点击右下角离开.png', '17_点击挑战.png', '22_battle', '22_battle', '12_点击最后一个选择.png'])
            assert len(boss_marks) == 0, f'关底Boss不应触发标中间小怪: {boss_marks}'
            ok('鏖战小怪自动标中间小怪（含跨皮肤检测 / 挑战页兜底 / 关底Boss不误标）')

        # 测试R：ADB 原始帧截图头部解析（12 字节老安卓 / 16 字节 Android 9+ / 异常格式回退）
        def _fake_raw_run(buf):
            class _R:
                stdout = buf
                returncode = 0
            return lambda *a, **k: _R()

        px = np.zeros((6, 8, 4), dtype=np.uint8)
        px[:, :, 0] = 10   # R
        px[:, :, 1] = 20   # G
        px[:, :, 2] = 30   # B
        px[:, :, 3] = 255  # A
        saved_sub_run = action.subprocess.run
        try:
            # 12 字节头部
            hdr12 = np.array([8, 6, 1], dtype=np.uint32).tobytes()
            action.subprocess.run = _fake_raw_run(hdr12 + px.tobytes())
            img12 = action._adb_raw_screenshot('emu-test', {})
            assert img12 is not None and img12.shape == (6, 8, 3)
            assert tuple(img12[0, 0]) == (30, 20, 10), f'RGBA->BGR 错误: {img12[0, 0]}'
            # 16 字节头部（含 colorspace）
            hdr16 = np.array([8, 6, 1, 0], dtype=np.uint32).tobytes()
            action.subprocess.run = _fake_raw_run(hdr16 + px.tobytes())
            img16 = action._adb_raw_screenshot('emu-test', {})
            assert img16 is not None and img16.shape == (6, 8, 3) and np.array_equal(img12, img16)
            # 非 RGBA_8888 格式 / 截断字节 / 非零退出码应返回 None 以触发 PNG 回退
            bad_fmt = np.array([8, 6, 2, 0], dtype=np.uint32).tobytes()
            action.subprocess.run = _fake_raw_run(bad_fmt + px.tobytes())
            assert action._adb_raw_screenshot('emu-test', {}) is None
            action.subprocess.run = _fake_raw_run(hdr12 + px.tobytes()[:-4])
            assert action._adb_raw_screenshot('emu-test', {}) is None
            action.subprocess.run = _fake_raw_run(hdr16 + px.tobytes()[:-8])
            assert action._adb_raw_screenshot('emu-test', {}) is None
            class _FailR:
                stdout = hdr16 + px.tobytes()
                returncode = 1
            action.subprocess.run = lambda *a, **k: _FailR()
            assert action._adb_raw_screenshot('emu-test', {}) is None
        finally:
            action.subprocess.run = saved_sub_run
        ok('ADB 原始帧截图 12/16 字节头解析与异常回退')

        # 测试S：灰度模板缓存 + click_and_verify 确认帧复用 + wait_gone 零额外截图 + reclick_cd 防连点
        assert id(tpl) in action._gray_tpl_cache, '模板灰度缓存未生效'
        # S1: click_and_verify 确认生效时缓存 cur，_wait_gone 复用该帧不再重复截图
        blank = np.zeros_like(frameA)
        shot_cnt = {'n': 0}
        frame_seq = [frameA, blank]  # 第1帧含模板A，点击后确认帧变为全黑(模板A已消失)
        saved_shot, saved_touch = action.screenshot, action.touch
        action.screenshot = lambda tid: (shot_cnt.__setitem__('n', shot_cnt['n'] + 1),
                                         frame_seq[min(shot_cnt['n'] - 1, 1)].copy())[1]
        action.touch = lambda pos, tid: None
        try:
            w_vg = MockWorker(mimgs)
            fsm_vg = TaskFSM(w_vg)
            fsm_vg.wait_gone = {'a': 1.0}
            fsm_vg.click_delay = {'a': (0.01, 0.01)}
            fsm_vg.distract_p = 0.0
            fsm_vg.add_state('s', targets=['a'],
                             on_match=lambda f, n, p, h, w, s: None,
                             match_mode='order', verify=True,
                             verify_poll=0.01, verify_timeout=0.5, verify_retries=0,
                             no_match_sleep=(0.01, 0.01))
            # 点击一次后第3次 screenshot 停止循环
            orig_s = action.screenshot
            def _s_stop(tid):
                if shot_cnt['n'] >= 2:
                    w_vg.isRunning = False
                return orig_s(tid)
            action.screenshot = _s_stop
            fsm_vg.run('s', float('inf'))
        finally:
            action.screenshot, action.touch = saved_shot, saved_touch
        # 1次检测截图 + 1次 click_and_verify 确认截图，_wait_gone 复用了确认帧（第3次仅用于进入下轮退出）
        assert shot_cnt['n'] == 3 and 'a' not in fsm_vg._unconfirmed, (
            f'wait_gone 未复用确认帧或误判未消失: shots={shot_cnt["n"]}, unc={fsm_vg._unconfirmed}')

        # S2: 按钮点击后未消失 → wait_gone 超时记入 _unconfirmed → reclick_cd 冷却期内拦截重复点击（防离开→唤息误触）
        lk_clicks = {'n': 0}
        saved_shot, saved_cav2 = action.screenshot, action.click_and_verify
        f15 = ld_frames['15_淬炼之屿点击右下角离开.png']
        action.screenshot = lambda tid: f15.copy()
        def _cav_stay(pos, tid, ref, **k):
            lk_clicks['n'] += 1
            return True
        action.click_and_verify = _cav_stay
        try:
            w_cd = MockWorker(ld_imgs)
            fsm_cd = TaskFSM(w_cd)
            fsm_cd.wait_gone = {'ld_likai': 0.04}
            fsm_cd.reclick_cd = {'ld_likai': 2.0}
            fsm_cd.click_delay = {'ld_likai': (0.01, 0.01)}
            fsm_cd.gone_poll = 0.01
            fsm_cd.distract_p = 0.0
            fsm_cd.poll_distract_p = 0.0
            fsm_cd.add_state('s', targets=['ld_likai'], match_mode='order',
                             verify=True, verify_retries=0, no_match_sleep=(0.01, 0.01))
            threading.Timer(0.25, lambda: setattr(w_cd, 'isRunning', False)).start()
            fsm_cd.run('s', float('inf'))
        finally:
            action.screenshot, action.click_and_verify = saved_shot, saved_cav2
        assert lk_clicks['n'] == 1, f'reclick_cd 未拦截未消失按钮连点: clicks={lk_clicks["n"]}'
        assert 'ld_likai' in fsm_cd._unconfirmed, '未记录未确认消失时间戳'
        ok('灰度缓存 / wait_gone 确认帧复用 / reclick_cd 防离开连点校验')

        # 测试T：sleep_fast 精细定时与中断响应
        w_sf = Worker(0)
        w_sf.isRunning = False
        assert w_sf.sleep_fast(0.01) is True, '已停止状态 sleep_fast 应立即返回 True'
        w_sf.isRunning = True
        t_s0 = time.perf_counter()
        assert w_sf.sleep_fast(0.06) is False
        dt_sf = time.perf_counter() - t_s0
        assert 0.04 <= dt_sf < 0.20, f'sleep_fast(0.06) 时长异常: {dt_sf:.3f}s'
        ok('sleep_fast 精细定时与停止响应校验')

        # 测试U：ADB Server 直连 Socket 原始帧(RGB) / shell 退出码 / 失败3次自动回退 subprocess
        import socket as _sock
        srv = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        srv.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        srv.listen(8)
        srv_port = srv.getsockname()[1]
        raw_payload = np.array([8, 6, 1, 0], dtype=np.uint32).tobytes() + px.tobytes()

        def _mock_adb_srv():
            for _ in range(4):
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                with conn:
                    def _read_req():
                        ln = int(conn.recv(4).decode('ascii'), 16)
                        return conn.recv(ln).decode('utf-8')
                    _tr = _read_req()
                    conn.sendall(b'OKAY')
                    svc = _read_req()
                    conn.sendall(b'OKAY')
                    if svc == 'exec:screencap':
                        conn.sendall(raw_payload)
                    elif 'fail_cmd' in svc:
                        conn.sendall(b'__RC:1\r\n')
                    else:
                        conn.sendall(b'__RC:0\r\n')

        srv_th = threading.Thread(target=_mock_adb_srv, daemon=True)
        srv_th.start()
        old_port = os.environ.get('ANDROID_ADB_SERVER_PORT')
        os.environ['ANDROID_ADB_SERVER_PORT'] = str(srv_port)
        try:
            rgb_sock = action._adb_sock_screenshot('mock-ser')
            assert rgb_sock is not None and rgb_sock.shape == (6, 8, 3), f'Socket截图异常: {rgb_sock}'
            assert tuple(rgb_sock[0, 0]) == (10, 20, 30), f'Socket RGBA->RGB 通道错位: {rgb_sock[0, 0]}'
            assert action._adb_sock_shell_rc('mock-ser', 'input swipe 1 2 1 2 50') is True
            assert action._adb_sock_shell_rc('mock-ser', 'fail_cmd') is False
        finally:
            srv.close()
            if old_port is None:
                os.environ.pop('ANDROID_ADB_SERVER_PORT', None)
            else:
                os.environ['ANDROID_ADB_SERVER_PORT'] = old_port
        # 端口关闭后 Socket 返回 None，连续失败 3 次后记满 _sock_fail 触发回退
        os.environ['ANDROID_ADB_SERVER_PORT'] = str(srv_port)
        action._sock_fail.pop('mock-dead', None)
        saved_dev = list(action.devices_tab)
        saved_adb_shot = action._adb_screenshot
        fb_cnt = {'n': 0}
        action.devices_tab = ['mock-dead']
        action._adb_screenshot = lambda ser: (fb_cnt.__setitem__('n', fb_cnt['n'] + 1),
                                              np.zeros((6, 8, 3), dtype=np.uint8))[1]
        try:
            for _ in range(4):
                res_s = orig_screenshot(0)
                assert res_s is not None and res_s.shape == (6, 8, 3)
            assert action._sock_fail.get('mock-dead', 0) == 3 and fb_cnt['n'] == 4, (
                f'Socket 失败回退异常: fail={action._sock_fail}, fb={fb_cnt}')
        finally:
            action.devices_tab = saved_dev
            action._adb_screenshot = saved_adb_shot
            action._sock_fail.pop('mock-dead', None)
            if old_port is None:
                os.environ.pop('ANDROID_ADB_SERVER_PORT', None)
            else:
                os.environ['ANDROID_ADB_SERVER_PORT'] = old_port
        ok('ADB Server 直连 Socket 截图/点击与失败自动回退')

        # 测试V：gone 帧白名单安全复用（ld_putong→ld_tiaozhan 省 1 次截屏；ld_likai 绝不复用旧帧）
        v_shots = {'n': 0}
        v_clicks = []
        w_v1 = Worker(0)
        w_v1.cishu_max = 1
        w_v1.isRunning = True
        w_v1.imgs = ld_imgs
        w_v1.message_output = lambda m: None
        w_v1.sleep_fast = lambda t=0: not w_v1.isRunning

        def v1_shot(tid):
            v_shots['n'] += 1
            return ld_frames['10_鏖战之屿.png'].copy()

        def v1_cav(pos, tid, ref, **k):
            v_clicks.append(list(pos))
            if len(v_clicks) == 1:
                # 模拟点击普通怪后确认帧直接进入 11_挑战.png
                action._last_verify_frame[tid] = ld_frames['11_挑战.png'].copy()
            else:
                w_v1.isRunning = False
            return True

        sv_v = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = v1_shot, v1_cav
        try:
            w_v1.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_v
        assert len(v_clicks) == 2 and v_shots['n'] == 1, (
            f'ld_putong→ld_tiaozhan 应复用 gone 帧仅截 1 次屏，实际 shots={v_shots["n"]}, clicks={len(v_clicks)}')

        # V2：ld_likai 不在复用白名单内，即便确认帧已出现地图，下一轮也必须重新截屏
        v2_shots = {'n': 0}
        v2_clicks = []
        w_v2 = Worker(0)
        w_v2.cishu_max = 1
        w_v2.isRunning = True
        w_v2.imgs = ld_imgs
        w_v2.message_output = lambda m: None
        w_v2.sleep_fast = lambda t=0: not w_v2.isRunning

        def v2_shot(tid):
            v2_shots['n'] += 1
            return (ld_frames['15_淬炼之屿点击右下角离开.png'].copy()
                    if v2_shots['n'] == 1 else ld_frames['09_鏖战.png'].copy())

        def v2_cav(pos, tid, ref, **k):
            v2_clicks.append(list(pos))
            if len(v2_clicks) == 1:
                action._last_verify_frame[tid] = ld_frames['09_鏖战.png'].copy()
            else:
                w_v2.isRunning = False
            return True

        sv_v2 = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = v2_shot, v2_cav
        try:
            w_v2.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_v2
        assert len(v2_clicks) == 2 and v2_shots['n'] == 2, (
            f'ld_likai 不应复用旧帧，须重截第 2 帧，实际 shots={v2_shots["n"]}')
        ok('gone 帧白名单安全复用与非白名单隔离校验')

        # 测试W：main↔battle 战斗快路径 + 开局 jujue 悬赏封印防吞中间小怪标记
        if '24_battle_peacock' in q_frames:
            f_bat_jujue = q_frames['24_battle_peacock'].copy()
            jj_img = ld_imgs['jujue'][0]
            jh, jw = jj_img.shape[:2]
            f_bat_jujue[340:340 + jh, 720:720 + jw] = jj_img
            w_seq = ['10_鏖战之屿.png', '11_挑战.png', 'bat_jujue', '24_battle_peacock', '12_点击最后一个选择.png']
            w_frames = dict(q_frames)
            w_frames['bat_jujue'] = f_bat_jujue
            w_b = Worker(0)
            w_b.cishu_max = 1
            w_b.isRunning = True
            w_b.imgs = ld_imgs
            w_b.message_output = lambda m: None
            w_b.sleep_fast = lambda t=0: not w_b.isRunning
            wb_st = {'idx': 0, 'marks': [], 'events': []}

            def wb_shot(tid):
                cur = w_seq[min(wb_st['idx'], len(w_seq) - 1)]
                if cur == '24_battle_peacock':
                    wb_st['idx'] += 1
                return w_frames[cur].copy()

            def wb_cav(pos, tid, ref, **k):
                cur = w_seq[min(wb_st['idx'], len(w_seq) - 1)]
                wb_st['events'].append((cur, list(pos)))
                if cur == '12_点击最后一个选择.png':
                    w_b.isRunning = False
                else:
                    wb_st['idx'] += 1
                return True

            def wb_touch(pos, tid):
                cur = w_seq[min(wb_st['idx'], len(w_seq) - 1)]
                wb_st['marks'].append((cur, list(pos)))

            sv_w = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot, action.click_and_verify, action.touch = wb_shot, wb_cav, wb_touch
            try:
                w_b.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_w
            # 1) bat_jujue 帧必须先点掉 jujue (x≈740, y≈360)，绝不在有 jujue 时标小怪
            jj_ev = [e for e in wb_st['events'] if e[0] == 'bat_jujue']
            assert len(jj_ev) == 1 and 700 <= jj_ev[0][1][0] <= 780, f'未在 battle 状态优先点掉 jujue: {wb_st}'
            # 2) jujue 消失后的下一帧才标记中间小怪，且仅标 1 次
            assert len(wb_st['marks']) == 1 and wb_st['marks'][0][0] != 'bat_jujue', (
                f'开局标记被 jujue 吞点或重复标记: {wb_st["marks"]}')
            # 3) 战斗结束当帧切回 main 并点掉技能选择
            assert any(e[0] == '12_点击最后一个选择.png' for e in wb_st['events']), wb_st['events']
            ok('main↔battle 战斗快路径与 jujue 防吞中间小怪标记校验')

        # 测试X：ld_jingying 左侧过渡态防误戳 + _unconfirmed 跨按钮清理 + multiscale=False 行为校验
        # X1: 构造左侧精英名牌（x≈390, <480）无挑战按钮的过渡帧，复查帧切换为 11_挑战.png → 应让渡给挑战按钮
        f_jy_left = np.zeros((640, 1136, 3), dtype=np.uint8)
        jy_tpl_img = ld_imgs['ld_jingying'][0]
        f_jy_left[250:250 + jy_tpl_img.shape[0], 370:370 + jy_tpl_img.shape[1]] = jy_tpl_img
        w_x = Worker(0)
        w_x.cishu_max = 1
        w_x.isRunning = True
        w_x.imgs = ld_imgs
        w_x.message_output = lambda m: None
        w_x.sleep_fast = lambda t=0: not w_x.isRunning
        x_st = {'shots': 0, 'clicked': None}

        def x_shot(tid):
            x_st['shots'] += 1
            return f_jy_left.copy() if x_st['shots'] == 1 else ld_frames['11_挑战.png'].copy()

        def x_cav(pos, tid, ref, **k):
            x_st['clicked'] = list(pos)
            w_x.isRunning = False
            return True

        sv_x = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = x_shot, x_cav
        try:
            w_x.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_x
        assert x_st['clicked'] is not None and x_st['clicked'][0] > 960 and x_st['clicked'][1] > 480, (
            f'ld_jingying 左侧过渡态未让渡给挑战按钮: {x_st}')

        # X2: mark_clicked 清理其他按钮的过期 _unconfirmed 记录
        fsm_x = TaskFSM(MockWorker(mimgs))
        fsm_x._unconfirmed['ld_likai'] = time.time()
        fsm_x._unconfirmed['ld_map_aozhan'] = time.time()
        fsm_x.mark_clicked('ld_map_aozhan')
        assert 'ld_likai' not in fsm_x._unconfirmed and 'ld_map_aozhan' in fsm_x._unconfirmed

        # X3: multiscale=False 跳过 6x 缩放重试，multiscale=True 仍可命中 0.9x 缩放图
        f11_small = cv2.resize(ld_frames['11_挑战.png'], (int(1136 * 0.9), int(640 * 0.9)))
        tz_no_roi = [ld_imgs['ld_tiaozhan'][0], 0.84, 'ld_tiaozhan_ms_test', None]
        action._scale_cache.pop(('ld_tiaozhan_ms_test', f11_small.shape[:2]), None)
        action._scale_retry_cd.pop(('ld_tiaozhan_ms_test', f11_small.shape[:2]), None)
        assert action.locate(f11_small, tz_no_roi, 0, multiscale=False) == []
        assert action.locate(f11_small, tz_no_roi, 0, multiscale=True) != []
        ok('ld_jingying 过渡态防护 / _unconfirmed 跨按钮清理 / multiscale 开关校验')

        # 测试Y：ADB Socket 空/截断响应返回 None 防连点 + 暗色确认弹窗下 _wait_gone 立刻中断不卡等
        srv_y = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        srv_y.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
        srv_y.bind(('127.0.0.1', 0))
        srv_y.listen(4)
        port_y = srv_y.getsockname()[1]

        def _mock_trunc_srv():
            for reply in (b'', b'partial output without rc\n'):
                try:
                    conn, _ = srv_y.accept()
                except OSError:
                    break
                with conn:
                    for _ in range(2):
                        ln = int(conn.recv(4).decode('ascii'), 16)
                        conn.recv(ln)
                        conn.sendall(b'OKAY')
                    if reply:
                        conn.sendall(reply)

        threading.Thread(target=_mock_trunc_srv, daemon=True).start()
        old_port_y = os.environ.get('ANDROID_ADB_SERVER_PORT')
        os.environ['ANDROID_ADB_SERVER_PORT'] = str(port_y)
        try:
            assert action._adb_sock_shell_rc('mock-trunc', 'input swipe 1 1 1 1 50') is None, '空响应不应误判为 False'
            assert action._adb_sock_shell_rc('mock-trunc', 'input swipe 1 1 1 1 50') is None, '无 __RC 截断响应不应误判为 False'
        finally:
            srv_y.close()
            if old_port_y is None:
                os.environ.pop('ANDROID_ADB_SERVER_PORT', None)
            else:
                os.environ['ANDROID_ADB_SERVER_PORT'] = old_port_y

        # Y2: 40% 暗色遮罩下的 ld_likai 相关性仍为 1.0，叠加 ld_popup_queren 后 _wait_gone 应首帧立即退出
        f15_dim_pop = (ld_frames['15_淬炼之屿点击右下角离开.png'].astype(np.float32) * 0.4).astype(np.uint8)
        pq_img = ld_imgs['ld_popup_queren'][0]
        f15_dim_pop[368:368 + pq_img.shape[0], 596:596 + pq_img.shape[1]] = pq_img
        fsm_y = TaskFSM(MockWorker(ld_imgs))
        fsm_y.wait_gone_interrupts = ('ld_huanxi_popup', 'ld_popup_queren', 'notili', 'jujue')
        t_y0 = time.perf_counter()
        res_wg = fsm_y._wait_gone('ld_likai', (1079, 599), 2.0, first_frame=f15_dim_pop)
        dt_y = time.perf_counter() - t_y0
        assert res_wg is True and dt_y < 0.3 and fsm_y._gone_frame is None, (
            f'暗色确认弹窗下 _wait_gone 未立刻中断: res={res_wg}, dt={dt_y:.3f}s')
        ok('Socket 截断防连点与暗色弹窗 _wait_gone 立即中断校验')

        # 测试Z：on_frame 状态切换（battle → main）重置 no_match_since，战斗结束过渡黑屏不误触发 on_timeout
        w_z = MockWorker(mimgs)
        fsm_z = TaskFSM(w_z)
        z_st = {'step': 0, 'timeouts': 0}
        blank_z = np.zeros((640, 1136, 3), dtype=np.uint8)

        def z_shot(tid):
            z_st['step'] += 1
            if z_st['step'] >= 4:
                w_z.isRunning = False
            return blank_z

        def z_on_frame(f, scr):
            # 前 2 帧在 battle 中共滞留 > 0.20s（远超 main.timeout=0.15s），第 3 帧切回 main
            if z_st['step'] <= 2:
                time.sleep(0.11)
                return 'battle'
            return 'main' if f.state == 'battle' else None

        saved_z_shot = action.screenshot
        action.screenshot = z_shot
        try:
            fsm_z.add_state('main', targets=['a'], on_frame=z_on_frame, match_mode='order',
                            timeout=0.15, on_timeout=lambda f: z_st.__setitem__('timeouts', z_st['timeouts'] + 1),
                            no_match_sleep=(0.005, 0.005))
            fsm_z.add_state('battle', targets=['b'], on_frame=z_on_frame, match_mode='order',
                            no_match_sleep=(0.005, 0.005))
            fsm_z.run('main', float('inf'))
        finally:
            action.screenshot = saved_z_shot
        assert z_st['timeouts'] == 0, f'battle→main 切态未重置 no_match_since 导致误触发 timeout: {z_st}'
        ok('on_frame 切态重置无匹配计时器防战斗结束误降频校验')

        # 测试AA：关底非“极”评级底页通过 ld_end_stat 退出 + 弹窗关闭绝不复用底层 ld_likai 旧帧
        f18_no_ji = ld_frames['18_底页.png'].copy()
        f18_no_ji[60:280, 40:260] = 20  # 抹除“极”字，模拟“优/良”等其他评级
        assert not action.locate(f18_no_ji, ld_imgs['ld_end_ji'], 0)
        assert action.locate(f18_no_ji, ld_imgs['ld_end_stat'], 0), '非极评级底页未命中 ld_end_stat'
        w_aa1 = Worker(0)
        w_aa1.cishu_max = 1
        w_aa1.isRunning = True
        w_aa1.imgs = ld_imgs
        w_aa1.message_output = lambda m: None
        w_aa1.sleep_fast = lambda t=0: not w_aa1.isRunning
        aa1_clicks = []
        sv_aa1 = (action.screenshot, action.click_and_verify)
        action.screenshot = lambda tid: f18_no_ji.copy()
        action.click_and_verify = lambda pos, tid, ref, **k: (aa1_clicks.append(list(pos)),
                                                              setattr(w_aa1, 'isRunning', False), True)[2]
        try:
            w_aa1.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_aa1
        assert len(aa1_clicks) == 1 and aa1_clicks[0][0] < 240 and aa1_clicks[0][1] < 240, (
            f'非极评级底页未点击左侧退出: {aa1_clicks}')

        # AA2: ld_popup_queren 关闭确认帧仍残留底层 ld_likai 时，下一轮必须重新截屏（绝不复用旧帧误点离开/唤息）
        f_pop_only = np.zeros((640, 1136, 3), dtype=np.uint8)
        f_pop_only[368:368 + pq_img.shape[0], 596:596 + pq_img.shape[1]] = pq_img
        aa2_st = {'shots': 0, 'clicks': []}
        w_aa2 = Worker(0)
        w_aa2.cishu_max = 1
        w_aa2.isRunning = True
        w_aa2.imgs = ld_imgs
        w_aa2.message_output = lambda m: None
        w_aa2.sleep_fast = lambda t=0: not w_aa2.isRunning

        def aa2_shot(tid):
            aa2_st['shots'] += 1
            return f_pop_only.copy() if aa2_st['shots'] == 1 else ld_frames['09_鏖战.png'].copy()

        def aa2_cav(pos, tid, ref, **k):
            aa2_st['clicks'].append(list(pos))
            if len(aa2_st['clicks']) == 1:
                # 模拟弹窗刚关闭瞬间确认帧仍残存底层 ld_likai
                action._last_verify_frame[tid] = ld_frames['15_淬炼之屿点击右下角离开.png'].copy()
            else:
                w_aa2.isRunning = False
            return True

        sv_aa2 = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = aa2_shot, aa2_cav
        try:
            w_aa2.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_aa2
        assert aa2_st['shots'] == 2 and len(aa2_st['clicks']) == 2 and aa2_st['clicks'][1][0] < 700, (
            f'弹窗关闭误复用了底层 ld_likai 旧帧: {aa2_st}')
        ok('非极评级 ld_end_stat 结算退出与弹窗关闭禁复用防误触校验')

        # 测试AB：ld_kaiqi_start 被 jujue 打断不重复计次 + 陈旧 pending_mark(>15s)不误标关底 Boss
        f03_jujue = ld_frames['03_开启.png'].copy()
        jj_ab = ld_imgs['jujue'][0]
        f03_jujue[340:340 + jj_ab.shape[0], 720:720 + jj_ab.shape[1]] = jj_ab
        ab_seq = ['03_开启.png', 'f03_jujue', '03_开启.png']
        ab_frames = {'03_开启.png': ld_frames['03_开启.png'], 'f03_jujue': f03_jujue}
        w_ab = Worker(0)
        w_ab.cishu_max = 5
        w_ab.isRunning = True
        w_ab.imgs = ld_imgs
        ab_msgs = []
        w_ab.message_output = lambda m: ab_msgs.append(m)
        w_ab.sleep_fast = lambda t=0: not w_ab.isRunning
        ab_st = {'idx': 0}

        def ab_shot(tid):
            return ab_frames[ab_seq[min(ab_st['idx'], len(ab_seq) - 1)]].copy()

        def ab_cav(pos, tid, ref, **k):
            cur_i = ab_st['idx']
            ab_st['idx'] += 1
            if cur_i == 0:
                return False  # 首次开启被 jujue 挡住未生效
            if cur_i >= 2:
                w_ab.isRunning = False
            return True

        sv_ab = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = ab_shot, ab_cav
        try:
            w_ab.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_ab
        start_logs = [m for m in ab_msgs if '六道之门次数：' in m]
        assert len(start_logs) == 1 and '1/5' in start_logs[0], f'jujue 打断开局导致重复计次: {start_logs}'
        assert not any('本轮（第1轮）完成' in m for m in ab_msgs), f'不应误结算未完成轮次: {ab_msgs}'

        # AB2: 陈旧 pending_mark（>15s 过期）进入关底 Boss 17_点击挑战.png 时不误标中间小怪
        import yys as _yys_mod
        ab2_seq = ['10_鏖战之屿.png', '17_点击挑战.png', '22_battle', '12_点击最后一个选择.png']
        ab2_st = {'idx': 0, 'marks': [], 'shift': 0.0}
        w_ab2 = Worker(0)
        w_ab2.cishu_max = 1
        w_ab2.isRunning = True
        w_ab2.imgs = ld_imgs
        w_ab2.message_output = lambda m: None
        w_ab2.sleep_fast = lambda t=0: not w_ab2.isRunning
        real_time = time.time

        def ab2_shot(tid):
            cur = ab2_seq[min(ab2_st['idx'], len(ab2_seq) - 1)]
            if cur == '22_battle':
                ab2_st['idx'] += 1
            return q_frames[cur].copy()

        def ab2_cav(pos, tid, ref, **k):
            cur = ab2_seq[min(ab2_st['idx'], len(ab2_seq) - 1)]
            if cur == '10_鏖战之屿.png':
                ab2_st['shift'] = 20.0  # 模拟超过 15 秒后才到达关底 Boss 挑战页
                ab2_st['idx'] += 1
            elif cur == '12_点击最后一个选择.png':
                w_ab2.isRunning = False
            else:
                ab2_st['idx'] += 1
            return True

        sv_ab2 = (action.screenshot, action.click_and_verify, action.touch, _yys_mod.time.time)
        action.screenshot = ab2_shot
        action.click_and_verify = ab2_cav
        action.touch = lambda pos, tid: ab2_st['marks'].append(list(pos))
        _yys_mod.time.time = lambda: real_time() + ab2_st['shift']
        try:
            w_ab2.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify, action.touch, _yys_mod.time.time = sv_ab2
        assert len(ab2_st['marks']) == 0, f'过期 pending_mark 不应误标关底 Boss: {ab2_st["marks"]}'
        ok('jujue 打断开局防重复计次与过期 pending_mark 不误标 Boss 校验')

        # 测试AC：全战斗（含关底 Boss）式神阵亡退出并重新挑战 + 取消纯掉血超时退战
        f25_path = os.path.join(ld_dir, '25_白童子.png')
        f27_ac_path = os.path.join(ld_dir, '27_退出战斗弹窗.png')
        if os.path.isfile(f25_path) and os.path.isfile(f27_ac_path):
            f25 = cv2.cvtColor(cv2.imdecode(np.fromfile(f25_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            f27_ac = cv2.cvtColor(cv2.imdecode(np.fromfile(f27_ac_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            f27_bat_ac = (f25.astype(np.float32) * 0.45).astype(np.uint8)
            f27_bat_ac[190:450, 345:790] = f27_ac[190:450, 345:790]
            assert Worker.LIUDAO_MAX_BATTLE_RETRIES == 10, f'默认单场重打上限应为 10: {Worker.LIUDAO_MAX_BATTLE_RETRIES}'

            ac_frames = dict(q_frames)
            ac_frames['25_wipe'] = f25
            ac_frames['27_bat_pop'] = f27_bat_ac
            ac_frames['27_done_pop'] = f27_ac

            # AC1: 鏖战遇白童子阵亡 → 点左上角返回 → 退战确认弹窗点确定 → 重新挑战 → 重进战斗再次标中间小怪 → 胜利
            ac_seq = [
                '10_鏖战之屿.png', '11_挑战.png', '22_battle', '25_wipe',
                '27_bat_pop', '21_重新挑战.png', '22_battle', '12_点击最后一个选择.png',
            ]
            w_ac = Worker(0)
            w_ac.cishu_max = 1
            w_ac.isRunning = True
            w_ac.imgs = ld_imgs
            ac_msgs = []
            w_ac.message_output = lambda m: ac_msgs.append(m)
            w_ac.sleep_fast = lambda t=0: not w_ac.isRunning
            ac_st = {'idx': 0, 'touches': [], 'clicks': []}

            def ac_shot(tid):
                cur = ac_seq[min(ac_st['idx'], len(ac_seq) - 1)]
                if cur in ('22_battle', '25_wipe'):
                    ac_st['idx'] += 1
                return ac_frames[cur].copy()

            def ac_cav(pos, tid, ref, **k):
                cur = ac_seq[min(ac_st['idx'], len(ac_seq) - 1)]
                ac_st['clicks'].append((cur, list(pos)))
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if cur == '12_点击最后一个选择.png':
                    w_ac.isRunning = False
                else:
                    ac_st['idx'] += 1
                return True

            sv_ac = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot = ac_shot
            action.click_and_verify = ac_cav
            action.touch = lambda pos, tid: ac_st['touches'].append(list(pos))
            try:
                w_ac.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_ac
            ret_taps = [p for p in ac_st['touches'] if p[0] < 60 and p[1] < 60]
            mid_taps = [p for p in ac_st['touches'] if 525 <= p[0] <= 570 and 215 <= p[1] <= 255]
            assert len(ret_taps) == 1 and len(mid_taps) == 2, (
                f'非Boss阵亡退战重标次数异常: ret={ret_taps}, mid={mid_taps}')
            assert any('第 1/10 次' in m for m in ac_msgs), f'单次退战+重新挑战应仅计第 1/10 次: {ac_msgs}'
            assert not any('第 2/10 次' in m for m in ac_msgs), f'不应重复计次: {ac_msgs}'

            # AC2: 关底 Boss（17_点击挑战.png）出现我方式神阵亡同样触发退战→确认→重进，且绝不误标中间小怪
            ac_boss_seq = [
                '16_有幸运宝匣点击右下角离开.png', '17_点击挑战.png', '25_wipe',
                '27_bat_pop', '17_点击挑战.png', '22_battle', '12_点击最后一个选择.png',
            ]
            w_acb = Worker(0)
            w_acb.cishu_max = 1
            w_acb.isRunning = True
            w_acb.imgs = ld_imgs
            acb_msgs = []
            w_acb.message_output = lambda m: acb_msgs.append(m)
            w_acb.sleep_fast = lambda t=0: not w_acb.isRunning
            acb_st = {'idx': 0, 'touches': [], 'clicks': []}

            def acb_shot(tid):
                cur = ac_boss_seq[min(acb_st['idx'], len(ac_boss_seq) - 1)]
                if cur in ('25_wipe', '22_battle'):
                    acb_st['idx'] += 1
                return ac_frames[cur].copy()

            def acb_cav(pos, tid, ref, **k):
                cur = ac_boss_seq[min(acb_st['idx'], len(ac_boss_seq) - 1)]
                acb_st['clicks'].append((cur, list(pos)))
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if cur == '12_点击最后一个选择.png':
                    w_acb.isRunning = False
                else:
                    acb_st['idx'] += 1
                return True

            sv_acb = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot = acb_shot
            action.click_and_verify = acb_cav
            action.touch = lambda pos, tid: acb_st['touches'].append(list(pos))
            try:
                w_acb.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_acb
            acb_ret = [p for p in acb_st['touches'] if p[0] < 60 and p[1] < 60]
            acb_mid = [p for p in acb_st['touches'] if 525 <= p[0] <= 570 and 215 <= p[1] <= 255]
            assert len(acb_ret) == 1 and len(acb_mid) == 0, (
                f'关底 Boss 阵亡应退战 1 次且不标怪: ret={acb_ret}, mid={acb_mid}')
            assert any('第 1/10 次' in m for m in acb_msgs), f'关底 Boss 退战重进未计第 1/10 次: {acb_msgs}'

            # AC3: 纯血条掉血无阵亡（屏蔽阵亡印章）多帧不触发退战
            f25_alive = f25.copy()
            f25_alive[540:615, 580:1136] = 0
            assert not action.locate(f25_alive, ld_imgs['ld_ally_dead'], 0)
            ac_frames['25_drop_only'] = f25_alive
            ac3_seq = [
                '10_鏖战之屿.png', '11_挑战.png', '22_battle',
                '25_drop_only', '25_drop_only', '25_drop_only', '12_点击最后一个选择.png',
            ]
            w_ac3 = Worker(0)
            w_ac3.cishu_max = 1
            w_ac3.isRunning = True
            w_ac3.imgs = ld_imgs
            w_ac3.message_output = lambda m: None
            w_ac3.sleep_fast = lambda t=0: not w_ac3.isRunning
            ac3_st = {'idx': 0, 'touches': []}

            def ac3_shot(tid):
                cur = ac3_seq[min(ac3_st['idx'], len(ac3_seq) - 1)]
                if cur in ('22_battle', '25_drop_only'):
                    ac3_st['idx'] += 1
                return ac_frames[cur].copy()

            def ac3_cav(pos, tid, ref, **k):
                cur = ac3_seq[min(ac3_st['idx'], len(ac3_seq) - 1)]
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if cur == '12_点击最后一个选择.png':
                    w_ac3.isRunning = False
                else:
                    ac3_st['idx'] += 1
                return True

            sv_ac3 = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot, action.click_and_verify = ac3_shot, ac3_cav
            action.touch = lambda pos, tid: ac3_st['touches'].append(list(pos))
            try:
                w_ac3.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_ac3
            assert not any(p[0] < 60 and p[1] < 60 for p in ac3_st['touches']), (
                f'已取消纯掉血退战，不应误退: {ac3_st["touches"]}')
            ok('全战斗（含关底 Boss）阵亡退战重打与纯掉血不误退校验')

            # 测试AD：单场重新挑战达上限（默认10次，测2次）报警停机 + 阵亡退出后停机 + 胜后清零
            # AD1: 战败重新挑战弹窗（ld_chongxin_tz）连续重打 2 次后，第 3 次不点击并报警停止
            w_ad1 = Worker(0)
            w_ad1.cishu_max = 1
            w_ad1.isRunning = True
            w_ad1.imgs = ld_imgs
            w_ad1.LIUDAO_MAX_BATTLE_RETRIES = 2
            ad1_msgs = []
            w_ad1.message_output = lambda m: ad1_msgs.append(m)
            w_ad1.sleep_fast = lambda t=0: not w_ad1.isRunning
            ad1_st = {'clicks': 0, 'alarms': []}
            sv_ad1 = (action.screenshot, action.click_and_verify, action.alarm)
            action.screenshot = lambda tid: ac_frames['21_重新挑战.png'].copy()

            def ad1_cav(pos, tid, ref, **k):
                ad1_st['clicks'] += 1
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                return True

            action.click_and_verify = ad1_cav
            action.alarm = lambda n=1: ad1_st['alarms'].append(n)
            try:
                w_ad1.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.alarm = sv_ad1
            assert ad1_st['clicks'] == 2 and ad1_st['alarms'] == [2], (
                f'重新挑战达上限后应仅点 2 次并蜂鸣停止: {ad1_st}, msgs={ad1_msgs}')
            assert any('达到上限（2/2 次）' in m for m in ad1_msgs), ad1_msgs

            # AD2: 阵亡退战重打达上限（2次）后，第 3 次阵亡点退战「确定」干净退出战斗即报警停止
            w_ad2 = Worker(0)
            w_ad2.cishu_max = 1
            w_ad2.isRunning = True
            w_ad2.imgs = ld_imgs
            w_ad2.LIUDAO_MAX_BATTLE_RETRIES = 2
            ad2_msgs = []
            w_ad2.message_output = lambda m: ad2_msgs.append(m)
            w_ad2.sleep_fast = lambda t=0: not w_ad2.isRunning
            ad2_seq = [
                '17_点击挑战.png',
                '25_wipe', '27_bat_pop', '17_点击挑战.png',  # 重试 1
                '25_wipe', '27_bat_pop', '17_点击挑战.png',  # 重试 2
                '25_wipe', '27_bat_pop', '17_点击挑战.png',  # 第 3 次阵亡退战确认后应立即停机，不再点最后一次挑战
            ]
            ad2_st = {'idx': 0, 'clicks': [], 'touches': [], 'alarms': []}

            def ad2_shot(tid):
                cur = ad2_seq[min(ad2_st['idx'], len(ad2_seq) - 1)]
                if cur == '25_wipe':
                    ad2_st['idx'] += 1
                return ac_frames[cur].copy()

            def ad2_cav(pos, tid, ref, **k):
                cur = ad2_seq[min(ad2_st['idx'], len(ad2_seq) - 1)]
                ad2_st['clicks'].append((cur, list(pos)))
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                ad2_st['idx'] += 1
                return True

            sv_ad2 = (action.screenshot, action.click_and_verify, action.touch, action.alarm)
            action.screenshot, action.click_and_verify = ad2_shot, ad2_cav
            action.touch = lambda pos, tid: ad2_st['touches'].append(list(pos))
            action.alarm = lambda n=1: ad2_st['alarms'].append(n)
            try:
                w_ad2.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch, action.alarm = sv_ad2
            tz_clicks = [c for c in ad2_st['clicks'] if c[0] == '17_点击挑战.png']
            pop_clicks = [c for c in ad2_st['clicks'] if c[0] == '27_bat_pop']
            assert len(tz_clicks) == 3 and len(pop_clicks) == 3 and ad2_st['alarms'] == [2], (
                f'阵亡退战达上限应共进战3次(初始+2重试)并退战3次后停机: clicks={ad2_st["clicks"]}, alarms={ad2_st["alarms"]}')
            assert any('已退出战斗' in m and '达到上限（2/2 次）' in m for m in ad2_msgs), ad2_msgs

            # AD3: 第 1 场重打 2 次后胜利（命中技能选择）→ 计数清零 → 第 2 场重打 1 次且遇已结算退战弹窗不误停
            w_ad3 = Worker(0)
            w_ad3.cishu_max = 1
            w_ad3.isRunning = True
            w_ad3.imgs = ld_imgs
            w_ad3.LIUDAO_MAX_BATTLE_RETRIES = 2
            w_ad3.message_output = lambda m: None
            w_ad3.sleep_fast = lambda t=0: not w_ad3.isRunning
            ad3_seq = [
                '21_重新挑战.png', '21_重新挑战.png', '12_点击最后一个选择.png',  # 第 1 场重打 2 次后获胜清零
                '27_done_pop', '21_重新挑战.png', '12_点击最后一个选择.png',     # 第 2 场已结算弹窗点取消 + 重打 1 次后获胜
            ]
            ad3_st = {'idx': 0, 'clicks': [], 'alarms': []}

            def ad3_shot(tid):
                return ac_frames[ad3_seq[min(ad3_st['idx'], len(ad3_seq) - 1)]].copy()

            def ad3_cav(pos, tid, ref, **k):
                cur = ad3_seq[min(ad3_st['idx'], len(ad3_seq) - 1)]
                ad3_st['clicks'].append((cur, list(pos)))
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if ad3_st['idx'] == len(ad3_seq) - 1:
                    w_ad3.isRunning = False
                else:
                    ad3_st['idx'] += 1
                return True

            sv_ad3 = (action.screenshot, action.click_and_verify, action.alarm)
            action.screenshot, action.click_and_verify = ad3_shot, ad3_cav
            action.alarm = lambda n=1: ad3_st['alarms'].append(n)
            try:
                w_ad3.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.alarm = sv_ad3
            assert len(ad3_st['clicks']) == len(ad3_seq) and ad3_st['alarms'] == [], (
                f'胜后应清零重试计数且不误停: clicks={ad3_st["clicks"]}, alarms={ad3_st["alarms"]}')
            ok('单场重新挑战达上限报警停机（重新挑战弹窗 / 阵亡退战 / 胜后清零）校验')

        # 测试AE：宁息之屿购买道具弹窗（26.png）优先点左红“取消” (467,389)，关闭后立刻点右下角“离开”
        f26_path = os.path.join(ld_dir, '26.png')
        if os.path.isfile(f26_path):
            f26 = cv2.cvtColor(cv2.imdecode(np.fromfile(f26_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hit26 = action.locate_ordered(f26, ld_wants, multiscale=False)
            assert hit26 is not None and hit26[0] == 'ld_buy_popup', f'26.png 未优先命中 ld_buy_popup: {hit26}'
            # 模拟取消弹窗关闭后的宁息之屿界面（遮掉中央弹窗区域，保留右下角离开按钮）
            f26_closed = f26.copy()
            f26_closed[180:460, 340:780] = 20
            ae_seq = [f26, f26_closed]
            ae_st = {'idx': 0, 'clicks': []}
            w_ae = Worker(0)
            w_ae.cishu_max = 1
            w_ae.isRunning = True
            w_ae.imgs = ld_imgs
            w_ae.message_output = lambda m: None
            w_ae.sleep_fast = lambda t=0: not w_ae.isRunning

            def ae_shot(tid):
                return ae_seq[min(ae_st['idx'], len(ae_seq) - 1)].copy()

            def ae_cav(pos, tid, ref, **k):
                ae_st['clicks'].append(list(pos))
                if ae_st['idx'] == 0:
                    ae_st['idx'] = 1
                    action._last_verify_frame[tid] = f26_closed.copy()
                else:
                    w_ae.isRunning = False
                return True

            sv_ae = (action.screenshot, action.click_and_verify)
            action.screenshot, action.click_and_verify = ae_shot, ae_cav
            try:
                w_ae.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify = sv_ae
            assert len(ae_st['clicks']) == 2, f'应先后点击取消与离开，实际: {ae_st["clicks"]}'
            p_cancel, p_leave = ae_st['clicks']
            assert 390 < p_cancel[0] < 544 and 364 < p_cancel[1] < 414, f'购买弹窗未点左侧取消: {p_cancel}'
            assert p_leave[0] > 1000 and p_leave[1] > 530, f'取消后未点右下角离开: {p_leave}'
            ok('宁息之屿购买道具弹窗取消→离开链路校验（26.png）')

        # 测试AF：退战确认弹窗（27_退出战斗弹窗.png）双路智能分流校验
        # AF1: 战斗已结算（背景为选技能页，无 ld_battle_ret）→ 点左红“取消”保留奖励，随后点最右技能选择
        # AF2: 仍在战斗中（背景叠加暗色战斗页，有 ld_battle_ret）→ 点右黄“确定”退回岛屿重打
        f27_path = os.path.join(ld_dir, '27_退出战斗弹窗.png')
        if os.path.isfile(f27_path):
            f27 = cv2.cvtColor(cv2.imdecode(np.fromfile(f27_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hit27 = action.locate_ordered(f27, ld_wants, multiscale=False)
            assert hit27 is not None and hit27[0] == 'ld_retreat_popup', f'27 未优先命中 ld_retreat_popup: {hit27}'
            af1_seq = [f27, ld_frames['12_点击最后一个选择.png']]
            af1_st = {'idx': 0, 'clicks': []}
            w_af1 = Worker(0)
            w_af1.cishu_max = 1
            w_af1.isRunning = True
            w_af1.imgs = ld_imgs
            w_af1.message_output = lambda m: None
            w_af1.sleep_fast = lambda t=0: not w_af1.isRunning

            def af1_shot(tid):
                return af1_seq[min(af1_st['idx'], len(af1_seq) - 1)].copy()

            def af1_cav(pos, tid, ref, **k):
                af1_st['clicks'].append(list(pos))
                if af1_st['idx'] == 0:
                    af1_st['idx'] = 1
                    action._last_verify_frame[tid] = ld_frames['12_点击最后一个选择.png'].copy()
                else:
                    w_af1.isRunning = False
                return True

            sv_af1 = (action.screenshot, action.click_and_verify)
            action.screenshot, action.click_and_verify = af1_shot, af1_cav
            try:
                w_af1.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify = sv_af1
            assert len(af1_st['clicks']) == 2, f'AF1 点击数异常: {af1_st["clicks"]}'
            assert 390 < af1_st['clicks'][0][0] < 544, f'战斗已结算时应点左红取消，实际: {af1_st["clicks"][0]}'
            assert af1_st['clicks'][1][0] > 900, f'取消后应点最右技能选择，实际: {af1_st["clicks"][1]}'

            # AF2: 构造战斗中弹出退战确认窗（暗化 25_白童子 + 粘贴 27 的中央弹窗）
            f27_in_bat = (f25.astype(np.float32) * 0.45).astype(np.uint8)
            f27_in_bat[190:450, 345:790] = f27[190:450, 345:790]
            af2_st = {'clicks': []}
            w_af2 = Worker(0)
            w_af2.cishu_max = 1
            w_af2.isRunning = True
            w_af2.imgs = ld_imgs
            w_af2.message_output = lambda m: None
            w_af2.sleep_fast = lambda t=0: not w_af2.isRunning
            sv_af2 = (action.screenshot, action.click_and_verify)
            action.screenshot = lambda tid: f27_in_bat.copy()
            action.click_and_verify = lambda pos, tid, ref, **k: (
                af2_st['clicks'].append(list(pos)), setattr(w_af2, 'isRunning', False), True
            )[2]
            try:
                w_af2.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify = sv_af2
            assert len(af2_st['clicks']) == 1 and 590 < af2_st['clicks'][0][0] < 745, (
                f'仍在战斗中弹出退战窗应点右黄确定，实际: {af2_st["clicks"]}')
            ok('退战确认弹窗双路智能分流校验（战斗中点确定 / 已结算点取消）')

        # 测试AG：关底结算万相赐福双倍掉落弹窗（28_万相赐福使用.png）优先点右黄“使用” → 关奖励卷轴 → 退结算底页
        f28_path = os.path.join(ld_dir, '28_万相赐福使用.png')
        if os.path.isfile(f28_path):
            f28 = cv2.cvtColor(cv2.imdecode(np.fromfile(f28_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hit28 = action.locate_ordered(f28, ld_wants, multiscale=False)
            assert hit28 is not None and hit28[0] == 'ld_end_shiyong', f'28 未优先命中 ld_end_shiyong: {hit28}'
            ag_seq = [f28, ld_frames['18_点击极点俩次.png'], ld_frames['18_底页.png']]
            ag_st = {'idx': 0, 'clicks': []}
            w_ag = Worker(0)
            w_ag.cishu_max = 1
            w_ag.isRunning = True
            w_ag.imgs = ld_imgs
            w_ag.message_output = lambda m: None
            w_ag.sleep_fast = lambda t=0: not w_ag.isRunning

            def ag_shot(tid):
                return ag_seq[min(ag_st['idx'], len(ag_seq) - 1)].copy()

            def ag_cav(pos, tid, ref, **k):
                ag_st['clicks'].append(list(pos))
                if ag_st['idx'] < len(ag_seq) - 1:
                    ag_st['idx'] += 1
                    action._last_verify_frame[tid] = ag_seq[ag_st['idx']].copy()
                else:
                    w_ag.isRunning = False
                return True

            sv_ag = (action.screenshot, action.click_and_verify)
            action.screenshot, action.click_and_verify = ag_shot, ag_cav
            try:
                w_ag.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify = sv_ag
            assert len(ag_st['clicks']) == 3, f'应依次点击使用/关卷轴/退底页，实际: {ag_st["clicks"]}'
            p_use, p_scroll, p_base = ag_st['clicks']
            assert 590 <= p_use[0] <= 700 and 370 <= p_use[1] <= 418, f'万相赐福未点右侧使用按钮: {p_use}'
            assert p_scroll[0] < 240 and p_scroll[1] < 240, f'使用后未点左侧关闭奖励卷轴: {p_scroll}'
            assert p_base[0] < 240 and p_base[1] < 240, f'关卷轴后未点左侧退出结算底页: {p_base}'
            ok('关底结算万相赐福弹窗点击“使用”→关卷轴→退底页链路校验（28）')

        # 测试AH：协助悬赏封印弹窗（29_协助悬赏封印.png）优先点右上角关闭“×”(约720,77)，绝不误点接受/拒绝
        f29_path = os.path.join(ld_dir, '29_协助悬赏封印.png')
        if os.path.isfile(f29_path):
            f29 = cv2.cvtColor(cv2.imdecode(np.fromfile(f29_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hit29 = action.locate_ordered(f29, ld_wants, multiscale=False)
            assert hit29 is not None and hit29[0] == 'ld_xuanshang_popup', f'29 未优先命中 ld_xuanshang_popup: {hit29}'
            ah_seq = [f29, ld_frames['12_点击最后一个选择.png']]
            ah_st = {'idx': 0, 'clicks': []}
            w_ah = Worker(0)
            w_ah.cishu_max = 1
            w_ah.isRunning = True
            w_ah.imgs = ld_imgs
            w_ah.message_output = lambda m: None
            w_ah.sleep_fast = lambda t=0: not w_ah.isRunning

            def ah_shot(tid):
                return ah_seq[min(ah_st['idx'], len(ah_seq) - 1)].copy()

            def ah_cav(pos, tid, ref, **k):
                ah_st['clicks'].append(list(pos))
                if ah_st['idx'] == 0:
                    ah_st['idx'] = 1
                    action._last_verify_frame[tid] = ld_frames['12_点击最后一个选择.png'].copy()
                else:
                    w_ah.isRunning = False
                return True

            sv_ah = (action.screenshot, action.click_and_verify)
            action.screenshot, action.click_and_verify = ah_shot, ah_cav
            try:
                w_ah.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify = sv_ah
            assert len(ah_st['clicks']) == 2, f'应先后点击关闭与技能选择，实际: {ah_st["clicks"]}'
            p_close, p_skill = ah_st['clicks']
            assert 700 <= p_close[0] <= 740 and 58 <= p_close[1] <= 96, f'悬赏弹窗未点右上角关闭×: {p_close}'
            assert p_skill[0] > 900, f'关闭悬赏后未点最右技能选择: {p_skill}'
            ok('协助悬赏封印弹窗点右上角关闭“×”→继续流程校验（29）')

        # 测试AI：技能四选一卡片错峰淡入防误选（首帧仅前 3 张卡出现、第 4 张万相之赐未淡入 → 绝不跌入三选一误点前 3 项）
        f12_partial = ld_frames['12_点击最后一个选择.png'].copy()
        f12_partial[470:555, 860:1060] = 0  # 遮挡第 4 张卡“选择”按钮，模拟左到右淡入过渡帧
        assert len(action.locate(f12_partial, ld_imgs['ld_xuanze_skill'], 0, multiscale=False)) == 3
        ai_st = {'shots': 0, 'clicked': None}
        w_ai = Worker(0)
        w_ai.cishu_max = 1
        w_ai.isRunning = True
        w_ai.imgs = ld_imgs
        w_ai.message_output = lambda m: None
        w_ai.sleep_fast = lambda t=0: not w_ai.isRunning

        def ai_shot(tid):
            ai_st['shots'] += 1
            # 前 2 帧均为仅前 3 张卡淡入（验证连续未淡入也不误点），第 3 帧第 4 张卡完整出现
            return f12_partial.copy() if ai_st['shots'] <= 2 else ld_frames['12_点击最后一个选择.png'].copy()

        def ai_cav(pos, tid, ref, **k):
            ai_st['clicked'] = list(pos)
            w_ai.isRunning = False
            return True

        sv_ai = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = ai_shot, ai_cav
        try:
            w_ai.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_ai
        assert ai_st['shots'] >= 3 and ai_st['clicked'] is not None and ai_st['clicked'][0] > 900, (
            f'技能四选一淡入过渡帧误点了前 3 项技能: {ai_st}')

        # AI2: 开局三选一仅中间第 2 张先淡入时，复查帧全出现后仍只点 1/3 号绝不点中间 2 号
        f05_mid_only = ld_frames['05_选择.png'].copy()
        f05_mid_only[470:555, 100:460] = 0
        f05_mid_only[470:555, 700:1060] = 0
        ai2_st = {'shots': 0, 'clicked': None}
        w_ai2 = Worker(0)
        w_ai2.cishu_max = 1
        w_ai2.isRunning = True
        w_ai2.imgs = ld_imgs
        w_ai2.message_output = lambda m: None
        w_ai2.sleep_fast = lambda t=0: not w_ai2.isRunning

        def ai2_shot(tid):
            ai2_st['shots'] += 1
            return f05_mid_only.copy() if ai2_st['shots'] == 1 else ld_frames['05_选择.png'].copy()

        def ai2_cav(pos, tid, ref, **k):
            ai2_st['clicked'] = list(pos)
            w_ai2.isRunning = False
            return True

        sv_ai2 = (action.screenshot, action.click_and_verify)
        action.screenshot, action.click_and_verify = ai2_shot, ai2_cav
        try:
            w_ai2.liudaofunc()
        finally:
            action.screenshot, action.click_and_verify = sv_ai2
        assert ai2_st['shots'] >= 2 and ai2_st['clicked'] is not None and not (450 < ai2_st['clicked'][0] < 700), (
            f'开局三选一淡入复查仍误点了中间 2 号: {ai2_st}')
        ok('技能四选一/开局三选一卡片淡入防抢跑误选校验')

    # ---- 寮突破（yys/ltppng）专项回归测试 ----
    # 1. action.swipe 兼容旧 3 参数与新 duration 参数（直连 Socket + 降级回退）
    sw_cmds = []
    sv_sw = (action.devices_tab[:], action._adb_sock_shell_rc, dict(action._sock_fail))
    try:
        action.devices_tab = ['mock-lt']
        action._sock_fail.clear()

        def _mock_rc(ser, cmd, timeout=10.0):
            sw_cmds.append(cmd)
            return True

        action._adb_sock_shell_rc = _mock_rc
        action.swipe((665, 505), 0, 330, duration=650)
        action.swipe((665, 505), 0, 200)
        assert sw_cmds == ['input swipe 665 505 665 175 650', 'input touchscreen swipe 665 505 665 305'], sw_cmds
    finally:
        action.devices_tab = sv_sw[0]
        action._adb_sock_shell_rc = sv_sw[1]
        action._sock_fail.clear()
        action._sock_fail.update(sv_sw[2])
    ok('action.swipe 匀速 duration 与旧签名兼容校验')

    lt_dir = os.path.join(ROOT, 'yys', 'ltppng')
    if os.path.isdir(lt_dir):
        action._imgs_cache.pop('yys', None)
        lt_imgs = action.load_imgs('yys')
        lt_frames = {}
        for fn in sorted(os.listdir(lt_dir)):
            if fn.endswith('.png'):
                bgr = cv2.imdecode(np.fromfile(os.path.join(lt_dir, fn), np.uint8), cv2.IMREAD_COLOR)
                lt_frames[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 2. 8 个新模板真实截图分离度校验
        for k in ('lt_tab_liao', 'lt_jg', 'lt_medal_on', 'lt_medal_off',
                  'lt_fail_mark', 'lt_win', 'lt_lose', 'lt_reward'):
            assert k in lt_imgs, f'缺少寮突模板 {k}'
        assert action.locate(lt_frames['screenshot_20261207_234347.png'], lt_imgs['lt_win'], 0, multiscale=False)
        assert not action.locate(lt_frames['screenshot_20261207_234555.png'], lt_imgs['lt_win'], 0, multiscale=False)
        assert action.locate(lt_frames['screenshot_20261207_234555.png'], lt_imgs['lt_lose'], 0, multiscale=False)
        assert not action.locate(lt_frames['screenshot_20261207_234347.png'], lt_imgs['lt_lose'], 0, multiscale=False)
        assert action.locate(lt_frames['screenshot_20261207_234349.png'], lt_imgs['lt_reward'], 0, multiscale=False)
        assert not action.locate(lt_frames['screenshot_20261207_234230.png'], lt_imgs['lt_reward'], 0, multiscale=False)
        for pfn in ('screenshot_20261207_234249.png', 'screenshot_20261207_234305.png', 'screenshot_20261207_234321.png'):
            assert action.locate(lt_frames[pfn], lt_imgs['lt_jg'], 0, multiscale=False), pfn
            assert action.locate(lt_frames[pfn], lt_imgs['lt_tab_liao'], 0, multiscale=False), pfn
        ok('寮突 8 模板真实截图分离度校验')

        # 3. 双列卡片解析器校验（数量、从上到下左到右顺序、勋章数、失败箭矢角标）
        c_top = Worker._parse_liaotu_cards(lt_frames['screenshot_20261207_234230.png'], lt_imgs)
        assert len(c_top) == 8 and all(c['medals'] == 5 and not c['has_fail'] for c in c_top)
        assert [(c['col'], c['cy']) for c in c_top[:4]] == [(0, c_top[0]['cy']), (1, c_top[1]['cy']),
                                                            (0, c_top[2]['cy']), (1, c_top[3]['cy'])]
        c_mix = Worker._parse_liaotu_cards(lt_frames['screenshot_20261207_234301.png'], lt_imgs)
        assert [c['medals'] for c in c_mix] == [5, 4, 4, 4, 2, 1], [c['medals'] for c in c_mix]
        c_zero = Worker._parse_liaotu_cards(lt_frames['screenshot_20261207_234329.png'], lt_imgs)
        assert len(c_zero) == 8 and all(c['medals'] == 0 for c in c_zero)
        c_fail = Worker._parse_liaotu_cards(lt_frames['screenshot_20261207_234609.png'], lt_imgs)
        assert len(c_fail) == 8 and c_fail[0]['has_fail'] is True and not any(c['has_fail'] for c in c_fail[1:])
        ok('寮突双列卡片解析与失败角标识别校验')

        # 4. 完整胜利回放：列表 → 弹窗直连进攻（零冗余截屏） → 战斗 → 胜利页 → 达摩奖励 → 返回列表达上限停止
        win_seq = [
            lt_frames['screenshot_20261207_234230.png'],  # 列表：点左上卡片
            lt_frames['screenshot_20261207_234249.png'],  # 轮询弹出命中 lt_jg 后直接点击进攻（不回主循环重截）
            lt_frames['screenshot_20261207_234347.png'],  # 确认离开寮突界面（已进入战斗/结算）
            lt_frames['screenshot_20261207_234347.png'],  # battle → main 命中 lt_win
            lt_frames['screenshot_20261207_234349.png'],  # 命中 lt_reward
            lt_frames['screenshot_20261207_234355.png'],  # 返回列表：count==1 达上限停止
        ]
        win_st = {'idx': 0, 'touches': [], 'cavs': [], 'logs': []}
        w_lt1 = Worker(0)
        w_lt1.cishu_max = 1
        w_lt1.isRunning = True
        w_lt1.imgs = lt_imgs
        w_lt1.message_output = lambda m: win_st['logs'].append(m)
        w_lt1.sleep_fast = lambda t=0: not w_lt1.isRunning

        def _lt1_shot(tid):
            i = min(win_st['idx'], len(win_seq) - 1)
            win_st['idx'] += 1
            return win_seq[i].copy()

        def _lt1_cav(pos, tid, ref, **k):
            win_st['cavs'].append(list(pos))
            # 确认帧直接给下一张，验证 reuse_gone_map 复用不额外截屏
            nxt = min(win_st['idx'], len(win_seq) - 1)
            win_st['idx'] += 1
            action._last_verify_frame[tid] = win_seq[nxt].copy()
            return True

        sv_lt1 = (action.screenshot, action.touch, action.click_and_verify)
        action.screenshot = _lt1_shot
        action.touch = lambda pos, tid: win_st['touches'].append(list(pos))
        action.click_and_verify = _lt1_cav
        try:
            w_lt1.liaotufunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify = sv_lt1
        assert len(win_st['touches']) == 2, f'应先后点击卡片与进攻: {win_st}'
        assert 400 < win_st['touches'][0][0] < 640 and 120 < win_st['touches'][0][1] < 230
        assert 520 < win_st['touches'][1][0] < 660 and 300 < win_st['touches'][1][1] < 380
        assert len(win_st['cavs']) == 2, f'应分别点击胜利页与达摩页: {win_st}'
        assert any('寮突胜利：1/1' in m for m in win_st['logs']), win_st['logs']
        assert any('次数已达上限' in m for m in win_st['logs']), win_st['logs']
        ok('寮突完整胜利流程与选卡直连进攻校验')

        # 5. 失败流程校验：绝不点“再次挑战”，返回列表后跳过带箭矢左上卡片改点右上卡片
        lose_seq = [
            lt_frames['screenshot_20261207_234555.png'],  # 失败页
            lt_frames['screenshot_20261207_234609.png'],  # 返回列表（左上角带失败箭矢）
            lt_frames['screenshot_20261207_234305.png'],  # 右侧卡片弹出进攻
        ]
        lose_st = {'idx': 0, 'touches': [], 'cavs': [], 'logs': []}
        w_lt2 = Worker(0)
        w_lt2.cishu_max = 1
        w_lt2.isRunning = True
        w_lt2.imgs = lt_imgs
        w_lt2.message_output = lambda m: lose_st['logs'].append(m)
        w_lt2.sleep_fast = lambda t=0: not w_lt2.isRunning

        def _lt2_shot(tid):
            i = min(lose_st['idx'], len(lose_seq) - 1)
            lose_st['idx'] += 1
            return lose_seq[i].copy()

        def _lt2_cav(pos, tid, ref, **k):
            lose_st['cavs'].append(list(pos))
            action._last_verify_frame[tid] = lose_seq[1].copy()
            return True

        def _lt2_touch(pos, tid):
            lose_st['touches'].append(list(pos))
            w_lt2.isRunning = False  # 选完下一张卡片后即停止校验坐标

        sv_lt2 = (action.screenshot, action.touch, action.click_and_verify)
        action.screenshot, action.touch, action.click_and_verify = _lt2_shot, _lt2_touch, _lt2_cav
        try:
            w_lt2.liaotufunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify = sv_lt2
        assert len(lose_st['cavs']) == 1 and lose_st['cavs'][0][1] >= 580, f'失败页点击应位于最底部空白而非再次挑战: {lose_st["cavs"]}'
        assert len(lose_st['touches']) == 1 and lose_st['touches'][0][0] > 700, f'返回后应跳过左上失败卡改点右上卡: {lose_st["touches"]}'
        ok('寮突失败页安全退出与跳过箭矢失败卡校验')

        # 6. 全失败屏自动匀速下滑与触底蜂鸣停止校验
        all_fail_frame = lt_frames['screenshot_20261207_234230.png'].copy()
        fail_stamp = lt_frames['screenshot_20261207_234609.png'][121:172, 608:662]
        for ry in (0, 120, 240, 360):
            for rx in (0, 300):
                all_fail_frame[121 + ry:172 + ry, 608 + rx:662 + rx] = fail_stamp
        assert all(c['has_fail'] for c in Worker._parse_liaotu_cards(all_fail_frame, lt_imgs))
        sw_st = {'swipes': [], 'alarms': 0, 'logs': []}
        w_lt3 = Worker(0)
        w_lt3.cishu_max = 5
        w_lt3.isRunning = True
        w_lt3.imgs = lt_imgs
        w_lt3.message_output = lambda m: sw_st['logs'].append(m)
        w_lt3.sleep_fast = lambda t=0: not w_lt3.isRunning

        sv_lt3 = (action.screenshot, action.swipe, action.alarm, action.save_diag)
        action.screenshot = lambda tid: all_fail_frame.copy()
        action.swipe = lambda pos, tid, dy, duration=None: sw_st['swipes'].append((pos, dy, duration))
        action.alarm = lambda n: sw_st.__setitem__('alarms', sw_st['alarms'] + n)
        action.save_diag = lambda *a, **k: 'mock_diag.png'
        try:
            w_lt3.liaotufunc()
        finally:
            action.screenshot, action.swipe, action.alarm, action.save_diag = sv_lt3
        assert len(sw_st['swipes']) == 2 and all(
            450 <= p[0] <= 600 and d is not None and d >= 450 for p, _, d in sw_st['swipes']
        ), sw_st
        assert sw_st['alarms'] >= 2 and any('列表底部' in m for m in sw_st['logs']), sw_st
        ok('寮突全失败屏匀速下滑与触底蜂鸣停止校验')

        # 7. 0/6 冷却检测与击败次数数字区变化唤醒校验
        import yys as _yys_lt
        cd_recovered = lt_frames['screenshot_20261207_234230.png'].copy()
        # 修改 LIAOTU_COUNT_ROI 区域模拟 0/6 -> 1/6 数字变化
        cd_recovered[504:520, 246:258] = 255
        cd_st = {'phase': 0, 'logs': [], 't': 1000.0, 'entered_cd': False, 'woke_up': False}
        w_lt4 = Worker(0)
        w_lt4.cishu_max = 5
        w_lt4.isRunning = True
        w_lt4.imgs = lt_imgs

        def _lt4_log(m):
            cd_st['logs'].append(m)
            if '0/6 冷却中' in m:
                cd_st['entered_cd'] = True
            if '检测到击败次数恢复' in m:
                cd_st['woke_up'] = True
                w_lt4.isRunning = False

        w_lt4.message_output = _lt4_log

        def _lt4_sleep(t=0):
            cd_st['t'] += t
            return not w_lt4.isRunning

        w_lt4.sleep_fast = _lt4_sleep

        # 场景：卡1点进攻未进战 -> 关弹窗 -> 卡2点进攻未进战 -> 进冷却 -> 1帧不变 -> 1帧数字变化唤醒
        cd_poll = {'n': 0}

        def _lt4_shot(tid):
            if not cd_st['entered_cd']:
                # 只要弹窗已开就持续返回弹窗帧，让 2.2s 轮询判定未进战
                return lt_frames['screenshot_20261207_234249.png'].copy()
            cd_poll['n'] += 1
            if cd_poll['n'] <= 2:
                return lt_frames['screenshot_20261207_234230.png'].copy()
            return cd_recovered.copy()

        sv_lt4 = (action.screenshot, action.touch, _yys_lt.time.time)
        action.screenshot = _lt4_shot
        action.touch = lambda pos, tid: None
        _yys_lt.time.time = lambda: cd_st['t']
        try:
            w_lt4.liaotufunc()
        finally:
            action.screenshot, action.touch, _yys_lt.time.time = sv_lt4
        assert cd_st['entered_cd'] and cd_st['woke_up'], cd_st['logs']
        ok('寮突 0/6 冷却自动检测与次数恢复唤醒校验')

        # 8. 暗色遮罩护栏校验：弹窗遮罩下无 lt_jg 时严禁误选/连跳 8 张卡，应点左侧空白关闭遮罩
        dimmed_no_jg = lt_frames['screenshot_20261207_234249.png'].copy()
        dimmed_no_jg[300:380, 515:660] = 40  # 遮掉进攻按钮模拟未知暗色弹窗
        dm_st = {'touches': [], 'logs': [], 'shots': 0}
        w_lt5 = Worker(0)
        w_lt5.cishu_max = 5
        w_lt5.isRunning = True
        w_lt5.imgs = lt_imgs
        w_lt5.message_output = lambda m: dm_st['logs'].append(m)
        w_lt5.sleep_fast = lambda t=0: not w_lt5.isRunning

        def _lt5_touch(pos, tid):
            dm_st['touches'].append(list(pos))
            w_lt5.isRunning = False

        sv_lt5 = (action.screenshot, action.touch)
        action.screenshot = lambda tid: dimmed_no_jg.copy()
        action.touch = _lt5_touch
        try:
            w_lt5.liaotufunc()
        finally:
            action.screenshot, action.touch = sv_lt5
        assert len(dm_st['touches']) == 1 and dm_st['touches'][0][0] < 300, f'暗色遮罩下应点左侧空白而非背景卡片: {dm_st}'
        assert not any('跳过该结界' in m for m in dm_st['logs']), dm_st['logs']
        ok('寮突暗色遮罩护栏防误跳 8 卡校验')

        # 9. 列表瞬态刷新防误停 + 持续空视口向上回滚探查校验
        empty_list = lt_frames['screenshot_20261207_234230.png'].copy()
        empty_list[115:580, 370:965] = 170  # 仅保留外框与右侧阴阳寮标签，模拟卡片加载中空视口
        em_st = {'shots': 0, 'swipes': [], 'touches': [], 'logs': []}
        w_lt6 = Worker(0)
        w_lt6.cishu_max = 5
        w_lt6.isRunning = True
        w_lt6.imgs = lt_imgs
        w_lt6.message_output = lambda m: em_st['logs'].append(m)
        w_lt6.sleep_fast = lambda t=0: not w_lt6.isRunning

        def _lt6_shot(tid):
            em_st['shots'] += 1
            # 前 7 帧空视口（验证不早停且第 7 帧触发向上回滚），第 8 帧恢复有卡列表
            return empty_list.copy() if em_st['shots'] <= 7 else lt_frames['screenshot_20261207_234230.png'].copy()

        def _lt6_touch(pos, tid):
            em_st['touches'].append(list(pos))
            w_lt6.isRunning = False

        sv_lt6 = (action.screenshot, action.touch, action.swipe)
        action.screenshot = _lt6_shot
        action.touch = _lt6_touch
        action.swipe = lambda pos, tid, dy, duration=None: em_st['swipes'].append((pos, dy, duration))
        try:
            w_lt6.liaotufunc()
        finally:
            action.screenshot, action.touch, action.swipe = sv_lt6
        assert len(em_st['swipes']) == 1 and em_st['swipes'][0][1] < 0, f'持续空视口应先向上滑动探查: {em_st}'
        assert len(em_st['touches']) == 1, f'列表恢复后应正常继续选卡而非停机: {em_st}'
        assert not any('脚本停止' in m for m in em_st['logs']), em_st['logs']
        ok('寮突列表刷新防误停与空视口向上回滚探查校验')

        # 10. 整个寮“已攻破”场景校验：有可击破结界时继续击破（不误判暗色遮罩），全破无可击破时自动停止
        if 'screenshot_20261213_223708.png' in lt_frames:
            lb_frame = lt_frames['screenshot_20261213_223708.png']
            assert 'lt_liao_broken' in lt_imgs, '缺少 lt_liao_broken 模板'
            assert action.locate(lb_frame, lt_imgs['lt_liao_broken'], 0, multiscale=False), '应命中整个寮已攻破印章'
            assert not action.locate(lt_frames['screenshot_20261207_234230.png'], lt_imgs['lt_liao_broken'], 0, multiscale=False)
            c_lb = Worker._parse_liaotu_cards(lb_frame, lt_imgs)
            assert len(c_lb) == 8, f'应解析出 8 张卡片: {len(c_lb)}'
            assert [c['is_broken'] for c in c_lb] == [False, False, False, False, True, True, True, True], [
                (c['col'], c['cy'], c['is_broken']) for c in c_lb
            ]

            # 10a. 仍有 4 个可击破结界：不能误判为暗色遮罩，应选中左上第 1 张未击破结界继续攻打
            lb_go_st = {'touches': [], 'logs': []}
            w_lt7 = Worker(0)
            w_lt7.cishu_max = 5
            w_lt7.isRunning = True
            w_lt7.imgs = lt_imgs
            w_lt7.message_output = lambda m: lb_go_st['logs'].append(m)
            w_lt7.sleep_fast = lambda t=0: not w_lt7.isRunning

            def _lt7_touch(pos, tid):
                lb_go_st['touches'].append(list(pos))
                w_lt7.isRunning = False

            sv_lt7 = (action.screenshot, action.touch)
            action.screenshot = lambda tid: lb_frame.copy()
            action.touch = _lt7_touch
            try:
                w_lt7.liaotufunc()
            finally:
                action.screenshot, action.touch = sv_lt7
            assert len(lb_go_st['touches']) == 1, lb_go_st
            assert 400 < lb_go_st['touches'][0][0] < 640 and 130 < lb_go_st['touches'][0][1] < 240, lb_go_st
            assert not any('暗色弹窗遮罩' in m or '脚本停止' in m for m in lb_go_st['logs']), lb_go_st['logs']

            # 10b. 整个寮全部突破（8/8 均已破）：不下滑浪费时间，直接蜂鸣停止
            all_brk_frame = lb_frame.copy()
            # 将下半区 2 行已击破卡片(y=360..596)复制到上半区(y=124..360)模拟全寮已破
            all_brk_frame[124:360, 370:960] = lb_frame[360:596, 370:960]
            c_all_brk = Worker._parse_liaotu_cards(all_brk_frame, lt_imgs)
            assert len(c_all_brk) == 8 and all(c['is_broken'] for c in c_all_brk), [
                (c['cy'], c['is_broken']) for c in c_all_brk
            ]
            lb_stop_st = {'touches': [], 'swipes': [], 'alarms': 0, 'logs': []}
            w_lt8 = Worker(0)
            w_lt8.cishu_max = 5
            w_lt8.isRunning = True
            w_lt8.imgs = lt_imgs
            w_lt8.message_output = lambda m: lb_stop_st['logs'].append(m)
            w_lt8.sleep_fast = lambda t=0: not w_lt8.isRunning

            sv_lt8 = (action.screenshot, action.touch, action.swipe, action.alarm, action.save_diag)
            action.screenshot = lambda tid: all_brk_frame.copy()
            action.touch = lambda pos, tid: lb_stop_st['touches'].append(list(pos))
            action.swipe = lambda pos, tid, dy, duration=None: lb_stop_st['swipes'].append((pos, dy))
            action.alarm = lambda n: lb_stop_st.__setitem__('alarms', lb_stop_st['alarms'] + n)
            action.save_diag = lambda *a, **k: 'mock_all_broken.png'
            try:
                w_lt8.liaotufunc()
            finally:
                action.screenshot, action.touch, action.swipe, action.alarm, action.save_diag = sv_lt8
            assert not lb_stop_st['touches'] and not lb_stop_st['swipes'], lb_stop_st
            assert lb_stop_st['alarms'] >= 2 and any('整个寮已攻破' in m and '脚本停止' in m for m in lb_stop_st['logs']), lb_stop_st
            ok('寮突整个寮已攻破：有可击破继续打 + 全破自动停机校验')

    # ============================================================
    # 牌中幻境专项测试（基于 yys/pzhj 全部 32 张真实截图）
    # ============================================================
    pz_dir = os.path.join(ROOT, 'yys', 'pzhj')
    if os.path.isdir(pz_dir):
        pz_imgs = action.load_imgs('yys')
        pz_files = sorted(f for f in os.listdir(pz_dir) if f.endswith('.png'))
        pz_frames = {
            fn: cv2.cvtColor(
                cv2.imdecode(np.fromfile(os.path.join(pz_dir, fn), np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            for fn in pz_files
        }

        # 1. Worker.func 注册 + 全部 32 张截图模板正负分离度校验
        w_reg = Worker(0)
        pz_entry = next((f for f in w_reg.func if '牌中幻境' in f['description']), None)
        assert pz_entry is not None and pz_entry['count_default'] == 240, w_reg.func
        pz_expected_top = {
            'screenshot_20261211_005553.png': 'pz_entry_tingyuan',
            'screenshot_20261211_005617.png': 'pz_entry_main',
            'screenshot_20261211_005631.png': 'pz_guide_continue',
            'screenshot_20261211_005658.png': 'pz_next_confirm',
            'screenshot_20261211_005704.png': 'pz_reward_popup',
            'screenshot_20261211_005721.png': 'pz_battle_tiaozhan',
            'screenshot_20261211_005739.png': 'lt_reward',
            'screenshot_20261211_005920.png': 'pz_reward_popup',
            'screenshot_20261211_010002.png': 'pz_reward_popup',
            'screenshot_20261211_010022.png': 'pz_battle_tiaozhan',
            'screenshot_20261211_010220.png': 'pz_next_confirm',
            'screenshot_20261211_010224.png': 'pz_reward_popup',
        }
        pz_wants = [(k, pz_imgs[k]) for k in Worker.PZHJ_MAIN_TARGETS if k in pz_imgs]
        for fn, frame in pz_frames.items():
            hit = action.locate_ordered(frame, pz_wants, multiscale=False)
            exp = pz_expected_top.get(fn, 'pz_board_badge')
            assert hit is not None and hit[0] == exp, f'{fn} 期望优先命中 {exp}，实际: {hit}'
        ok('牌中幻境功能注册与全部 32 张真实截图模板优先级分离校验')

        # 2. 全部 20 张棋盘 40 格六边形识别 + BFS 选格 + 右上角门票数字 0~9 读取校验
        pz_board_truth = [
            ('screenshot_20261211_005636.png', 42, (3, 3), 'chest'),
            ('screenshot_20261211_005714.png', 42, (0, 0), 'step_to_target(d=2)'),
            ('screenshot_20261211_005743.png', 41, (2, 2), 'step_to_target(d=1)'),
            ('screenshot_20261211_005807.png', 40, (4, 1), 'direct_C'),
            ('screenshot_20261211_005825.png', 39, (4, 1), 'portal'),
            ('screenshot_20261211_005832.png', 39, (2, 0), 'step_to_target(d=7)'),
            ('screenshot_20261211_005848.png', 38, (2, 1), 'step_to_target(d=6)'),
            ('screenshot_20261211_005904.png', 37, (2, 1), 'step_to_target(d=6)'),
            ('screenshot_20261211_005917.png', 36, (4, 3), 'chest'),
            ('screenshot_20261211_005935.png', 35, (2, 3), 'step_to_target(d=4)'),
            ('screenshot_20261211_005959.png', 33, (1, 3), 'chest'),
            ('screenshot_20261211_010017.png', 32, (1, 5), 'step_to_target(d=1)'),
            ('screenshot_20261211_010036.png', 31, (1, 6), 'direct_R'),
            ('screenshot_20261211_010053.png', 30, (1, 2), 'step_to_target(d=2)'),
            ('screenshot_20261211_010119.png', 28, (2, 6), 'direct_C'),
            ('screenshot_20261211_010133.png', 27, (2, 6), 'chest'),
            ('screenshot_20261211_010149.png', 26, (1, 1), 'step_to_target(d=1)'),
            ('screenshot_20261211_010203.png', 25, (0, 0), 'direct_C'),
            ('screenshot_20261211_010216.png', 24, (0, 0), 'portal'),
            ('screenshot_20261211_010228.png', 24, (0, 5), 'step_to_target(d=2)'),
        ]
        for fn, exp_tk, exp_rc, exp_rsn in pz_board_truth:
            frame = pz_frames[fn]
            grid = Worker._parse_pzhj_board(frame, pz_imgs)
            assert len(grid) == 40, f'{fn} 格数异常: {len(grid)}'
            rc, rsn = Worker._pick_pzhj_cell(grid, rush_boss=True)
            assert (rc, rsn) == (exp_rc, exp_rsn), f'{fn} 选格异常: got {(rc, rsn)}, want {(exp_rc, exp_rsn)}'
            tk = Worker._read_pzhj_tickets(frame, pz_imgs)
            assert tk == exp_tk, f'{fn} 门票读取异常: got {tk}, want {exp_tk}'
        # 合成 0 门票画面（擦掉十位数字，仅保留 005807 中个位 '0'）验证精确读出 0
        zero_board = pz_frames['screenshot_20261211_005807.png'].copy()
        zero_board[18:40, 1055:1071] = zero_board[18:40, 1035:1051]
        assert Worker._read_pzhj_tickets(zero_board, pz_imgs) == 0, '合成 0 门票画面应精确识别为 0'
        ok('牌中幻境 20 张棋盘 800 格解析 + BFS 最短路 + 门票数字(含0)读取校验')

        # 3. pzhjfunc 全链路状态机回放：庭院→活动主页→引导→宝箱→奖励→传送门→确定→选格→挑战计次→达摩结算→0门票报警停机
        pz_seq = [
            pz_frames['screenshot_20261211_005553.png'],  # 0: 庭院入口
            pz_frames['screenshot_20261211_005617.png'],  # 1: 活动主界面
            pz_frames['screenshot_20261211_005631.png'],  # 2: 新手引导
            pz_frames['screenshot_20261211_005917.png'],  # 3: 棋盘开金色宝箱 (4,3)
            pz_frames['screenshot_20261211_005920.png'],  # 4: 获得奖励弹窗
            pz_frames['screenshot_20261211_010216.png'],  # 5: 棋盘点下一层传送门 (0,0)
            pz_frames['screenshot_20261211_010220.png'],  # 6: 是否前往下一层确认弹窗 → 点确定(669,389)
            pz_frames['screenshot_20261211_010224.png'],  # 7: 过层获得奖励弹窗
            pz_frames['screenshot_20261211_010036.png'],  # 8: 棋盘直击红手 (1,6)
            pz_frames['screenshot_20261211_010022.png'],  # 9: 战斗事件 → 点挑战 x1，进 battle 并计次=1
            pz_frames['screenshot_20261211_005739.png'],  # 10: 达摩结算 → 点击继续回 main
            zero_board,                                   # 11: 0 门票且无免费宝箱/传送门 → 报警停机
        ]
        pz_st = {'idx': 0, 'clicks': [], 'alarms': [], 'logs': []}
        w_pz1 = Worker(0)
        w_pz1.cishu_max = 100
        w_pz1.isRunning = True
        w_pz1.imgs = pz_imgs
        w_pz1.message_output = lambda m: pz_st['logs'].append(m)
        w_pz1.sleep_fast = lambda t=0: not w_pz1.isRunning

        def _pz1_shot(tid):
            return pz_seq[min(pz_st['idx'], len(pz_seq) - 1)].copy()

        def _pz1_cav(pos, tid, ref, **k):
            pz_st['clicks'].append((pz_st['idx'], list(pos)))
            if pz_st['idx'] < len(pz_seq) - 1:
                pz_st['idx'] += 1
            action._last_verify_frame[tid] = pz_seq[pz_st['idx']].copy()
            return True

        sv_pz1 = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot, action.click_and_verify = _pz1_shot, _pz1_cav
        action.alarm = lambda n=1: pz_st['alarms'].append(n)
        try:
            w_pz1.pzhjfunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_pz1
        assert len(pz_st['clicks']) == 11, f'全链路应执行 11 次有效点击，实际: {pz_st["clicks"]}'
        # 校验第 6 步确认弹窗点了右侧黄色确定 (669, 389)
        c6 = pz_st['clicks'][6][1]
        assert 590 < c6[0] < 745 and 355 < c6[1] < 425, f'下一层确认弹窗未点确定: {c6}'
        # 校验第 8 步直击红手 (1,6) 坐标 (884, 303)
        rx_16, ry_16 = Worker._pzhj_cell_xy(1, 6)
        c8 = pz_st['clicks'][8][1]
        assert abs(c8[0] - rx_16) <= 25 and abs(c8[1] - ry_16) <= 20, f'未直击红手(1,6): {c8}'
        assert pz_st['alarms'] == [2] and any('剩余挑战次数为 0' in m for m in pz_st['logs']), pz_st['logs']
        ok('牌中幻境全链路状态机回放与 0 门票停机报警校验')

        # 4. 暗色遮罩防护 + 单格连败 skip_cells 避让切换次优格校验
        dimmed_board = (pz_frames['screenshot_20261211_005714.png'].astype(np.float32) * 0.42).astype(np.uint8)
        pz2_st = {'phase': 0, 'touches': [], 'clicks': [], 'logs': [], 'alarms': []}
        w_pz2 = Worker(0)
        w_pz2.cishu_max = 5
        w_pz2.isRunning = True
        w_pz2.imgs = pz_imgs
        w_pz2.message_output = lambda m: pz2_st['logs'].append(m)
        w_pz2.sleep_fast = lambda t=0: not w_pz2.isRunning

        def _pz2_shot(tid):
            # 第 1 帧暗色遮罩棋盘；之后为正常 005714 棋盘，测试 (0,0) 连败 2 次后自动切到次优格
            return dimmed_board.copy() if pz2_st['phase'] == 0 else pz_frames['screenshot_20261211_005714.png'].copy()

        def _pz2_touch(pos, tid):
            pz2_st['touches'].append(list(pos))
            pz2_st['phase'] = 1

        def _pz2_cav(pos, tid, ref, **k):
            pz2_st['clicks'].append(list(pos))
            if len(pz2_st['clicks']) <= 2:
                return False  # 前两次点 (0,0) 模拟画面无变化触发 skip_cells
            w_pz2.isRunning = False  # 第 3 次成功切到次优格即结束测试
            return True

        sv_pz2 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot, action.touch, action.click_and_verify = _pz2_shot, _pz2_touch, _pz2_cav
        action.alarm = lambda n=1: pz2_st['alarms'].append(n)
        try:
            w_pz2.pzhjfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_pz2
        assert len(pz2_st['touches']) == 1 and pz2_st['touches'][0][1] > 550, f'暗色遮罩应点空白关闭: {pz2_st}'
        assert len(pz2_st['clicks']) == 3, f'应尝试原格2次并切换次优格1次: {pz2_st["clicks"]}'
        x00, y00 = Worker._pzhj_cell_xy(0, 0)
        assert abs(pz2_st['clicks'][0][0] - x00) <= 25 and abs(pz2_st['clicks'][1][0] - x00) <= 25
        # 第 3 次点击必不在 (0,0)
        assert abs(pz2_st['clicks'][2][0] - x00) > 35 or abs(pz2_st['clicks'][2][1] - y00) > 35, pz2_st['clicks']
        assert any('本层临时跳过' in m for m in pz2_st['logs']), pz2_st['logs']
        ok('牌中幻境暗色遮罩防护与单格卡死避让切格校验')

    # ============================================================
    # 罪狱试炼专项测试（基于 yys/zysl 全部 5 张真实截图 + pzhj 负样本）
    # ============================================================
    zy_dir = os.path.join(ROOT, 'yys', 'zysl')
    if os.path.isdir(zy_dir):
        zy_imgs = action.load_imgs('yys')
        zy_files = sorted(f for f in os.listdir(zy_dir) if f.endswith('.png'))
        zy_frames = {
            fn: cv2.cvtColor(
                cv2.imdecode(np.fromfile(os.path.join(zy_dir, fn), np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            for fn in zy_files
        }

        # 1. Worker.func 注册 + 全部 5 张真实截图优先级匹配 + pzhj 负样本无误触校验
        w_zy_reg = Worker(0)
        zy_entry = next((f for f in w_zy_reg.func if '罪狱试炼' in f['description']), None)
        assert zy_entry is not None and zy_entry['count_default'] == 900, w_zy_reg.func
        zy_expected_top = {
            'screenshot_20261211_011825.png': 'pz_entry_tingyuan',
            'screenshot_20261211_011835.png': 'zy_entry_main',
            'screenshot_20261211_011839.png': 'zy_tiaozhan',
            'screenshot_20261211_011905.png': 'lt_reward',
            'screenshot_20261211_011909.png': 'zy_tiaozhan',
        }
        zy_wants = [(k, zy_imgs[k]) for k in Worker.ZYSL_MAIN_TARGETS if k in zy_imgs]
        for fn, frame in zy_frames.items():
            hit = action.locate_ordered(frame, zy_wants, multiscale=False)
            exp = zy_expected_top[fn]
            assert hit is not None and hit[0] == exp, f'{fn} 期望优先命中 {exp}，实际: {hit}'
        # 交叉负样本校验：pzhj 32 张图中无任何帧误触 zy_tiaozhan，仅 005617 命中 zy_entry_main
        if os.path.isdir(pz_dir):
            for fn, frame in pz_frames.items():
                assert not action.locate(frame, zy_imgs['zy_tiaozhan'], 0, multiscale=False), (
                    f'pzhj 负样本 {fn} 不应命中 zy_tiaozhan'
                )
                hit_entry = action.locate(frame, zy_imgs['zy_entry_main'], 0, multiscale=False)
                if fn == 'screenshot_20261211_005617.png':
                    assert hit_entry, f'{fn} 应跨帧命中 zy_entry_main'
                else:
                    assert not hit_entry, f'pzhj 负样本 {fn} 不应命中 zy_entry_main'
        ok('罪狱试炼功能注册、5 张真图优先级分离与 32 张负样本交叉校验')

        # 2. 顶栏剩余挑战次数识别（900 / 899 / 合成 0）
        assert Worker._read_zysl_tickets(zy_frames['screenshot_20261211_011839.png'], zy_imgs) == 900
        assert Worker._read_zysl_tickets(zy_frames['screenshot_20261211_011909.png'], zy_imgs) == 899
        zero_zy = zy_frames['screenshot_20261211_011839.png'].copy()
        # 擦除 '900' 的百位与十位 (x=704..729)，仅保留个位 '0' (x=730..740)
        zero_zy[18:38, 704:729] = zero_zy[18:38, 670:695]
        assert Worker._read_zysl_tickets(zero_zy, zy_imgs) == 0, '合成 0 门票画面应精确识别为 0'
        ok('罪狱试炼顶栏剩余挑战次数(900/899/0)识别校验')

        # 3. 全链路状态机回放：庭院→活动主页→挑战(900)→达摩结算→挑战(899)→达摩结算→0门票报警停机
        zy_seq = [
            zy_frames['screenshot_20261211_011825.png'],  # 0: 庭院入口
            zy_frames['screenshot_20261211_011835.png'],  # 1: 活动主页「罪狱试炼」
            zy_frames['screenshot_20261211_011839.png'],  # 2: 主界面(900) → 点挑战 (count=1)
            zy_frames['screenshot_20261211_011905.png'],  # 3: 达摩结算 → 点安全空白区
            zy_frames['screenshot_20261211_011909.png'],  # 4: 主界面(899) → 点挑战 (count=2)
            zy_frames['screenshot_20261211_011905.png'],  # 5: 达摩结算 → 点安全空白区
            zero_zy,                                      # 6: 0 门票 → 报警停机
        ]
        zy_st = {'idx': 0, 'clicks': [], 'alarms': [], 'logs': []}
        w_zy1 = Worker(0)
        w_zy1.cishu_max = 900
        w_zy1.isRunning = True
        w_zy1.imgs = zy_imgs
        w_zy1.message_output = lambda m: zy_st['logs'].append(m)
        w_zy1.sleep_fast = lambda t=0: not w_zy1.isRunning

        def _zy1_shot(tid):
            return zy_seq[min(zy_st['idx'], len(zy_seq) - 1)].copy()

        def _zy1_cav(pos, tid, ref, **k):
            zy_st['clicks'].append((zy_st['idx'], list(pos)))
            if zy_st['idx'] < len(zy_seq) - 1:
                zy_st['idx'] += 1
            action._last_verify_frame[tid] = zy_seq[zy_st['idx']].copy()
            return True

        sv_zy1 = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot, action.click_and_verify = _zy1_shot, _zy1_cav
        action.alarm = lambda n=1: zy_st['alarms'].append(n)
        try:
            w_zy1.zyslfunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_zy1
        assert len(zy_st['clicks']) == 6, f'全链路应执行 6 次有效点击，实际: {zy_st["clicks"]}'
        # 校验第 2/4 步点击右下角挑战按钮，第 3/5 步点击安全空白区 (500, 590)
        for step_i in (2, 4):
            cx, cy = zy_st['clicks'][step_i][1]
            assert 990 <= cx <= 1100 and 510 <= cy <= 590, f'第 {step_i} 步未点挑战按钮: {(cx, cy)}'
        for step_i in (3, 5):
            cx, cy = zy_st['clicks'][step_i][1]
            assert 430 <= cx <= 570 and 565 <= cy <= 615, f'第 {step_i} 步未点安全空白区: {(cx, cy)}'
        assert zy_st['alarms'] == [2] and any('剩余挑战次数为 0' in m for m in zy_st['logs']), zy_st['logs']
        assert any('罪狱试炼挑战：2/900' in m for m in zy_st['logs']), zy_st['logs']
        ok('罪狱试炼全链路状态机回放与 0 门票停机报警校验')

        # 4. 次数上限停机 + 暗色遮罩防护 + notili 停机 + 连续失败 3 次停机校验
        # 4a. cishu_max=1 达上限在主界面停机，不多打第 2 轮
        zy_cap_seq = [
            zy_frames['screenshot_20261211_011839.png'],
            zy_frames['screenshot_20261211_011905.png'],
            zy_frames['screenshot_20261211_011909.png'],
        ]
        cap_st = {'idx': 0, 'clicks': [], 'alarms': [], 'logs': []}
        w_zy2 = Worker(0)
        w_zy2.cishu_max = 1
        w_zy2.isRunning = True
        w_zy2.imgs = zy_imgs
        w_zy2.message_output = lambda m: cap_st['logs'].append(m)
        w_zy2.sleep_fast = lambda t=0: not w_zy2.isRunning

        def _zy2_cav(pos, tid, ref, **k):
            cap_st['clicks'].append(list(pos))
            if cap_st['idx'] < len(zy_cap_seq) - 1:
                cap_st['idx'] += 1
            action._last_verify_frame[tid] = zy_cap_seq[cap_st['idx']].copy()
            return True

        sv_zy2 = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot = lambda tid: zy_cap_seq[cap_st['idx']].copy()
        action.click_and_verify = _zy2_cav
        action.alarm = lambda n=1: cap_st['alarms'].append(n)
        try:
            w_zy2.zyslfunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_zy2
        assert len(cap_st['clicks']) == 2 and cap_st['alarms'] == [2], cap_st
        assert any('已达设定挑战次数上限（1/1）' in m for m in cap_st['logs']), cap_st['logs']

        # 4b. 暗色遮罩防护（严禁点底层挑战按钮，应点空白关闭）+ notili 停机
        dimmed_zy = (zy_frames['screenshot_20261211_011839.png'].astype(np.float32) * 0.42).astype(np.uint8)
        notili_zy = zy_frames['screenshot_20261211_011839.png'].copy()
        nt_img = zy_imgs['notili'][0]
        nh, nw = nt_img.shape[:2]
        notili_zy[260:260 + nh, 500:500 + nw] = nt_img
        grd_st = {'phase': 0, 'touches': [], 'cavs': [], 'alarms': [], 'logs': []}
        w_zy3 = Worker(0)
        w_zy3.cishu_max = 10
        w_zy3.isRunning = True
        w_zy3.imgs = zy_imgs
        w_zy3.message_output = lambda m: grd_st['logs'].append(m)
        w_zy3.sleep_fast = lambda t=0: not w_zy3.isRunning

        def _zy3_touch(pos, tid):
            grd_st['touches'].append(list(pos))
            grd_st['phase'] = 1  # 点完空白后弹出 notili

        sv_zy3 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot = lambda tid: dimmed_zy.copy() if grd_st['phase'] == 0 else notili_zy.copy()
        action.touch = _zy3_touch
        action.click_and_verify = lambda *a, **k: (grd_st['cavs'].append(a[0]), True)[1]
        action.alarm = lambda n=1: grd_st['alarms'].append(n)
        try:
            w_zy3.zyslfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_zy3
        assert len(grd_st['cavs']) == 0, f'暗色遮罩与 notili 下不应点击挑战: {grd_st}'
        assert len(grd_st['touches']) == 1 and 430 <= grd_st['touches'][0][0] <= 570, grd_st
        assert grd_st['alarms'] == [2] and any('体力/门票不足' in m for m in grd_st['logs']), grd_st['logs']

        # 4c. 连续战败 3 次自动蜂鸣停机校验（含单次战败关闭连点失败不重复计次验证）
        shibai_zy = np.zeros((640, 1136, 3), dtype=np.uint8)
        sb_img = zy_imgs['shibai'][0]
        sh_h, sh_w = sb_img.shape[:2]
        shibai_zy[220:220 + sh_h, 520:520 + sh_w] = sb_img
        fail_seq = [
            zy_frames['screenshot_20261211_011839.png'], shibai_zy,
            zy_frames['screenshot_20261211_011839.png'], shibai_zy,
            zy_frames['screenshot_20261211_011839.png'], shibai_zy,
        ]
        fl_st = {'idx': 0, 'clicks': [], 'fail_miss': 0, 'alarms': [], 'logs': []}
        w_zy4 = Worker(0)
        w_zy4.cishu_max = 10
        w_zy4.isRunning = True
        w_zy4.imgs = zy_imgs
        w_zy4.message_output = lambda m: fl_st['logs'].append(m)
        w_zy4.sleep_fast = lambda t=0: not w_zy4.isRunning

        def _zy4_cav(pos, tid, ref, **k):
            fl_st['clicks'].append((fl_st['idx'], list(pos)))
            # 第 1 场战败前两次关闭均模拟点击未生效，验证不会重复累加 consec_fails
            if fl_st['idx'] == 1 and fl_st['fail_miss'] < 2:
                fl_st['fail_miss'] += 1
                return False
            if fl_st['idx'] < len(fail_seq) - 1:
                fl_st['idx'] += 1
            action._last_verify_frame[tid] = fail_seq[fl_st['idx']].copy()
            return True

        sv_zy4 = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot = lambda tid: fail_seq[fl_st['idx']].copy()
        action.click_and_verify = _zy4_cav
        action.alarm = lambda n=1: fl_st['alarms'].append(n)
        try:
            w_zy4.zyslfunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_zy4
        assert len(fl_st['clicks']) == 7, f'3 场战败(含第1场2次未生效重试)应执行 7 次点击，实际: {fl_st["clicks"]}'
        assert fl_st['alarms'] == [2] and any('连续失败 3 次' in m for m in fl_st['logs']), fl_st['logs']

        # 4d. 点击挑战后在 battle 态弹出 notili（余票充足但体力耗尽）应立即报警停机
        bt_notili_seq = [zy_frames['screenshot_20261211_011839.png'], notili_zy]
        bn_st = {'idx': 0, 'clicks': [], 'alarms': [], 'logs': []}
        w_zy5 = Worker(0)
        w_zy5.cishu_max = 10
        w_zy5.isRunning = True
        w_zy5.imgs = zy_imgs
        w_zy5.message_output = lambda m: bn_st['logs'].append(m)
        w_zy5.sleep_fast = lambda t=0: not w_zy5.isRunning

        def _zy5_cav(pos, tid, ref, **k):
            bn_st['clicks'].append((bn_st['idx'], list(pos)))
            bn_st['idx'] = 1
            action._last_verify_frame[tid] = bt_notili_seq[1].copy()
            return True

        sv_zy5 = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot = lambda tid: bt_notili_seq[bn_st['idx']].copy()
        action.click_and_verify = _zy5_cav
        action.alarm = lambda n=1: bn_st['alarms'].append(n)
        try:
            w_zy5.zyslfunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_zy5
        assert len(bn_st['clicks']) == 1 and bn_st['alarms'] == [2], bn_st
        assert any('体力/门票不足' in m for m in bn_st['logs']), bn_st['logs']
        ok('罪狱试炼次数上限、暗色遮罩、双态 notili 与连续战败去重防护校验')

    # ============================================================
    # 13. 个人突破：模板隔离、九宫格/突破券识别、阶段达摩去重、末个结界退 N 次保级与边界防护
    # ============================================================
    gr_dir = os.path.join(ROOT, 'yys', 'grtp')
    if os.path.isdir(gr_dir):
        gr_imgs = action.load_imgs('yys')
        for tk in ('gr_tab_geren', 'gr_broken', 'gr_zaici_tz', 'gr_retry_popup'):
            assert tk in gr_imgs, f'缺少个人突破模板: {tk}'

        gr_frames = {}
        for fn in sorted(os.listdir(gr_dir)):
            if fn.endswith('.png'):
                bgr = cv2.imdecode(np.fromfile(os.path.join(gr_dir, fn), np.uint8), cv2.IMREAD_COLOR)
                gr_frames[fn] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 1. 模板隔离校验
        tab_pos = {'screenshot_20261211_012214.png', 'screenshot_20261211_012304.png',
                   'screenshot_20261211_012309.png', 'screenshot_20261211_012329.png'}
        zc_pos = {'screenshot_20261211_012619.png', 'screenshot_20261211_012636.png',
                  'screenshot_20261211_012645.png'}
        rt_pos = {'screenshot_20261211_012625.png'}
        for fn, rgb in gr_frames.items():
            has_tab = bool(action.locate(rgb, gr_imgs['gr_tab_geren'], 0, multiscale=False))
            has_zc = bool(action.locate(rgb, gr_imgs['gr_zaici_tz'], 0, multiscale=False))
            has_rt = bool(action.locate(rgb, gr_imgs['gr_retry_popup'], 0, multiscale=False))
            assert has_tab == (fn in tab_pos), f'gr_tab_geren 误判 {fn}: {has_tab}'
            assert has_zc == (fn in zc_pos), f'gr_zaici_tz 误判 {fn}: {has_zc}'
            assert has_rt == (fn in rt_pos), f'gr_retry_popup 误判 {fn}: {has_rt}'
        ok('个人突破新增 4 模板正负样本完全隔离校验')

        # 2. 九宫格解析 + 暗色遮罩亮度 + 右上角 X/30 突破券识别
        cells_14 = Worker._parse_grtp_board(gr_frames['screenshot_20261211_012214.png'], gr_imgs)
        brk_14 = [(c['r'], c['c']) for c in cells_14 if c['broken']]
        assert brk_14 == [(0, 2), (1, 2)], f'012214 已破格错误: {brk_14}'
        cells_29 = Worker._parse_grtp_board(gr_frames['screenshot_20261211_012329.png'], gr_imgs)
        brk_29 = [(c['r'], c['c']) for c in cells_29 if c['broken']]
        assert brk_29 == [(0, 0), (0, 1), (0, 2), (1, 2)], f'012329 已破格错误: {brk_29}'
        assert Worker._grtp_board_brightness(gr_frames['screenshot_20261211_012214.png']) > 140
        assert Worker._grtp_board_brightness(gr_frames['screenshot_20261211_012304.png']) < 90
        assert Worker._grtp_board_brightness(gr_frames['screenshot_20261211_012309.png']) < 90
        assert Worker._read_grtp_tickets(gr_frames['screenshot_20261211_012214.png'], gr_imgs) == 4
        assert Worker._read_grtp_tickets(gr_frames['screenshot_20261211_012329.png'], gr_imgs) == 2

        # 构造「8 破 1 未破（仅剩 (2,2)）」和「0/30 零票」合成图
        one_left_board = gr_frames['screenshot_20261211_012329.png'].copy()
        brk_patch = one_left_board[130:235, 720:1002].copy()
        for r, c in ((1, 0), (1, 1), (2, 0), (2, 1)):
            y0, y1 = Worker.GRTP_ROWS[r]
            x0, x1 = Worker.GRTP_COLS[c]
            one_left_board[y0:y1, x0:x1] = brk_patch
        cells_1 = Worker._parse_grtp_board(one_left_board, gr_imgs)
        unbrk_1 = [(c['r'], c['c']) for c in cells_1 if not c['broken']]
        assert unbrk_1 == [(2, 2)], f'8破1未破解析错误: {unbrk_1}'

        zero_tkt_board = gr_frames['screenshot_20261211_012329.png'].copy()
        zero_tkt_board[20:35, 1034:1044] = zero_tkt_board[20:35, 1068:1078]  # 用 /30 的 '0' 替换 '2'
        assert Worker._read_grtp_tickets(zero_tkt_board, gr_imgs) == 0
        ok('个人突破九宫格状态、暗色遮罩与 X/30 突破券识别校验')

        # 3. 正常攻破 + 闭达摩/开达摩/3胜阶段达摩去重计次（全链路仅计 1 次）
        norm_seq = [
            gr_frames['screenshot_20261211_012214.png'],  # 0: 干净九宫格 (7未破)
            gr_frames['screenshot_20261211_012309.png'],  # 1: 进攻弹窗
            gr_frames['screenshot_20261211_012612.png'],  # 2: 战斗中
            gr_frames['screenshot_20261211_012324.png'],  # 3: 战后闭口红达摩
            gr_frames['screenshot_20261211_012259.png'],  # 4: 战后开口达摩
            gr_frames['screenshot_20261211_012304.png'],  # 5: 3胜阶段达摩(覆盖在暗色九宫格上)
            gr_frames['screenshot_20261211_012329.png'],  # 6: 回到干净九宫格 (达上限停机)
        ]
        n_st = {'idx': 0, 'touches': [], 'cavs': [], 'alarms': [], 'logs': [], 'battle_polls': 0}
        w_gr1 = Worker(0)
        w_gr1.cishu_max = 1
        w_gr1.grtp_retreat_count = 4
        w_gr1.isRunning = True
        w_gr1.imgs = gr_imgs
        w_gr1.message_output = lambda m: n_st['logs'].append(m)
        w_gr1.sleep_fast = lambda t=0: not w_gr1.isRunning

        def _gr1_scr(tid):
            if n_st['idx'] == 2:
                n_st['battle_polls'] += 1
                if n_st['battle_polls'] >= 2:
                    n_st['idx'] = 3
            return norm_seq[n_st['idx']].copy()

        def _gr1_touch(pos, tid):
            n_st['touches'].append((n_st['idx'], list(pos)))
            if n_st['idx'] in (0, 1):
                n_st['idx'] += 1

        def _gr1_cav(pos, tid, ref, **k):
            n_st['cavs'].append((n_st['idx'], list(pos)))
            if n_st['idx'] in (3, 4, 5):
                n_st['idx'] += 1
            action._last_verify_frame[tid] = norm_seq[n_st['idx']].copy()
            return True

        sv_gr1 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot = _gr1_scr
        action.touch = _gr1_touch
        action.click_and_verify = _gr1_cav
        action.alarm = lambda n=1: n_st['alarms'].append(n)
        try:
            w_gr1.grtpfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_gr1
        win_logs = [m for m in n_st['logs'] if '个人突破胜利：' in m]
        assert len(win_logs) == 1 and '1/1' in win_logs[0], n_st['logs']
        assert len(n_st['cavs']) == 3 and n_st['alarms'] == [2], n_st
        assert not any('保级退战' in m for m in n_st['logs']), n_st['logs']
        ok('个人突破正常攻破与 3/6/9 胜阶段达摩防重计次校验')

        # 4. 场剩 1 个未突破：退 4 次（含第 1 次失败页重试防重计次 + 有/无确认弹窗兼容）后第 5 场正式攻破
        ret4_seq = [
            one_left_board,                               # 0: 仅剩 1 个未破
            gr_frames['screenshot_20261211_012309.png'],  # 1: 进攻弹窗
            # 第 1 次退战（带「是否再次挑战？」弹窗）
            gr_frames['screenshot_20261211_012612.png'],  # 2: 战斗 #1
            gr_frames['screenshot_20261211_012614.png'],  # 3: 确认退出战斗吗？
            gr_frames['screenshot_20261211_012619.png'],  # 4: 失败页 #1（模拟首击未生效重试）
            gr_frames['screenshot_20261211_012625.png'],  # 5: 是否再次挑战？
            # 第 2 次退战（今日不再提示已勾选，点再次挑战直接进战斗）
            gr_frames['screenshot_20261211_012612.png'],  # 6: 战斗 #2
            gr_frames['screenshot_20261211_012631.png'],  # 7: 确认退出
            gr_frames['screenshot_20261211_012636.png'],  # 8: 失败页 #2
            # 第 3 次退战
            gr_frames['screenshot_20261211_012612.png'],  # 9: 战斗 #3
            gr_frames['screenshot_20261211_012639.png'],  # 10: 确认退出
            gr_frames['screenshot_20261211_012645.png'],  # 11: 失败页 #3
            # 第 4 次退战
            gr_frames['screenshot_20261211_012612.png'],  # 12: 战斗 #4
            gr_frames['screenshot_20261211_012649.png'],  # 13: 确认退出
            gr_frames['screenshot_20261211_012619.png'],  # 14: 失败页 #4 -> 点再次挑战正式攻破
            # 第 5 场正式攻破（绝不点退出）
            gr_frames['screenshot_20261211_012612.png'],  # 15: 战斗 #5
            gr_frames['screenshot_20261211_012259.png'],  # 16: 胜利达摩
            gr_frames['screenshot_20261211_012214.png'],  # 17: 刷新后回到九宫格（达上限停机）
        ]
        r4_st = {'idx': 0, 'ret_taps': [], 'cavs': [], 'alarms': [], 'logs': [],
                 'miss_once': False, 'final_polls': 0}
        w_gr4 = Worker(0)
        w_gr4.cishu_max = 1
        w_gr4.grtp_retreat_count = 4
        w_gr4.isRunning = True
        w_gr4.imgs = gr_imgs
        w_gr4.message_output = lambda m: r4_st['logs'].append(m)
        w_gr4.sleep_fast = lambda t=0: not w_gr4.isRunning

        def _gr4_scr(tid):
            if r4_st['idx'] == 15:
                r4_st['final_polls'] += 1
                if r4_st['final_polls'] >= 3:
                    r4_st['idx'] = 16
            return ret4_seq[r4_st['idx']].copy()

        def _gr4_touch(pos, tid):
            idx = r4_st['idx']
            if idx in (2, 6, 9, 12, 15):
                r4_st['ret_taps'].append((idx, list(pos)))
            if idx in (0, 1, 2, 6, 9, 12):
                r4_st['idx'] += 1

        def _gr4_cav(pos, tid, ref, **k):
            idx = r4_st['idx']
            r4_st['cavs'].append((idx, list(pos)))
            if idx == 4 and not r4_st['miss_once']:
                r4_st['miss_once'] = True
                return False  # 模拟第 1 次失败页首击「再次挑战」未生效
            if idx < len(ret4_seq) - 1:
                r4_st['idx'] += 1
            action._last_verify_frame[tid] = ret4_seq[r4_st['idx']].copy()
            return True

        sv_gr4 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot = _gr4_scr
        action.touch = _gr4_touch
        action.click_and_verify = _gr4_cav
        action.alarm = lambda n=1: r4_st['alarms'].append(n)
        try:
            w_gr4.grtpfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_gr4
        assert [i for i, _ in r4_st['ret_taps']] == [2, 6, 9, 12], f'应精确退战 4 次且第5场不退: {r4_st["ret_taps"]}'
        assert any('已退满 4/4 次，点击「再次挑战」正式攻破' in m for m in r4_st['logs']), r4_st['logs']
        assert any('个人突破胜利：1/1' in m for m in r4_st['logs']), r4_st['logs']
        assert r4_st['alarms'] == [2], r4_st
        ok('个人突破末个结界退 4 次再攻破（含首击重试去重与无弹窗兼容）全链路回放校验')

        # 5. 自定义退战次数边界：retreat_count=0 直接攻破 + retreat_count=2 第3场真实战败不死循环
        # 5a. retreat_count = 0
        z0_seq = [
            one_left_board,
            gr_frames['screenshot_20261211_012309.png'],
            gr_frames['screenshot_20261211_012612.png'],
            gr_frames['screenshot_20261211_012259.png'],
            gr_frames['screenshot_20261211_012214.png'],
        ]
        z0_st = {'idx': 0, 'battle_taps': 0, 'polls': 0, 'logs': [], 'alarms': []}
        w_gr0 = Worker(0)
        w_gr0.cishu_max = 1
        w_gr0.grtp_retreat_count = 0
        w_gr0.isRunning = True
        w_gr0.imgs = gr_imgs
        w_gr0.message_output = lambda m: z0_st['logs'].append(m)
        w_gr0.sleep_fast = lambda t=0: not w_gr0.isRunning

        def _gr0_scr(tid):
            if z0_st['idx'] == 2:
                z0_st['polls'] += 1
                if z0_st['polls'] >= 2:
                    z0_st['idx'] = 3
            return z0_seq[z0_st['idx']].copy()

        def _gr0_touch(pos, tid):
            if z0_st['idx'] == 2:
                z0_st['battle_taps'] += 1
            if z0_st['idx'] in (0, 1):
                z0_st['idx'] += 1

        def _gr0_cav(pos, tid, ref, **k):
            if z0_st['idx'] < len(z0_seq) - 1:
                z0_st['idx'] += 1
            action._last_verify_frame[tid] = z0_seq[z0_st['idx']].copy()
            return True

        sv_gr0 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot = _gr0_scr
        action.touch = _gr0_touch
        action.click_and_verify = _gr0_cav
        action.alarm = lambda n=1: z0_st['alarms'].append(n)
        try:
            w_gr0.grtpfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_gr0
        assert z0_st['battle_taps'] == 0 and any('直接攻破' in m for m in z0_st['logs']), z0_st
        assert any('个人突破胜利：1/1' in m for m in z0_st['logs']), z0_st['logs']

        # 5b. retreat_count = 2 后第 3 场真实战败：应点击底部空白退出并停机，绝不死循环重打
        r2_seq = [
            one_left_board,
            gr_frames['screenshot_20261211_012309.png'],
            gr_frames['screenshot_20261211_012612.png'],  # 退 #1
            gr_frames['screenshot_20261211_012614.png'],
            gr_frames['screenshot_20261211_012619.png'],
            gr_frames['screenshot_20261211_012612.png'],  # 退 #2
            gr_frames['screenshot_20261211_012631.png'],
            gr_frames['screenshot_20261211_012636.png'],
            gr_frames['screenshot_20261211_012612.png'],  # 正式攻破 #3（真实战败）
            gr_frames['screenshot_20261211_012645.png'],  # 真实战败页 -> 点底部空白(568, 608)
            one_left_board,                               # 回到九宫格 -> 末格已标记战败，报警停机
        ]
        r2_st = {'idx': 0, 'cavs': [], 'polls': 0, 'alarms': [], 'logs': []}
        w_gr2 = Worker(0)
        w_gr2.cishu_max = 10
        w_gr2.grtp_retreat_count = 2
        w_gr2.isRunning = True
        w_gr2.imgs = gr_imgs
        w_gr2.message_output = lambda m: r2_st['logs'].append(m)
        w_gr2.sleep_fast = lambda t=0: not w_gr2.isRunning

        def _gr2_scr(tid):
            if r2_st['idx'] == 8:
                r2_st['polls'] += 1
                if r2_st['polls'] >= 2:
                    r2_st['idx'] = 9
            return r2_seq[r2_st['idx']].copy()

        def _gr2_touch(pos, tid):
            if r2_st['idx'] in (0, 1, 2, 5):
                r2_st['idx'] += 1

        def _gr2_cav(pos, tid, ref, **k):
            r2_st['cavs'].append((r2_st['idx'], list(pos)))
            if r2_st['idx'] < len(r2_seq) - 1:
                r2_st['idx'] += 1
            action._last_verify_frame[tid] = r2_seq[r2_st['idx']].copy()
            return True

        sv_gr2 = (action.screenshot, action.touch, action.click_and_verify, action.alarm, action.save_diag)
        action.screenshot = _gr2_scr
        action.touch = _gr2_touch
        action.click_and_verify = _gr2_cav
        action.alarm = lambda n=1: r2_st['alarms'].append(n)
        action.save_diag = lambda *a, **k: 'mock_diag.png'
        try:
            w_gr2.grtpfunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm, action.save_diag = sv_gr2
        exit_clicks = [pos for idx, pos in r2_st['cavs'] if idx == 9]
        assert len(exit_clicks) == 1 and exit_clicks[0][1] >= 595, f'真实战败应点底部空白退出: {r2_st["cavs"]}'
        assert r2_st['alarms'] == [2] and any('攻破失败，现场图已保存' in m for m in r2_st['logs']), r2_st['logs']

        # 5c. 0/30 零突破券立即报警停机
        zt_st = {'alarms': [], 'logs': [], 'touches': []}
        w_grz = Worker(0)
        w_grz.cishu_max = 30
        w_grz.isRunning = True
        w_grz.imgs = gr_imgs
        w_grz.message_output = lambda m: zt_st['logs'].append(m)
        w_grz.sleep_fast = lambda t=0: not w_grz.isRunning
        sv_grz = (action.screenshot, action.touch, action.alarm)
        action.screenshot = lambda tid: zero_tkt_board.copy()
        action.touch = lambda pos, tid: zt_st['touches'].append(list(pos))
        action.alarm = lambda n=1: zt_st['alarms'].append(n)
        try:
            w_grz.grtpfunc()
        finally:
            action.screenshot, action.touch, action.alarm = sv_grz
        assert not zt_st['touches'] and zt_st['alarms'] == [2], zt_st
        assert any('个人突破券已耗尽（0/30' in m for m in zt_st['logs']), zt_st['logs']
        ok('个人突破 0 退次直打、自定义 2 退次真实战败防死循环与 0/30 零票停机校验')

    # ---- 仅模拟器 ADB 模式 & 端口解析/去重/排序校验 ----
    for removed_attr in ('use_desktop', 'adb_enable', 'monitor', 'sct_instance', 'scalar', 'scaling_factor'):
        assert not hasattr(action, removed_attr), f'桌面版残留属性未清理: {removed_attr}'
    assert action.device_port('emulator-5554') == 5554
    assert action.device_port('127.0.0.1:16384') == 16384
    assert action.device_port('usb-abc') is None
    sv_titles = dict(action._device_titles)
    sv_sub_ld = action.subprocess.run
    sv_adb_ld, sv_ldc = action.adb_path, action.LDCONSOLE_PATH
    try:
        action._device_titles.clear()
        action._device_titles['emulator-5554'] = '1'
        assert action.device_short_name('emulator-5554') == '1'
        assert action.device_short_name('emulator-5556') == '雷电2'
        assert action.device_short_name('127.0.0.1:16384') == 'MuMu1'
        assert action.device_short_name('127.0.0.1:16416') == 'MuMu2'
        action._device_titles['127.0.0.1:16384'] = '大号'
        assert action.device_short_name('127.0.0.1:16384') == '大号'
        action.adb_path = 'adb'
        action.LDCONSOLE_PATH = None
        class _DevOut:
            stdout = (
                b'List of devices attached\r\n'
                b'emulator-5564\tdevice\r\n'
                b'127.0.0.1:5555\tdevice\r\n'
                b'emulator-5554\tdevice\r\n'
                b'emulator-5568\toffline\r\n'
                b'emulator-5570\tunauthorized\r\n'
                b'127.0.0.1:16384\tdevice\r\n'
            )
        action.subprocess.run = lambda *a, **k: _DevOut()
        devs_parsed = action.list_devices(log=lambda _: None)
        assert devs_parsed == ['emulator-5554', 'emulator-5564', '127.0.0.1:16384'], devs_parsed

        # MuMu 12 兼容别名去重：16640..16864 同时出现 emulator-5570..5584 与 7555 时，去重仅留 8 个原生端口且不误标为雷电
        sv_is_mumu = action.ADB_IS_MUMU
        try:
            action.ADB_IS_MUMU = True
            class _MuMu12Out:
                stdout = (
                    b'List of devices attached\r\n'
                    b'127.0.0.1:7555\tdevice\r\n'
                    b'127.0.0.1:16640\tdevice\r\n'
                    b'127.0.0.1:16672\tdevice\r\n'
                    b'emulator-5570\tdevice\r\n'
                    b'emulator-5572\tdevice\r\n'
                )
            action.subprocess.run = lambda *a, **k: _MuMu12Out()
            mumu_devs = action.list_devices(log=lambda _: None)
            assert mumu_devs == ['127.0.0.1:16640', '127.0.0.1:16672'], mumu_devs
            assert action.device_short_name('emulator-5570') == 'MuMu9'
        finally:
            action.ADB_IS_MUMU = sv_is_mumu
    finally:
        action._device_titles.clear()
        action._device_titles.update(sv_titles)
        action.subprocess.run = sv_sub_ld
        action.adb_path, action.LDCONSOLE_PATH = sv_adb_ld, sv_ldc
    sv_dev_none = action.devices_tab[:]
    try:
        action.devices_tab = [None]
        assert orig_screenshot(0) is None, '未连接模拟器时 screenshot 应返回 None'
        orig_touch((100, 100), 0)
        action.swipe((100, 100), 0, 50)
    finally:
        action.devices_tab = sv_dev_none
    ok('纯模拟器 ADB 模式与端口去重/排序/窗口名校验')

    # ---- 探索困28单刷（37 张原图全量路由 + 双位置突破券 OCR + 完整闭环 + 满票自动清个人突破联动） ----
    k28_dir = os.path.join(ROOT, 'yys', 'k28')
    gr_dir_k28 = os.path.join(ROOT, 'yys', 'grtp')
    if os.path.isdir(k28_dir):
        k28_imgs = action.load_imgs('yys')
        k28_files = sorted(fn for fn in os.listdir(k28_dir) if fn.endswith('.png'))
        assert len(k28_files) == 37, f'k28 截图数变化: {len(k28_files)}'
        k28_frames = [
            cv2.cvtColor(cv2.imread(os.path.join(k28_dir, fn)), cv2.COLOR_BGR2RGB)
            for fn in k28_files
        ]

        # 1. 37 张原图全量首个命中路由校验
        k28_wants = [(n, k28_imgs[n]) for n in Worker.K28_MAIN_TARGETS if n in k28_imgs]
        expected_k28 = {
            0: 'k28_tingyuan_tansuo',
            1: 'k28_chapter28',
            2: 'k28_tansuo_btn',
            3: 'k28_monster',
            4: 'lt_reward',
            5: 'k28_monster',
            6: 'lt_win',
            7: 'lt_reward',
            8: 'k28_monster',
            9: 'k28_monster',
            10: 'lt_win',
            11: 'k28_boss',          # BOSS 与小怪同屏时必须优先命中 BOSS
            12: 'lt_win',
            13: 'lt_reward',
            14: 'k28_chest',
            15: 'pz_reward_popup',   # 暗色遮罩下必须优先命中获得奖励而非底层地图
            16: 'pz_reward_popup',
            17: 'k28_chapter28',
            18: 'k28_tansuo_btn',
            19: 'k28_monster',
            20: 'k28_monster',
            21: 'k28_monster',
            22: 'k28_monster',
            23: 'k28_boss',          # BOSS 与 4 只小怪同屏仍优先 BOSS
            24: 'k28_tansuo_btn',
            25: 'k28_monster',
            26: 'k28_map_anchor',    # 走廊右尽头无怪 → 触发双向巡逻
            27: 'k28_monster',
            28: 'k28_boss_banner',   # 首领出现横幅 → 短等不乱走
            29: 'k28_boss',
            30: 'k28_chest',
            31: 'pz_reward_popup',
            32: 'k28_chest',
            33: 'pz_reward_popup',
            34: 'k28_chest',
            35: 'k28_chapter28',     # 侧栏滑入偏移态仍准确命中第二十八章
            36: 'k28_tansuo_btn',
        }
        for idx, exp in expected_k28.items():
            hit = action.locate_ordered(k28_frames[idx], k28_wants, multiscale=False)
            assert hit is not None and hit[0] == exp, (
                f'k28 帧 {idx} ({k28_files[idx]}) 期望 {exp}，实际 {hit[0] if hit else None}'
            )
        ok('困28 37 张原生实战截图全量优先级路由校验')

        # 2. 困难判定、暗色遮罩亮度、大地图/详情页双位置突破券 OCR（含合成 30/30）
        for idx in (2, 18, 24, 36):
            assert Worker._k28_is_kunnan_selected(k28_frames[idx]) is True, f'帧{idx}应为困难选中'
        non_kn = k28_frames[2].copy()
        non_kn[275:315, 20:130] = non_kn[200:240, 20:130]  # 复制未选中的「普通」样式覆盖「困难」
        assert Worker._k28_is_kunnan_selected(non_kn) is False, '未选中困难应返回 False'

        assert Worker._k28_map_brightness(k28_frames[26]) > 95.0
        assert Worker._k28_map_brightness(k28_frames[15]) < 35.0

        assert Worker._read_grtp_tickets(k28_frames[1], k28_imgs, roi=Worker.K28_WORLD_TICKET_ROI) == 2
        assert Worker._read_grtp_tickets(k28_frames[17], k28_imgs, roi=Worker.K28_WORLD_TICKET_ROI) == 3
        assert Worker._read_grtp_tickets(k28_frames[35], k28_imgs, roi=Worker.K28_WORLD_TICKET_ROI) == 5
        assert Worker._read_grtp_tickets(k28_frames[2], k28_imgs, roi=Worker.K28_DETAIL_TICKET_ROI) == 2
        assert Worker._read_grtp_tickets(k28_frames[18], k28_imgs, roi=Worker.K28_DETAIL_TICKET_ROI) == 3
        assert Worker._read_grtp_tickets(k28_frames[36], k28_imgs, roi=Worker.K28_DETAIL_TICKET_ROI) == 5

        world_30 = k28_frames[17].copy()
        world_30[18:36, 665:689] = world_30[18:36, 699:723]
        assert Worker._read_grtp_tickets(world_30, k28_imgs, roi=Worker.K28_WORLD_TICKET_ROI) == 30

        detail_30 = k28_frames[18].copy()
        detail_30[16:34, 822:846] = detail_30[16:34, 856:880]
        assert Worker._read_grtp_tickets(detail_30, k28_imgs, roi=Worker.K28_DETAIL_TICKET_ROI) == 30
        ok('困28 困难红度校验、遮罩亮度守卫与大地图/详情页双位置突破券 OCR（含 30/30）')

        # 3. 困28完整单轮回放（庭院 → 大地图 → 非困难切困难 → 探索count=1 → 小怪进战+结算 → 右尽头撞墙折返向左 → 首领出现等待 → BOSS优先 → 双宝箱+获得奖励 → 退回大地图达上限停机）
        seq_frames = [
            k28_frames[0],   # 0: 庭院探索灯笼
            k28_frames[1],   # 1: 探索大地图（2/30）→ 点第二十八章
            non_kn,          # 2: 详情页未选困难 → 自动切困难
            k28_frames[2],   # 3: 详情页困难已选 → 点探索（count=1）
            k28_frames[3],   # 4: 副本小怪 → 进战
            k28_frames[6],   # 5: 胜利 → 点空白
            k28_frames[7],   # 6: 达摩奖励 → 点空白回 main
            k28_frames[26],  # 7: 走廊右尽头无怪（第1次向右：低帧差暂不掉头，继续向右确认）
            k28_frames[26],  # 8: 走廊右尽头无怪（第2次向右确认撞墙→调头向左）
            k28_frames[26],  # 9: 向左回扫一步 → 切到帧 27
            k28_frames[27],  # 10: 发现左侧遗漏小怪 → 进战（同时自动重置主方向为向右）
            k28_frames[13],  # 11: 达摩奖励 → 回 main
            k28_frames[28],  # 12: 首领出现横幅 → 原地短等
            k28_frames[11],  # 13: 首领+小怪同屏 → 优先打 BOSS
            k28_frames[12],  # 14: 胜利
            k28_frames[13],  # 15: 达摩奖励 → 回 main
            k28_frames[30],  # 16: 场内宝箱 #1
            k28_frames[31],  # 17: 获得奖励弹窗 #1
            k28_frames[34],  # 18: 场内宝箱 #2
            k28_frames[33],  # 19: 获得奖励弹窗 #2
            k28_frames[17],  # 20: 退回大地图（count=1 == cishu_max=1 → 报警停机）
        ]
        k1_st = {'idx': 0, 'touches': [], 'cavs': [], 'alarms': [], 'logs': [], 'banner_seen': 0}

        def k1_shot(tid):
            i = min(k1_st['idx'], len(seq_frames) - 1)
            if i == 12:
                k1_st['banner_seen'] += 1
                if k1_st['banner_seen'] >= 2:
                    k1_st['idx'] = 13
                    i = 13
            return seq_frames[i].copy()

        def k1_touch(pos, tid):
            i = k1_st['idx']
            k1_st['touches'].append((i, list(pos)))
            if i == 7:
                k1_st['idx'] = 8   # 第 1 次撞墙不掉头，继续第 2 次向右确认
            elif i == 8:
                k1_st['idx'] = 9   # 第 2 次确认撞墙→调头向左
            elif i == 9:
                k1_st['idx'] = 10  # 向左回扫露出遗漏小怪（帧 27）

        def k1_cav(pos, tid, ref, roi=None, **kw):
            i = k1_st['idx']
            k1_st['cavs'].append((i, list(pos)))
            if i < len(seq_frames) - 1:
                k1_st['idx'] = i + 1
            return True

        w_k1 = Worker(0)
        w_k1.cishu_max = 1
        w_k1.k28_auto_grtp = True
        w_k1.isRunning = True
        w_k1.imgs = k28_imgs
        w_k1.message_output = lambda m: k1_st['logs'].append(m)
        w_k1.sleep_fast = lambda t=0: not w_k1.isRunning
        sv_k1 = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
        action.screenshot = k1_shot
        action.touch = k1_touch
        action.click_and_verify = k1_cav
        action.alarm = lambda n=1: k1_st['alarms'].append(n)
        try:
            w_k1.tansuofunc()
        finally:
            action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_k1

        assert k1_st['idx'] == 20, f'未完整走完单轮流程: idx={k1_st["idx"]}, logs={k1_st["logs"][-8:]}'
        assert k1_st['alarms'] == [2], k1_st['alarms']
        assert any('自动切换至「困难」' in m or '点击切换至「困难」' in m for m in k1_st['logs']), k1_st['logs']
        assert any('进入困28探索：第 1/1 轮' in m for m in k1_st['logs']), k1_st['logs']
        assert any('调头向左继续寻怪' in m for m in k1_st['logs']), k1_st['logs']
        assert any('发现首领面灵气，优先发起挑战' in m for m in k1_st['logs']), k1_st['logs']
        walk_right_1 = [p for idx, p in k1_st['touches'] if idx == 7]
        walk_right_2 = [p for idx, p in k1_st['touches'] if idx == 8]
        walk_left = [p for idx, p in k1_st['touches'] if idx == 9]
        assert walk_right_1 and walk_right_1[0][0] > 900, f'首次巡逻应靠右大步推进: {walk_right_1}'
        assert walk_right_2 and walk_right_2[0][0] > 900, f'单次低帧差不应误掉头，第2次仍应向右: {walk_right_2}'
        assert walk_left and 260 < walk_left[0][0] < 400, f'连续2次确认撞墙后才应向左回扫: {walk_left}'
        ok('困28完整单轮回放（庭院→切困难→打怪→撞墙折返→首领→双箱→达上限停机）')

        # 4. 突破券满 30/30 自动联动个人突破（k28_auto_grtp=True vs False 对比）
        if os.path.isdir(gr_dir_k28):
            gr_board_4 = cv2.cvtColor(
                cv2.imread(os.path.join(gr_dir_k28, 'screenshot_20261211_012214.png')),
                cv2.COLOR_BGR2RGB,
            )
            gr_jg = cv2.cvtColor(
                cv2.imread(os.path.join(gr_dir_k28, 'screenshot_20261211_012309.png')),
                cv2.COLOR_BGR2RGB,
            )
            gr_win = k28_frames[6]
            gr_rew = cv2.cvtColor(
                cv2.imread(os.path.join(gr_dir_k28, 'screenshot_20261211_012259.png')),
                cv2.COLOR_BGR2RGB,
            )
            # 合成个人突破 0/30 与大地图 0/30
            gr_board_0 = gr_board_4.copy()
            gr_board_0[16:36, 1020:1042] = gr_board_0[16:36, 1068:1090]
            assert Worker._read_grtp_tickets(gr_board_0, k28_imgs) == 0

            # 4a. k28_auto_grtp=True: 详情页 30/30 → 返回大地图 30/30 → 点结界突破 → 个人突破打1场至 0/30 → 点红X关闭返回大地图(2/30) → 进28章点探索(count=1) → 达上限停机
            link_frames = [
                detail_30,       # 0: 详情页检测到 30/30 → 点左上返回大地图
                world_30,        # 1: 大地图检测到 30/30 → 点底栏「结界突破」
                gr_board_4,      # 2: 进入个人突破九宫格（4/30）→ 点结界卡
                gr_jg,           # 3: 弹出进攻弹窗 → 点进攻
                gr_win,          # 4: 个人突破胜利
                gr_rew,          # 5: 个人突破达摩奖励
                gr_board_0,      # 6: 突破券归零 0/30 → _grtp_loop 返回 'zero_tickets' → 点红X关闭
                k28_frames[1],   # 7: 回到探索大地图（2/30）→ 点第二十八章
                k28_frames[2],   # 8: 进入第二十八章详情页 → 点探索（count=1）
                k28_frames[17],  # 9: 模拟刷完返回大地图 → count=1 == cishu_max=1 报警停机
            ]
            lk_st = {'idx': 0, 'touches': [], 'cavs': [], 'alarms': [], 'logs': []}

            def lk_shot(tid):
                return link_frames[min(lk_st['idx'], len(link_frames) - 1)].copy()

            def lk_touch(pos, tid):
                i = lk_st['idx']
                lk_st['touches'].append((i, list(pos)))
                if i == 2:
                    lk_st['idx'] = 3   # 点结界卡弹出进攻弹窗
                elif i == 3:
                    lk_st['idx'] = 4   # 点进攻进入战斗/胜利
                elif i == 6:
                    lk_st['idx'] = 7   # 点红X关闭结界突破返回大地图

            def lk_cav(pos, tid, ref, roi=None, **kw):
                i = lk_st['idx']
                lk_st['cavs'].append((i, list(pos)))
                if i < len(link_frames) - 1:
                    lk_st['idx'] = i + 1
                return True

            w_lk = Worker(0)
            w_lk.cishu_max = 1
            w_lk.k28_auto_grtp = True
            w_lk.grtp_retreat_count = 4
            w_lk.isRunning = True
            w_lk.imgs = k28_imgs
            w_lk.message_output = lambda m: lk_st['logs'].append(m)
            w_lk.sleep_fast = lambda t=0: not w_lk.isRunning
            sv_lk = (action.screenshot, action.touch, action.click_and_verify, action.alarm)
            action.screenshot = lk_shot
            action.touch = lk_touch
            action.click_and_verify = lk_cav
            action.alarm = lambda n=1: lk_st['alarms'].append(n)
            try:
                w_lk.tansuofunc()
            finally:
                action.screenshot, action.touch, action.click_and_verify, action.alarm = sv_lk

            assert lk_st['idx'] == 9, f'满票联动未完整闭环: idx={lk_st["idx"]}, logs={lk_st["logs"][-10:]}'
            assert lk_st['alarms'] == [2], f'联动清完后不应中途报警，仅在最终达上限报警1次: {lk_st["alarms"]}'
            assert any('详情页检测到突破券已满（30/30）' in m for m in lk_st['logs']), lk_st['logs']
            assert any('探索大地图检测到突破券已满（30/30）' in m for m in lk_st['logs']), lk_st['logs']
            assert any('个人突破联动启动' in m for m in lk_st['logs']), lk_st['logs']
            assert any('个人突破券已清完（0/30），关闭结界突破返回继续刷困28' in m for m in lk_st['logs']), lk_st['logs']
            assert any('进入困28探索：第 1/1 轮' in m for m in lk_st['logs']), lk_st['logs']
            close_x_clicks = [p for idx, p in lk_st['touches'] if idx == 6]
            assert close_x_clicks and abs(close_x_clicks[0][0] - 1072) <= 25 and abs(close_x_clicks[0][1] - 118) <= 25, close_x_clicks
            ok('困28满票 30/30 自动清个人突破→红X关闭返回→续刷困28端到端闭环校验')

            # 4b. k28_auto_grtp=False: 同样在 30/30 下应直接忽略突破，继续进第二十八章刷困28
            off_frames = [world_30, detail_30, k28_frames[17]]
            off_st = {'idx': 0, 'cavs': [], 'alarms': [], 'logs': []}

            def off_shot(tid):
                return off_frames[min(off_st['idx'], len(off_frames) - 1)].copy()

            def off_cav(pos, tid, ref, roi=None, **kw):
                i = off_st['idx']
                off_st['cavs'].append((i, list(pos)))
                if i < len(off_frames) - 1:
                    off_st['idx'] = i + 1
                return True

            w_off = Worker(0)
            w_off.cishu_max = 1
            w_off.k28_auto_grtp = False
            w_off.isRunning = True
            w_off.imgs = k28_imgs
            w_off.message_output = lambda m: off_st['logs'].append(m)
            w_off.sleep_fast = lambda t=0: not w_off.isRunning
            sv_off = (action.screenshot, action.click_and_verify, action.alarm)
            action.screenshot = off_shot
            action.click_and_verify = off_cav
            action.alarm = lambda n=1: off_st['alarms'].append(n)
            try:
                w_off.tansuofunc()
            finally:
                action.screenshot, action.click_and_verify, action.alarm = sv_off

            assert off_st['idx'] == 2 and off_st['alarms'] == [2], off_st
            assert not any('结界突破' in m for m in off_st['logs']), off_st['logs']
            assert any('进入困28探索：第 1/1 轮' in m for m in off_st['logs']), off_st['logs']
            ok('困28关闭「满票清突破」开关后 30/30 直刷困28校验')

        # 5. 异常边界校验：大地图28章未露面自动上滑 + 误入他章详情页自动返回 + 3连败停机
        # 5a. 大地图28章被遮挡时自动上滑右侧列表
        world_no28 = k28_frames[1].copy()
        world_no28[395:445, 935:1110] = 30
        sw_st = {'swipes': [], 'logs': [], 'calls': 0}

        def sw_shot(tid):
            sw_st['calls'] += 1
            if sw_st['calls'] >= 3:
                return k28_frames[1].copy()
            return world_no28.copy()

        w_sw = Worker(0)
        w_sw.cishu_max = 1
        w_sw.k28_auto_grtp = False
        w_sw.isRunning = True
        w_sw.imgs = k28_imgs
        w_sw.message_output = lambda m: sw_st['logs'].append(m)
        w_sw.sleep_fast = lambda t=0: not w_sw.isRunning
        sv_sw = (action.screenshot, action.swipe, action.click_and_verify, action.alarm)
        action.screenshot = sw_shot
        action.swipe = lambda pos, tid, dy, duration=None: sw_st['swipes'].append((list(pos), dy))
        action.click_and_verify = lambda pos, tid, ref, **kw: setattr(w_sw, 'isRunning', False) or True
        action.alarm = lambda n=1: None
        try:
            w_sw.tansuofunc()
        finally:
            action.screenshot, action.swipe, action.click_and_verify, action.alarm = sv_sw
        assert sw_st['swipes'] and sw_st['swipes'][0][1] > 0, sw_st
        assert any('上滑寻找第二十八章' in m for m in sw_st['logs']), sw_st['logs']
        assert any('探索大地图点击：第二十八章' in m for m in sw_st['logs']), sw_st['logs']

        # 5b. 误入非第二十八章详情页自动点返回
        other_ch = k28_frames[2].copy()
        other_ch[5:55, 120:300] = 20
        oc_st = {'idx': 0, 'cavs': [], 'logs': []}

        def oc_shot(tid):
            return (other_ch if oc_st['idx'] == 0 else k28_frames[1]).copy()

        def oc_cav(pos, tid, ref, roi=None, **kw):
            oc_st['cavs'].append(list(pos))
            oc_st['idx'] = 1
            return True

        w_oc = Worker(0)
        w_oc.cishu_max = 1
        w_oc.k28_auto_grtp = False
        w_oc.isRunning = True
        w_oc.imgs = k28_imgs
        w_oc.message_output = lambda m: oc_st['logs'].append(m)
        w_oc.sleep_fast = lambda t=0: not w_oc.isRunning
        sv_oc = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot = oc_shot
        action.click_and_verify = lambda pos, tid, ref, **kw: (
            oc_cav(pos, tid, ref) if oc_st['idx'] == 0 else setattr(w_oc, 'isRunning', False) or True
        )
        action.alarm = lambda n=1: None
        try:
            w_oc.tansuofunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_oc
        assert oc_st['cavs'] and oc_st['cavs'][0][0] < 80 and oc_st['cavs'][0][1] < 80, oc_st
        assert any('非第二十八章，返回探索大地图重选' in m for m in oc_st['logs']), oc_st['logs']
        ok('困28大地图自动上滑寻章与误入他章自动返回校验')

        # 6. 未锁定「固定阵容」图标变更时 k28_map_anchor 仍稳定命中 + 点移动小怪未进战不误卡 battle
        unlocked_corridor = k28_frames[26].copy()
        unlocked_corridor[568:615, 768:814] = 45  # 覆盖左侧挂锁图标模拟未锁阵容态
        assert action.locate(unlocked_corridor, k28_imgs['k28_map_anchor'], 0, multiscale=False), (
            '未锁定「固定阵容」时 k28_map_anchor 仍应稳定识别'
        )
        miss_st = {'clicks': 0, 'logs': [], 'entered': False}

        def miss_shot(tid):
            if not miss_st['entered']:
                return k28_frames[3].copy()  # 始终停在走廊（模拟第 1 次点偏未进战）
            return k28_frames[6].copy()      # 第 2 次点中进入战斗胜利页

        def miss_cav(pos, tid, ref, roi=None, **kw):
            miss_st['clicks'] += 1
            if miss_st['clicks'] == 1:
                assert kw.get('retries') == 0, f'点移动小怪不应盲目重试旧坐标: {kw}'
                assert roi == (795, 555, 145, 75), f'点移动小怪应验证静态锚点区: {roi}'
                return False  # 第 1 次未进战
            if miss_st['clicks'] == 2:
                miss_st['entered'] = True
                return True   # 第 2 次进战
            w_miss.isRunning = False
            return True

        w_miss = Worker(0)
        w_miss.cishu_max = 1
        w_miss.k28_auto_grtp = False
        w_miss.isRunning = True
        w_miss.imgs = k28_imgs
        w_miss.message_output = lambda m: miss_st['logs'].append(m)
        w_miss.sleep_fast = lambda t=0: not w_miss.isRunning
        sv_miss = (action.screenshot, action.click_and_verify, action.alarm)
        action.screenshot = miss_shot
        action.click_and_verify = miss_cav
        action.alarm = lambda n=1: None
        try:
            w_miss.tansuofunc()
        finally:
            action.screenshot, action.click_and_verify, action.alarm = sv_miss
        assert miss_st['clicks'] >= 3, miss_st
        assert any('未进入战斗（目标可能移位），重新定位' in m for m in miss_st['logs']), miss_st['logs']
        ok('困28未锁阵容锚点识别与点怪未进战防卡死重定位校验')

    # ---- OOM 瞬时自愈与零拷贝 bytearray 抓帧缓冲校验 ----
    raw_ba = bytearray(np.array([4, 2, 1, 0], dtype=np.uint32).tobytes() + bytes([10, 20, 30, 255] * 8))
    parsed_ba = action._parse_raw_screencap(raw_ba, to_rgb=True)
    assert isinstance(parsed_ba, np.ndarray) and parsed_ba.shape == (2, 4, 3), parsed_ba
    oom_st = {'calls': 0, 'matched': 0, 'logs': []}

    class _OomWorker:
        thread_id = 0
        game_name = 'yys'
        isRunning = True
        imgs = {'btn': [np.full((12, 12, 3), 200, dtype=np.uint8), 0.8, 'btn', None]}
        def message_output(self, m): oom_st['logs'].append(m)
        def sleep_fast(self, t=0): return not self.isRunning

    w_oom = _OomWorker()
    fsm_oom = TaskFSM(w_oom)
    ok_frame = np.full((30, 30, 3), 200, dtype=np.uint8)
    ok_frame[0:5, 0:5] = 10

    def oom_shot(tid):
        oom_st['calls'] += 1
        if oom_st['calls'] == 1:
            raise MemoryError('simulated transient OOM')
        if oom_st['calls'] == 2:
            raise cv2.error('OpenCV(-4:Insufficient memory) Failed to allocate')
        return ok_frame

    def oom_match(f, name, pts, h, w, score):
        oom_st['matched'] += 1
        f.stop('OOM自愈后恢复正常')
        return True

    sv_oom = action.screenshot
    action.screenshot = oom_shot
    try:
        fsm_oom.add_state('s', targets=['btn'], on_match=oom_match, verify=False)
        fsm_oom.run('s', 5)
    finally:
        action.screenshot = sv_oom
    assert oom_st['matched'] == 1 and any('系统内存紧张' in m for m in oom_st['logs']), oom_st
    ok('FSM 瞬时 OOM 自动回收重试与 bytearray 抓帧解析校验')

    # ---- 连续失败熔断停止当前实例校验（连续截图失败 / 连续点击未生效 / 连续 OOM） ----
    # 1) 连续截图失败达上限自动停机
    sf_logs = []
    w_sf = _OomWorker()
    w_sf.message_output = lambda m: sf_logs.append(m)
    fsm_sf = TaskFSM(w_sf)
    fsm_sf.max_shot_fails = 3
    sv_sf = action.screenshot
    action.screenshot = lambda tid: None
    try:
        fsm_sf.add_state('s', targets=['btn'], verify=False)
        fsm_sf.run('s', 5)
    finally:
        action.screenshot = sv_sf
    assert any('连续截图失败 3 次' in m and '当前实例停止运行' in m for m in sf_logs), sf_logs

    # 2) 连续点击未生效达上限自动停机
    cf_logs = []
    w_cf = _OomWorker()
    w_cf.message_output = lambda m: cf_logs.append(m)
    fsm_cf = TaskFSM(w_cf)
    fsm_cf.max_click_fails = 3
    sv_cf = (action.screenshot, action.click_and_verify, action.save_diag)
    action.screenshot = lambda tid: ok_frame
    action.click_and_verify = lambda *a, **k: False
    action.save_diag = lambda *a, **k: 'mock_diag.png'
    try:
        fsm_cf.add_state('s', targets=['btn'], verify=True)
        fsm_cf.run('s', 5)
    finally:
        action.screenshot, action.click_and_verify, action.save_diag = sv_cf
    assert any('连续 3 次点击 btn 未生效' in m and '当前实例停止运行' in m for m in cf_logs), cf_logs

    # 3) 连续 OOM 达上限温和停机（不刷 traceback）
    om_logs = []
    w_om = _OomWorker()
    w_om.message_output = lambda m: om_logs.append(m)
    fsm_om = TaskFSM(w_om)
    fsm_om.max_oom_fails = 3
    sv_om = action.screenshot
    def always_oom(tid):
        raise MemoryError('persistent OOM')
    action.screenshot = always_oom
    try:
        fsm_om.add_state('s', targets=['btn'], verify=False)
        fsm_om.run('s', 5)
    finally:
        action.screenshot = sv_om
    assert any('系统内存持续不足（连续 3 次），当前实例停止运行' in m for m in om_logs), om_logs
    assert not any('Traceback' in m for m in om_logs), om_logs
    ok('连续截图/点击/OOM 失败熔断停止当前实例校验')

    # ============================================================
    # 新号自动主线剧情专项测试（基于 yys/xspng 全部 129 张真实截图）
    # ============================================================
    xs_dir = os.path.join(ROOT, 'yys', 'xspng')
    if os.path.isdir(xs_dir):
        xs_imgs = action.load_imgs('yys')
        xs_files = sorted(f for f in os.listdir(xs_dir) if f.endswith('.png'))
        assert len(xs_files) >= 129, len(xs_files)

        # 1. 菜单注册与 23 个 xs_* 模板加载校验
        w_xs = Worker(0)
        w_xs.imgs = xs_imgs
        xs_entry = next((f for f in w_xs.func if '新号自动主线剧情' in f['description']), None)
        assert xs_entry is not None and xs_entry['count_default'] == 'inf', w_xs.func
        xs_required_tpls = [
            'xs_close_personal', 'xs_cutscene_confirm', 'xs_cutscene_skip', 'xs_dialog_skip', 'xs_summon_ok',
            'xs_xiaobai_tip', 'xs_new_feature', 'xs_quest_done', 'xs_unlock_close', 'xs_churu_close',
            'xs_churu_back', 'xs_borrow_page', 'xs_deploy_all', 'xs_borrow_card', 'xs_deployed_sword',
            'xs_tingyuan_tansuo', 'xs_tansuo_btn', 'xs_explore_anchor',
            'xs_tut_basic_skill', 'xs_tut_select_enemy',
            'xs_summon_talisman', 'xs_summon_talisman2', 'xs_zhunbei',
            'xs_icon_fight', 'xs_icon_eye', 'xs_icon_question', 'xs_icon_dot',
            'xs_battle_manual', 'xs_battle_auto', 'xs_battle_x1',
            'xs_guide_fan', 'xs_guide_fan_battle',
        ]
        for tn in xs_required_tpls:
            assert tn in xs_imgs, f'缺少模板: {tn}'
        ok('新号主线剧情菜单注册与 23 个 xs_* 模板加载校验')

        # 2. 全量 129 帧决策分布校验（折扇 14/14、画符 2/2、抽卡确定 3/3、过场、战斗双轨）
        xs_frames = [
            cv2.cvtColor(
                cv2.imdecode(np.fromfile(os.path.join(xs_dir, fn), np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            for fn in xs_files
        ]
        fan_expected = {8, 13, 15, 16, 18, 22, 40, 43, 49, 54, 56, 57, 70, 114}
        locked_manual_idxs = {17, 19, 64, 65, 66, 67, 71, 72, 73, 93, 94, 95, 96}
        xs_decisions = {}
        for idx, rgb in enumerate(xs_frames[:131]):
            ctx = {'manual_try_ts': 0.0, 'x1_try_ts': 0.0, 'idle_no_match': 1, 'guhuoniao_deployed': True}
            if idx in locked_manual_idxs:
                ctx['manual_try_ts'] = 100.0
                ctx['x1_try_ts'] = 100.0
                now = 102.0
            else:
                now = 100.0
            xs_decisions[idx] = w_xs._decide_newbie_action(rgb, ctx, now=now)

        fan_hits = {i for i, d in xs_decisions.items() if d['kind'] in ('xs_guide_fan', 'xs_guide_fan_battle')}
        assert fan_hits == fan_expected, f'折扇命中集合不符: got={sorted(fan_hits)} exp={sorted(fan_expected)}'
        assert xs_decisions[45]['action'] == 'swipe' and xs_decisions[51]['action'] == 'swipe'
        for sidx in (47, 52, 55):
            assert xs_decisions[sidx]['kind'] == 'xs_summon_ok' and xs_decisions[sidx]['pos'][0] < 520, xs_decisions[sidx]
        for cidx in (24, 86, 108):
            assert xs_decisions[cidx]['kind'] == 'xs_cutscene_skip', (cidx, xs_decisions[cidx])
        for cidx in (25, 87, 109):
            assert xs_decisions[cidx]['kind'] == 'xs_cutscene_confirm', (cidx, xs_decisions[cidx])
        assert xs_decisions[11]['kind'] == 'xs_tut_basic_skill' and xs_decisions[11]['pos'] == (908, 588)
        assert xs_decisions[12]['kind'] == 'xs_tut_select_enemy' and xs_decisions[12]['pos'] == (695, 185)
        assert xs_decisions[115]['kind'] == 'xs_churu_close'
        assert xs_decisions[116]['kind'] == 'xs_churu_back' and xs_decisions[116]['pos'] == (38, 36)
        assert xs_decisions[122]['kind'] == 'xs_zhunbei'
        assert xs_decisions[123]['kind'] == 'xs_battle_manual' and xs_decisions[124]['kind'] == 'xs_battle_manual'
        assert xs_decisions[125]['kind'] == 'xs_battle_x1'
        assert xs_decisions[126]['action'] == 'wait' and xs_decisions[126]['kind'] == 'xs_battle_auto'
        assert xs_decisions[127]['kind'] == 'lt_reward'
        if len(xs_frames) >= 131:
            assert xs_decisions[129]['kind'] == 'xs_close_personal', xs_decisions[129]
            assert xs_decisions[130]['kind'] == 'xs_new_feature', xs_decisions[130]
        for midx in (19, 71, 72, 73, 93, 94, 95, 96):
            assert xs_decisions[midx]['kind'] == 'xs_manual_attack', (midx, xs_decisions[midx])
        for didx in (17, 64, 65, 66, 67):
            assert xs_decisions[didx]['kind'] == 'xs_tut_dark_tip', (didx, xs_decisions[didx])
        ok('新号主线剧情 129 张真实截图全量决策分布校验（折扇14/14+画符+战斗双轨）')

        # 3. 端到端 FSM 流程回放（画符 -> 确定 -> 展开配置 -> 拖上姑获鸟 -> 准备 -> 切自动 -> 切2倍速 -> 结算计次停止）
        fn_map = {fn: fr for fn, fr in zip(xs_files, xs_frames)}
        seq_frames = [
            xs_frames[45],
            xs_frames[47],
            fn_map.get('screenshot_20261214_002644.png', xs_frames[122]),
            fn_map.get('screenshot_20261214_002648.png', xs_frames[122]),
            fn_map.get('screenshot_20261214_002652.png', xs_frames[122]),
            xs_frames[124],
            xs_frames[125],
            xs_frames[127],
        ]
        e2e_st = {'idx': 0, 'touches': [], 'swipes': [], 'logs': []}
        w_e2e = Worker(0)
        w_e2e.cishu_max = 1
        w_e2e.isRunning = True
        w_e2e.imgs = xs_imgs
        w_e2e.message_output = lambda m: e2e_st['logs'].append(m)
        w_e2e.sleep_fast = lambda t=0: not w_e2e.isRunning

        sv_e2e = (action.screenshot, action.touch, action.swipe_xy)
        def mock_xs_shot(tid):
            i = min(e2e_st['idx'], len(seq_frames) - 1)
            e2e_st['idx'] += 1
            return seq_frames[i].copy()
        action.screenshot = mock_xs_shot
        action.touch = lambda pos, tid: e2e_st['touches'].append(list(pos))
        action.swipe_xy = lambda p1, p2, tid, duration=None: e2e_st['swipes'].append((p1, p2, duration))
        try:
            w_e2e.aotoNewbiePlot_func()
        finally:
            action.screenshot, action.touch, action.swipe_xy = sv_e2e
        assert len(e2e_st['swipes']) == 2, e2e_st
        assert len(e2e_st['touches']) == 6, e2e_st
        assert any('已完成目标 1 场战斗' in m for m in e2e_st['logs']), e2e_st['logs']
        # 校验 7 级解锁红叉、借鸟折扇优先于返回、唤妖借处自动标记需上阵姑获鸟
        if 'screenshot_20261214_002526.png' in fn_map:
            d_ulk = w_xs._decide_newbie_action(fn_map['screenshot_20261214_002526.png'], {'idle_no_match': 0}, now=100.0)
            assert d_ulk['kind'] == 'xs_unlock_close', d_ulk
            d_fan3 = w_xs._decide_newbie_action(fn_map['screenshot_20261214_002545.png'], {'idle_no_match': 0}, now=100.0)
            assert d_fan3['kind'] == 'xs_guide_fan', d_fan3
            br_ctx = {'idle_no_match': 0, 'need_deploy_guhuoniao': False}
            d_br = w_xs._decide_newbie_action(fn_map['screenshot_20261214_002556.png'], br_ctx, now=100.0)
            assert d_br['kind'] == 'xs_churu_back' and br_ctx['need_deploy_guhuoniao'] is True, (d_br, br_ctx)
        # 校验主线等级受限 -> 庭院点探索 -> 大地图上滑选最新章 -> 详情页进本 -> 走廊打小怪/首领 -> 退回庭院
        if 'screenshot_20261214_003045.png' in fn_map:
            ex_ctx = {'idle_no_match': 0, 'world_scrolled': False, 'just_finished_explore': False}
            d_ty = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003045.png'], ex_ctx, now=100.0)
            assert d_ty['kind'] == 'xs_tingyuan_tansuo', d_ty
            d_w1 = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003054.png'], ex_ctx, now=100.0)
            assert d_w1['action'] == 'swipe' and d_w1['kind'] == 'xs_world_scroll_latest', d_w1
            d_w2 = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003101.png'], ex_ctx, now=100.0)
            assert d_w2['kind'] == 'xs_world_latest_ch' and 420 <= d_w2['pos'][1] <= 470, d_w2
            d_dt = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003106.png'], ex_ctx, now=100.0)
            assert d_dt['kind'] == 'xs_tansuo_btn', d_dt
            d_m = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003143.png'], ex_ctx, now=100.0)
            assert d_m['kind'] == 'xs_explore_monster', d_m
            d_b = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003229.png'], ex_ctx, now=100.0)
            assert d_b['kind'] == 'xs_explore_boss' and ex_ctx['just_finished_explore'] is True, (d_b, ex_ctx)
            d_dt2 = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003247.png'], ex_ctx, now=100.0)
            assert d_dt2['kind'] == 'xs_detail_back_world', d_dt2
            d_w3 = w_xs._decide_newbie_action(fn_map['screenshot_20261214_003054.png'], ex_ctx, now=100.0)
            assert d_w3['kind'] == 'xs_world_back_courtyard' and ex_ctx['just_finished_explore'] is False, (d_w3, ex_ctx)
        ok('新号主线剧情 FSM 端到端链路回放校验（画符->确定->7级借鸟上阵->准备->自动->2倍速->结算+探索升级闭环）')

        # 4. 暗夜低对比度屋檐误匹配过滤 + 左贴边(x<50)真气泡识别 + 同点连点屏蔽防卡死
        dot_tpl = xs_imgs['xs_icon_dot'][0]
        dh, dw = dot_tpl.shape[:2]
        synth = np.full((640, 1136, 3), 20, dtype=np.uint8)
        # 在 (444, 149) 贴一个暗淡低对比度版本（模拟暗夜屋檐误匹配）
        dim_dot = np.clip((dot_tpl.astype(np.float32) * 0.25 + 15), 0, 255).astype(np.uint8)
        synth[149 - dh // 2:149 - dh // 2 + dh, 444 - dw // 2:444 - dw // 2 + dw] = dim_dot
        # 仅暗淡屋檐时不应命中 xs_icon_dot
        d_dim = w_xs._decide_newbie_action(synth, {'manual_try_ts': 0.0, 'x1_try_ts': 0.0, 'idle_no_match': 1, 'bad_spots': []}, now=100.0)
        assert d_dim['kind'] != 'xs_icon_dot', d_dim
        # 在最左边缘 x=22 贴上真实高亮「…」气泡，应跳过暗屋檐直接命中左边缘
        synth[250 - dh // 2:250 - dh // 2 + dh, 22 - dw // 2:22 - dw // 2 + dw] = dot_tpl
        d_edge = w_xs._decide_newbie_action(synth, {'manual_try_ts': 0.0, 'x1_try_ts': 0.0, 'idle_no_match': 0, 'bad_spots': []}, now=100.0)
        assert d_edge['kind'] == 'xs_icon_dot' and d_edge['pos'][0] < 50, d_edge
        # 屏蔽该左边缘点位后，不再重复点击该点
        d_blk = w_xs._decide_newbie_action(
            synth,
            {'manual_try_ts': 0.0, 'x1_try_ts': 0.0, 'idle_no_match': 1,
             'bad_spots': [('xs_icon_dot', d_edge['pos'][0], d_edge['pos'][1], 120.0)]},
            now=100.0,
        )
        assert d_blk['kind'] != 'xs_icon_dot', d_blk
        # 最右边缘 x=1118..1136 仅露出左 18px 的半裁切「..」气泡应直接命中点击
        half_r = np.full((640, 1136, 3), 20, dtype=np.uint8)
        half_r[266:266 + dh, 1118:1136] = dot_tpl[:, :18]
        d_hr = w_xs._decide_newbie_action(half_r, {'manual_try_ts': 0.0, 'x1_try_ts': 0.0, 'idle_no_match': 0, 'bad_spots': []}, now=100.0)
        assert d_hr['kind'] == 'xs_icon_dot' and d_hr['pos'][0] >= 1118, d_hr
        ok('新号主线剧情暗夜屋檐低对比度过滤 + 贴边/半裁切气泡识别 + 同点屏蔽防卡死校验')

    print(f'\n全部 {len(PASS)} 项测试通过')


if __name__ == '__main__':
    main()
