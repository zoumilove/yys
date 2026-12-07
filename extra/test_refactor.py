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
    assert descs == ['0 屏幕截图并保存', '1 寮突', '2 御魂/御灵/活动爬塔', '3 探索单刷',
                     '4 契灵单刷', '5 新号自动主线剧情', '6 六道之门(净佛刹)'], descs
    got = []
    worker.finished.connect(lambda tid: got.append(tid))
    worker.run()  # index=None → 报错但 finished 仍发出
    assert got == [0], 'finished 信号未发出'
    ok('Worker 构造 / func 列表 / finished 信号防护')

    # 测试K：探索单刷主循环（地图点击+点击生效画面切换）
    tplG2 = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
    tplKB = rng.integers(0, 255, (50, 80, 3), dtype=np.uint8)
    frame_map = rng.integers(0, 255, (700, 1136, 3), dtype=np.uint8)
    frame_map[100:140, 100:140] = tplG2
    frame_map[300:350, 400:480] = tplKB
    frame_clicked = frame_map.copy()
    frame_clicked[300:350, 400:480] = rng.integers(0, 255, (50, 80, 3), dtype=np.uint8)

    wk = Worker(0)
    wk.cishu_max = 3
    wk.isRunning = True
    wk.imgs = {'guding': [tplG2, 0.95, 'guding', None], 'kb': [tplKB, 0.95, 'kb', None]}
    kmsgs = []
    wk.message_output = lambda m: kmsgs.append(m)

    kstate = {'frame': frame_map, 'cool': 0}

    def k_shot(tid):
        if kstate['frame'] is frame_clicked:
            kstate['cool'] += 1
            if kstate['cool'] > 4:  # 几帧后小怪重新出现
                kstate['frame'] = frame_map
        return kstate['frame'].copy()

    def k_touch(pos, tid):
        if kstate['frame'] is frame_map:
            kstate['frame'] = frame_clicked
            kstate['cool'] = 0

    action.screenshot = k_shot
    action.touch = k_touch
    threading.Timer(3, lambda: setattr(wk, 'isRunning', False)).start()
    wk._tansuo_loop(Worker.TansuoMode.SINGLE)
    kb_clicks = [m for m in kmsgs if m.startswith('点击kb')]
    assert kb_clicks, f'地图目标未被点击: {kmsgs[:10]}'
    assert not any('错误' in m for m in kmsgs), [m for m in kmsgs if '错误' in m]
    ok(f'探索主循环地图点击（kb ×{len(kb_clicks)}）')

    # 测试L：探索地图无目标时随机移动
    w2 = Worker(0)
    w2.cishu_max = float('inf')
    w2.isRunning = True
    frame_empty = rng.integers(0, 255, (700, 1136, 3), dtype=np.uint8)
    frame_empty[100:140, 100:140] = tplG2
    w2.imgs = {'guding': [tplG2, 0.95, 'guding', None], 'kb': [tplKB, 0.95, 'kb', None]}
    lmsgs = []
    w2.message_output = lambda m: lmsgs.append(m)
    action.screenshot = lambda tid: frame_empty.copy()
    threading.Timer(1.5, lambda: setattr(w2, 'isRunning', False)).start()
    w2._tansuo_loop(Worker.TansuoMode.SINGLE)
    moves = [m for m in lmsgs if m.startswith('移动至')]
    assert moves, f'随机移动未触发: {lmsgs[:10]}'
    ok(f'探索随机移动（{len(moves)} 次）')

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
                # 模拟真实 ADB 1136x640（native_no_multiscale 生效）下孔雀主题跨皮肤返回图标（0.85x）仍须命中
                saved_adb_q2 = list(action.adb_enable)
                action.adb_enable = [True]
                action._scale_cache.pop(('ld_battle_ret', (65, 75)), None)
                try:
                    peacock_marks = _run_mark_seq([
                        '10_鏖战之屿.png', '11_挑战.png', '24_battle_peacock', '24_battle_peacock', '12_点击最后一个选择.png',
                    ])
                finally:
                    action.adb_enable = saved_adb_q2
                assert len(peacock_marks) == 1 and 525 <= peacock_marks[0][0] <= 570, (
                    f'孔雀主题(ADB原生模式)鏖战未正确标中间小怪: {peacock_marks}')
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
        saved_adb_en, saved_dev = list(action.adb_enable), list(action.devices_tab)
        saved_adb_shot = action._adb_screenshot
        fb_cnt = {'n': 0}
        action.adb_enable = [True]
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
            action.adb_enable, action.devices_tab = saved_adb_en, saved_dev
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

        # 测试AC：白童子翻车像素检测（跨皮肤血条/暗色遮罩免疫/阵亡秒退）+ 重打重标 + 关底 Boss 绝不退战
        f25_path = os.path.join(ld_dir, '25_白童子.png')
        if os.path.isfile(f25_path):
            f25 = cv2.cvtColor(cv2.imdecode(np.fromfile(f25_path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            assert Worker._boss_hp_dropped(f22) is False, '22 满血应判 False'
            if '24_battle_peacock' in q_frames:
                assert Worker._boss_hp_dropped(q_frames['24_battle_peacock']) is False, '24 孔雀满血应判 False'
            assert Worker._boss_hp_dropped(f25) is True, '25 白童子掉血应判 True'
            assert Worker._boss_hp_dropped((f22.astype(np.float32) * 0.35).astype(np.uint8)) is None, '暗色遮罩满血不应误判掉血'
            assert Worker._boss_hp_dropped(np.full_like(f22, 255)) is None, '全白闪屏不应误判掉血'

            ac_frames = dict(q_frames)
            ac_frames['25_wipe'] = f25
            # AC1: 鏖战遇白童子阵亡 → 点左上角返回 → 重新挑战 → 重进战斗再次标中间小怪 → 胜利
            ac_seq = [
                '10_鏖战之屿.png', '11_挑战.png', '22_battle', '25_wipe',
                '21_重新挑战.png', '22_battle', '12_点击最后一个选择.png',
            ]
            w_ac = Worker(0)
            w_ac.cishu_max = 1
            w_ac.isRunning = True
            w_ac.imgs = ld_imgs
            w_ac.message_output = lambda m: None
            w_ac.sleep_fast = lambda t=0: not w_ac.isRunning
            ac_st = {'idx': 0, 'touches': []}

            def ac_shot(tid):
                cur = ac_seq[min(ac_st['idx'], len(ac_seq) - 1)]
                if cur in ('22_battle', '25_wipe'):
                    ac_st['idx'] += 1
                return ac_frames[cur].copy()

            def ac_cav(pos, tid, ref, **k):
                cur = ac_seq[min(ac_st['idx'], len(ac_seq) - 1)]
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
                f'翻车退战重标次数异常: ret={ret_taps}, mid={mid_taps}')

            # AC2: 关底 Boss 即使掉血且我方阵亡也绝不触发左上角退战
            ac_boss_seq = ['16_有幸运宝匣点击右下角离开.png', '17_点击挑战.png', '25_wipe', '25_wipe', '12_点击最后一个选择.png']
            w_acb = Worker(0)
            w_acb.cishu_max = 1
            w_acb.isRunning = True
            w_acb.imgs = ld_imgs
            w_acb.message_output = lambda m: None
            w_acb.sleep_fast = lambda t=0: not w_acb.isRunning
            acb_st = {'idx': 0, 'touches': []}

            def acb_shot(tid):
                cur = ac_boss_seq[min(acb_st['idx'], len(ac_boss_seq) - 1)]
                if cur == '25_wipe':
                    acb_st['idx'] += 1
                return ac_frames[cur].copy()

            def acb_cav(pos, tid, ref, **k):
                cur = ac_boss_seq[min(acb_st['idx'], len(ac_boss_seq) - 1)]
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
            assert len(acb_st['touches']) == 0, f'关底 Boss 不应触发退战或标怪: {acb_st["touches"]}'
            ok('白童子翻车检测（跨皮肤血条/阵亡秒退/重打重标）与关底 Boss 免疫校验')

            # 测试AD：纯掉血宽限计时（正常一波短掉血不误退 / 持续掉血超时退战 / 达重试上限防死循环）
            f25_alive = f25.copy()
            f25_alive[540:615, 580:1136] = 0  # 屏蔽“阵亡”印章，仅测纯血条掉血宽限逻辑
            assert not action.locate(f25_alive, ld_imgs['ld_ally_dead'], 0)
            assert Worker._boss_hp_dropped(f25_alive) is True
            ad_frames = dict(ac_frames)
            ad_frames['25_drop_only'] = f25_alive

            # AD1: 正常一波清场（掉血 1 帧 < 宽限时长 即胜利结束）绝不误退
            w_ad1 = Worker(0)
            w_ad1.cishu_max = 1
            w_ad1.isRunning = True
            w_ad1.imgs = ld_imgs
            w_ad1.LIUDAO_HP_DROP_RETREAT_SEC = 0.5
            w_ad1.message_output = lambda m: None
            w_ad1.sleep_fast = lambda t=0: not w_ad1.isRunning
            ad1_seq = ['10_鏖战之屿.png', '11_挑战.png', '22_battle', '25_drop_only', '12_点击最后一个选择.png']
            ad1_st = {'idx': 0, 'touches': []}

            def ad1_shot(tid):
                cur = ad1_seq[min(ad1_st['idx'], len(ad1_seq) - 1)]
                if cur in ('22_battle', '25_drop_only'):
                    ad1_st['idx'] += 1
                return ad_frames[cur].copy()

            def ad1_cav(pos, tid, ref, **k):
                cur = ad1_seq[min(ad1_st['idx'], len(ad1_seq) - 1)]
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if cur == '12_点击最后一个选择.png':
                    w_ad1.isRunning = False
                else:
                    ad1_st['idx'] += 1
                return True

            sv_ad1 = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot, action.click_and_verify = ad1_shot, ad1_cav
            action.touch = lambda pos, tid: ad1_st['touches'].append(list(pos))
            try:
                w_ad1.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_ad1
            assert not any(p[0] < 60 and p[1] < 60 for p in ad1_st['touches']), (
                f'正常一波短掉血不应误退: {ad1_st["touches"]}')

            # AD2: 持续掉血超宽限时长触发退战，且达到 MAX_RETREAT_RETRIES=2 后第 3 次不再退战防死循环
            w_ad2 = Worker(0)
            w_ad2.cishu_max = 1
            w_ad2.isRunning = True
            w_ad2.imgs = ld_imgs
            w_ad2.LIUDAO_HP_DROP_RETREAT_SEC = 0.05
            w_ad2.LIUDAO_MAX_RETREAT_RETRIES = 2
            w_ad2.message_output = lambda m: None
            w_ad2.sleep_fast = lambda t=0: not w_ad2.isRunning
            ad2_seq = [
                '10_鏖战之屿.png', '11_挑战.png',
                '22_battle', '25_drop_only', '25_drop_only_wait', '21_重新挑战.png',
                '22_battle', '25_drop_only', '25_drop_only_wait', '21_重新挑战.png',
                '22_battle', '25_drop_only', '25_drop_only_wait', '12_点击最后一个选择.png',
            ]
            ad2_st = {'idx': 0, 'touches': []}

            def ad2_shot(tid):
                cur = ad2_seq[min(ad2_st['idx'], len(ad2_seq) - 1)]
                if cur == '25_drop_only_wait':
                    time.sleep(0.07)
                    ad2_st['idx'] += 1
                    return ad_frames['25_drop_only'].copy()
                if cur in ('22_battle', '25_drop_only'):
                    ad2_st['idx'] += 1
                return ad_frames[cur].copy()

            def ad2_cav(pos, tid, ref, **k):
                cur = ad2_seq[min(ad2_st['idx'], len(ad2_seq) - 1)]
                action._last_verify_frame[tid] = np.zeros((640, 1136, 3), dtype=np.uint8)
                if cur == '12_点击最后一个选择.png':
                    w_ad2.isRunning = False
                else:
                    ad2_st['idx'] += 1
                return True

            sv_ad2 = (action.screenshot, action.click_and_verify, action.touch)
            action.screenshot, action.click_and_verify = ad2_shot, ad2_cav
            action.touch = lambda pos, tid: ad2_st['touches'].append(list(pos))
            try:
                w_ad2.liudaofunc()
            finally:
                action.screenshot, action.click_and_verify, action.touch = sv_ad2
            ad2_ret = [p for p in ad2_st['touches'] if p[0] < 60 and p[1] < 60]
            ad2_mid = [p for p in ad2_st['touches'] if 525 <= p[0] <= 570 and 215 <= p[1] <= 255]
            assert len(ad2_ret) == 2 and len(ad2_mid) == 3, (
                f'掉血宽限退战与上限控制异常: ret={ad2_ret}, mid={ad2_mid}')
            ok('纯掉血宽限计时（不误退正常一波 / 超时退战 / 连续上限防死循环）校验')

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

    print(f'\n全部 {len(PASS)} 项测试通过')


if __name__ == '__main__':
    main()
