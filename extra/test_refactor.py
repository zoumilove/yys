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

    print(f'\n全部 {len(PASS)} 项测试通过')


if __name__ == '__main__':
    main()
