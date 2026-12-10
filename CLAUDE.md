# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
本文档为 Claude Code 提供代码库操作指导。

## Project Overview / 项目概述

This is an automation script for the game **阴阳师 (Onmyoji/YYS)**. It uses image recognition (OpenCV template matching) to automate game tasks like dungeons, exploration, and events. Forked from lisai9093/YYS.
这是一个阴阳师游戏自动化脚本，通过图像识别（OpenCV 模板匹配）自动执行副本、探索等活动。

## Commands / 命令

### Running the Script / 运行脚本
- **Windows**: Double-click `start.bat` or run `python main.py`
  **Windows**: 双击 `start.bat` 或运行 `python main.py`
- **With game override**: `python main.py -game yys`
  **指定游戏**: `python main.py -game yys`

### Building Executable / 打包可执行文件
```batch
build.bat
```
Or manually / 手动: `pyinstaller yys_script.spec --clean`
Output / 输出: `dist/bigCat_v<version>.exe` (reads `version.json`, current `dist/bigCat_v1.0.exe`; bump version by +1 on each formal release)

### Dependencies / 依赖
```
pip install pyqt6 opencv-python numpy pyinstaller
```

## Architecture / 架构

```
main.py          # PyQt6 GUI - tabs, task threads, ADB detection in background threads
main.ui          # PyQt6 UI layout file (loaded via loadUi)
action.py        # Core automation layer (Qt-free) - screenshot, matching, verified click, diagnostics
yys/yys.py       # TaskFSM state machine framework + game tasks (dungeon, event, newbie plot, etc.)
yys/png/         # Template images for OpenCV matching (tiaozhan.png, jiangli.png, etc.)
yys/templates.json  # OPTIONAL per-template config: {"模板名": {"threshold": 0.93, "roi": [x,y,w,h]}}
config.ini       # Thread count, debug mode, game name
yys_script.spec  # PyInstaller build spec
```

### Core Flow / 核心流程
1. `main.py` loads game module dynamically (`importlib.import_module(game_name)`)
   `main.py` 通过动态导入加载游戏模块
2. Each tab runs a `Worker` instance in a separate QThread
   每个标签页在独立 QThread 中运行 Worker 实例
3. ADB detection/attach runs in `AdbDetectThread`/`AdbAttachThread` (background, non-blocking UI)
   ADB 检测/绑定在后台线程执行，不阻塞界面
4. Each task is a `TaskFSM` state machine: states = template lists + callbacks
   每个任务是一个 TaskFSM 状态机：状态 = 关注的模板集合 + 匹配回调
   - `on_match` - matched callback (goto/count/stop) / 匹配回调（跳转/计次/停止）
   - `on_frame` - per-frame hook (e.g. exploration map detection) / 每帧钩子（如探索地图判定）
   - `on_timeout` / `on_stuck` / `on_no_match` - recovery hooks / 恢复钩子
   - Built-in: verified click, counting, diagnostics / 内置：验证点击、计次、诊断
5. Worker uses `action.py` primitives:
   Worker 使用 `action.py` 底层接口：
   - `action.screenshot(thread_id)` - capture emulator screen via ADB, returns None when disconnected or on failure / ADB 模拟器截图
   - `action.locate(screen, template)` - find template via cv2.matchTemplate / 模板匹配
   - `action.locate_best(target, wants)` - highest-score match among templates / 多模板取最高分
   - `action.click_and_verify(pos, tid, ref, roi)` - click, then verify screen changed (frame diff); retries on failure / 点击后用帧差验证生效，失败重试
   - `action.touch(pos, thread_id)` - click via ADB swipe/tap / ADB 点击
   - `action.cheat(pos, w, h)` - humanized random offset / 拟人随机偏移

### Emulator Backend / 模拟器后端
- **ADB mode (emulator-only)**: Detects running emulator processes first (LDPlayer 14/9/4, MuMu 12, then registry & PATH) to avoid adb server version mismatches; filters strictly for `device` state, deduplicates `emulator-<even>` vs `127.0.0.1:<even+1>`, sorts by port number, and displays simplified emulator window names via `ldconsole.exe` / `MuMuManager.exe` instead of raw ports. Automatically connects running emulators on startup, and provides a manual device-chooser dialog with a Close button on "连接 ADB". Uses ADB Server Socket raw `screencap` (falls back to `adb exec-out screencap` / `-p` / `adb shell`) and `adb shell input swipe/tap`.
  **ADB 模拟器模式（纯模拟器）**: 优先匹配正在运行的模拟器进程所在目录的 `adb.exe`（雷电 14/9/4、MuMu 12，再查注册表与 PATH），避免多版本 adb 冲突；仅保留 `device` 状态并去重、按端口号升序排列，界面优先直接显示模拟器名称（不暴露原始端口号）。启动时自动按序连接在线模拟器，手动点击「连接 ADB」弹出带「关闭」按钮的设备选择框。优先直连 ADB Server Socket 原始帧截图，失败回退 `adb exec-out` / `adb shell`；点击与滑动通过 `input swipe/tap` 执行。

### Diagnostics / 诊断
When a task has no template match for `diag_timeout` seconds (per state), the FSM:
任务长时间无匹配（每状态 `diag_timeout` 秒）时状态机自动：
- saves the stuck screen to `logs/diag_<时间>_t<线程>_<游戏>_<状态>.png` (next to exe when packaged) / 保存卡住画面到 logs/（打包后在 exe 同目录）
- logs each template's best match score / 输出各模板最高匹配得分
Use the scores to tell template drift (0.8~0.94) from a fully different screen (<0.4) and tune `templates.json` accordingly.
用得分区分模板漂移（0.8~0.94，需重截图）和完全不同的画面（<0.4），并按需调整 templates.json。

### Game Image Templates / 游戏图像模板
Templates in `yys/png/` are matched with 0.95 threshold. Key templates:
`yys/png/` 下的模板以 0.95 阈值匹配。关键模板：
- `tiaozhan`, `tiaozhan2`, `tiaozhan3` - challenge buttons / 挑战按钮
- `jiangli`, `jiangli2` - rewards / 奖励结算
- `hd_tz` - **activity challenge** (must be re-captured each event) / **活动挑战**（每期活动需重新截图）
- `notili` - insufficient stamina / 体力不足
- `guding` - fixed position marker on exploration map / 探索地图固定位置标记

When a new event tower (爬塔) starts, recapture `hd_tz.png` by: run screenshot function → manually crop the challenge button → save to `yys/png/hd_tz.png`.
新活动爬塔开始时，更新 `hd_tz.png`：运行截图功能 → 手动裁剪挑战按钮区域 → 保存到 `yys/png/hd_tz.png`。

### Helper Scripts / 辅助脚本
- `check_mumu.py` - diagnose MuMu emulator ADB connectivity (checks installation paths, devices, ports)

### Game Variants / 游戏变体
The script supports multiple games via `config.ini` `game` setting or `-game` CLI flag:
- `yys` - 阴阳师 (default)
- `nsh` - another game variant (via `start_nsh.bat`)

### Game Settings / 游戏设置
Disable "战斗结算个性化" in-game to prevent stuck on completion screen.
关闭游戏内"战斗结算个性化"选项，避免卡在结算界面。

## Configuration / 配置

`config.ini`:
- `Nthread` - number of concurrent game tabs (default 8) / 并发标签页数量（默认 8）
- `debug` - enable debug mode / 开启调试模式
- `game` - game folder name (default `yys`) / 游戏文件夹名（默认 `yys`）

## Supported Tasks / 支持的任务

Each task is defined in `Worker.func` list with description and default count (order matters - UI uses index):
每个任务在 `Worker.func` 列表中定义，包含描述和默认次数（顺序即界面序号）：
0. Screen capture (debug) / 屏幕截图（调试）
1. 寮突 (guild battle) / 寮突（公会战）
2. 御魂/御灵/活动爬塔 (souls/dungeon/event tower) / 御魂/御灵/活动爬塔
3. 探索单刷 (exploration solo) / 探索单刷
4. 契灵单刷 (soul summoning solo) / 契灵单刷
5. 新号自动主线剧情 (auto newbie main story) / 新号自动主线剧情

Exploration driver/fighter (探索组队司机/打手) exists as `Worker._tansuo_loop(mode)` + `TANSUO_CONFIG` (FSM-based) but is not wired into `Worker.func`; add `{'description': ..., 'func_name': lambda: self._tansuo_loop(Worker.TansuoMode.DRIVER), 'count_default': 200}` entries to re-enable.
探索组队（司机/打手）已重构为 FSM（`_tansuo_loop` + `TANSUO_CONFIG`）但未接入功能列表；需要时在 `Worker.func` 中按上述格式添加条目即可。
