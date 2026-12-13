# -*- coding: utf-8 -*-
"""action.py - 核心自动化层
截图（ADB 模拟器后端）、模板匹配（灰度+多尺度+峰值提取）、拟人化点击、
点击有效性验证（帧差）、卡死诊断工具。本模块不依赖 Qt，可独立测试。

模板结构: want = [img(RGB ndarray), 阈值, 名称, roi(x,y,w,h)|None]
可选每模板配置: {game}/templates.json
    {"模板名": {"threshold": 0.93, "roi": [x, y, w, h]}}
"""
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

# ============================================================
# 路径工具
# ============================================================

def get_base_path():
    """资源基础路径（兼容 PyInstaller 打包后的 exe）"""
    if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def get_data_path():
    """可写数据路径：打包后 _MEIPASS 是只读临时目录，日志等写入 exe 所在目录"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return get_base_path()


# ============================================================
# 全局状态
# ============================================================
devices_tab = [None]          # 每个线程绑定的ADB设备序列号
adb_path = None
ADB_IS_MUMU = False           # 当前adb是否来自MuMu（决定是否做全量端口扫描兜底）
LDCONSOLE_PATH = None         # 雷电模拟器 ldconsole.exe 路径（用于读取多开窗口名称）
_device_titles = {}           # serial → 模拟器窗口名称（如雷电多开名 "1" / "zoumi"）
_imgs_cache = {}              # 游戏模板缓存 {game_name: {name: [img, thr, name, roi]}}
_scale_cache = {}             # (模板名, 目标尺寸) → 最佳缩放比例
_scale_retry_cd = {}          # 灰度区多尺度重试冷却时间
PRESS_DURATION = True         # True=swipe模拟按压时长，False=直接tap
PRESS_MS = (40, 100)          # swipe 按压时长范围（毫秒），真人轻点约 50~100ms
_raw_fail = {}                # serial → 原始帧截图连续失败次数（≥3 次后该设备回退 PNG）
_sock_fail = {}               # serial → ADB直连Socket连续失败次数（≥3 次后该设备回退 subprocess）
_gray_tpl_cache = {}          # id(模板RGB) → (模板RGB引用, 灰度模板)，避免每帧重复转灰度
_last_verify_frame = {}       # thread_id → click_and_verify 确认生效时的那帧画面（供 wait_gone 复用）
_screencap_sem = threading.Semaphore(3)  # 多开并发抓帧闸门：限制同时最多 3 路 screencap，抑制内存尖峰与 ADB/SurfaceFlinger 拥堵


def init_thread_variable(nthread):
    global devices_tab
    devices_tab = [None] * nthread


def _get_device(thread_id):
    """安全获取线程绑定的ADB设备序列号，未绑定或越界返回None"""
    if thread_id is not None and 0 <= thread_id < len(devices_tab):
        return devices_tab[thread_id]
    return None


# ============================================================
# ADB 检测与设备管理
# ============================================================

def _port_open(ip, port, timeout=0.3):
    """TCP连接测试，判断端口是否开放（本地回环上比adb connect快几个数量级）"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        result = s.connect_ex((ip, port))
        s.close()
        return result == 0
    except OSError:
        return False


def _find_mumu_adb_from_registry():
    """从注册表卸载信息查找MuMu安装目录下的adb.exe（处理自定义安装路径）"""
    try:
        import winreg
    except ImportError:
        return None
    uninstall_keys = [
        r'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall',
        r'SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall',
    ]
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for uninst in uninstall_keys:
            try:
                key = winreg.OpenKey(root, uninst)
            except OSError:
                continue
            try:
                n = winreg.QueryInfoKey(key)[0]
                for i in range(n):
                    try:
                        sub_name = winreg.EnumKey(key, i)
                    except OSError:
                        continue
                    try:
                        with winreg.OpenKey(key, sub_name) as sub:
                            disp = winreg.QueryValueEx(sub, 'DisplayName')[0]
                            if 'mumu' not in str(disp).lower():
                                continue
                            loc = winreg.QueryValueEx(sub, 'InstallLocation')[0]
                            if not loc:
                                continue
                            for rel in ('shell\\adb.exe', 'nx_main\\adb.exe'):
                                p = os.path.join(loc, rel)
                                if os.path.isfile(p):
                                    return p
                    except OSError:
                        continue
            finally:
                winreg.CloseKey(key)
    return None


def _find_running_process_paths(target_names):
    """Windows下查询正在运行的指定进程完整路径（Win32 API，无弹窗、无外部依赖）"""
    if sys.platform != 'win32':
        return {}
    import ctypes
    from ctypes import wintypes
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ('dwSize', wintypes.DWORD),
            ('cntUsage', wintypes.DWORD),
            ('th32ProcessID', wintypes.DWORD),
            ('th32DefaultHeapID', ctypes.POINTER(ctypes.c_ulong)),
            ('th32ModuleID', wintypes.DWORD),
            ('cntThreads', wintypes.DWORD),
            ('th32ParentProcessID', wintypes.DWORD),
            ('pcPriClassBase', ctypes.c_long),
            ('dwFlags', wintypes.DWORD),
            ('szExeFile', wintypes.WCHAR * 260),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    ]
    k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    wanted = {n.lower() for n in target_names}
    found = {}
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value:
        return found
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(pe)
        if not k32.Process32FirstW(snap, ctypes.byref(pe)):
            return found
        buf = ctypes.create_unicode_buffer(1024)
        while True:
            exe_lower = pe.szExeFile.lower()
            if exe_lower in wanted:
                h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pe.th32ProcessID)
                if h:
                    try:
                        size = wintypes.DWORD(len(buf))
                        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                            p = buf.value
                            lst = found.setdefault(exe_lower, [])
                            if p and p not in lst:
                                lst.append(p)
                    finally:
                        k32.CloseHandle(h)
            if not k32.Process32NextW(snap, ctypes.byref(pe)):
                break
    except Exception:
        pass
    finally:
        k32.CloseHandle(snap)
    return found


def _find_ld_adb_from_registry():
    """从注册表查找雷电模拟器安装目录下的adb.exe（兼容LDPlayer14/9/4及自定义盘符）"""
    try:
        import winreg
    except ImportError:
        return None
    # HKCU\Software\leidian\* 下的 InstallDir（按版本号降序优先新版本如 LDPlayer14 > LDPlayer9）
    candidates = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\leidian') as key:
            n = winreg.QueryInfoKey(key)[0]
            for i in range(n):
                try:
                    sub_name = winreg.EnumKey(key, i)
                    with winreg.OpenKey(key, sub_name) as sub:
                        loc = winreg.QueryValueEx(sub, 'InstallDir')[0]
                        if loc:
                            p = os.path.join(loc, 'adb.exe')
                            if os.path.isfile(p):
                                candidates.append((sub_name, p))
                except OSError:
                    continue
    except OSError:
        pass
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return None


def _set_ldconsole_for_adb(path):
    """若 adb.exe 同目录存在 ldconsole.exe，则记录供读取多开窗口名"""
    global LDCONSOLE_PATH
    if path and os.path.isfile(path):
        c = os.path.join(os.path.dirname(path), 'ldconsole.exe')
        LDCONSOLE_PATH = c if os.path.isfile(c) else None
    else:
        LDCONSOLE_PATH = None


def find_adb(log=print):
    """查找adb路径：运行中的模拟器进程 → 雷电已知路径/注册表 → MuMu已知路径/注册表 → 运行中的adb → PATH"""
    global adb_path, ADB_IS_MUMU, LDCONSOLE_PATH
    ADB_IS_MUMU = False
    LDCONSOLE_PATH = None
    if sys.platform != 'win32':
        adb_path = 'adb'
        return adb_path

    # 1. 优先匹配当前正在运行的模拟器进程所在目录，避免版本不一致导致杀掉模拟器内置 adb server
    running = _find_running_process_paths((
        'dnplayer.exe', 'dnconsole.exe',
        'MuMuPlayer.exe', 'MuMuNxMain.exe', 'NemuPlayer.exe',
        'adb.exe',
    ))
    for proc_name in ('dnplayer.exe', 'dnconsole.exe'):
        for exe_path in running.get(proc_name, ()):
            cand = os.path.join(os.path.dirname(exe_path), 'adb.exe')
            if os.path.isfile(cand):
                log(f'检测到运行中的雷电模拟器: {cand}')
                adb_path = cand
                ADB_IS_MUMU = False
                _set_ldconsole_for_adb(cand)
                return adb_path
    for proc_name in ('mumuplayer.exe', 'mumunxmain.exe', 'nemuplayer.exe'):
        for exe_path in running.get(proc_name, ()):
            d = os.path.dirname(exe_path)
            parent = os.path.dirname(d)
            for cand in (
                os.path.join(d, 'adb.exe'),
                os.path.join(parent, 'shell', 'adb.exe'),
                os.path.join(parent, 'nx_main', 'adb.exe'),
            ):
                if os.path.isfile(cand):
                    log(f'检测到运行中的MuMu模拟器: {cand}')
                    adb_path = cand
                    ADB_IS_MUMU = True
                    return adb_path

    # 2. 雷电已知路径 + 注册表（兼容 C/D/E 盘及 LDPlayer14/9/4）
    ld_paths = [
        f'{drv}:\\{sub}\\adb.exe'
        for drv in ('C', 'D', 'E')
        for sub in ('leidian\\LDPlayer14', 'leidian\\LDPlayer9', 'LDPlayer\\LDPlayer9', 'leidian\\LDPlayer4')
    ]
    ld_path = next((p for p in ld_paths if os.path.isfile(p)), None) or _find_ld_adb_from_registry()
    if ld_path:
        log(f'检测到雷电模拟器: {ld_path}')
        adb_path = ld_path
        ADB_IS_MUMU = False
        _set_ldconsole_for_adb(ld_path)
        return adb_path

    # 3. MuMu 已知路径 + 注册表
    mumu_paths = [
        "D:\\mumu\\MuMuPlayer\\nx_main\\adb.exe",
        "C:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\adb.exe",
        "D:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\adb.exe",
    ]
    mumu_path = next((p for p in mumu_paths if os.path.isfile(p)), None)
    if not mumu_path:
        mumu_path = _find_mumu_adb_from_registry()
        if mumu_path:
            log(f'从注册表找到MuMu ADB: {mumu_path}')
    if mumu_path:
        log(f'检测到MuMu模拟器: {mumu_path}')
        adb_path = mumu_path
        ADB_IS_MUMU = True
        return adb_path

    # 4. 已在运行的 adb.exe（确保与当前 adb server 同版本）
    for exe_path in running.get('adb.exe', ()):
        if os.path.isfile(exe_path):
            log(f'使用运行中的ADB: {exe_path}')
            adb_path = exe_path
            ADB_IS_MUMU = ('mumu' in exe_path.lower() or 'nemu' in exe_path.lower())
            _set_ldconsole_for_adb(exe_path)
            return adb_path

    # 5. PATH 兜底
    log('未找到ADB安装路径，尝试使用PATH启动ADB')
    found = shutil.which('adb')
    adb_path = found or 'adb'
    if found:
        log(f'从PATH找到ADB: {found}')
    return adb_path


def _netstat_candidates(ports):
    """从netstat输出提取处于 LISTENING 状态的候选端口，按端口去重保序"""
    try:
        ns = subprocess.run(['netstat', '-ano'], capture_output=True,
                            timeout=3, **_subprocess_kwargs())
        out_str = (ns.stdout or b'').decode('gbk', errors='replace')
    except Exception:
        return []
    candidates, seen = [], set()
    for line in out_str.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0].upper() != 'TCP':
            continue
        if parts[3].upper() != 'LISTENING':
            continue
        addr = parts[1]
        if ':' not in addr:
            continue
        ip_part, port_part = addr.rsplit(':', 1)
        try:
            port = int(port_part)
        except ValueError:
            continue
        if port not in ports or port in seen:
            continue
        ip = ip_part.strip('[]')
        if ip in ('0.0.0.0', '::', '::1', '*'):
            ip = '127.0.0.1'
        seen.add(port)
        candidates.append((ip, port))
    return candidates


def connect_ports(log=print):
    """模拟器端口发现：启动 adb server，按需自动连接 MuMu 端口及雷电高序号/未挂载监听端口"""
    if not adb_path:
        return False
    invis = _subprocess_kwargs()
    # 先确保 adb server 就绪
    try:
        subprocess.run([adb_path, 'start-server'], capture_output=True, check=False,
                       timeout=10, **invis)
    except Exception:
        pass

    # 1. MuMu 端口（16384起+32共42个实例 + 老版7555）：只要 netstat 发现监听或确认为 MuMu 即连接
    # 若已检测到 MuMu 12 原生端口(>=16384)，跳过老版兼容转发端口 7555，避免同一台 MuMu 重复出现
    mumu12_ports = set(range(16384, 16384 + 32 * 42, 32))
    candidates = _netstat_candidates(mumu12_ports)
    if not candidates:
        candidates = _netstat_candidates({7555})
    if not candidates and ADB_IS_MUMU:
        log('netstat未发现监听端口，全量扫描MuMu端口...')
        candidates = [('127.0.0.1', p) for p in sorted(mumu12_ports | {7555})]
    connected = False
    if candidates:
        if len(candidates) > 5:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=16) as ex:
                flags = ex.map(lambda c: _port_open(c[0], c[1]), candidates)
                open_candidates = [c for c, ok in zip(candidates, flags) if ok]
        else:
            open_candidates = [c for c in candidates if _port_open(c[0], c[1])]
        if open_candidates:
            log(f'开放MuMu端口: {[f"{ip}:{port}" for ip, port in open_candidates]}')
        elif ADB_IS_MUMU:
            log('所有候选端口均未开放，跳过adb连接')
        for ip, port in open_candidates:
            mumu_ip = f'{ip}:{port}'
            try:
                out = subprocess.run([adb_path, 'connect', mumu_ip], shell=False,
                                     capture_output=True, check=False, timeout=2, **invis)
                out_str = (out.stdout + out.stderr).decode('utf-8', errors='replace')
            except Exception:
                out_str = 'timeout'
            if 'connected' in out_str.lower() and 'cannot' not in out_str.lower():
                log(f'成功连接 MuMu 端口 {mumu_ip}')
                connected = True
            else:
                err = ' '.join(out_str.strip().splitlines())[:60]
                log(f'端口 {mumu_ip} 连接失败: {err}')
        if ADB_IS_MUMU and not connected:
            log('未找到可用的MuMu模拟器端口')
            log('提示：请在MuMu模拟器 设置→其他 中开启"ADB调试"，并确保模拟器已启动')

    # 2. 雷电高序号实例补连（标准 adb 默认仅自动扫描 5554~5584，超出范围的奇端口通过 netstat 补连）
    # MuMu 环境下跳过雷电端口补连，避免误连兼容端口
    ld_extra_ports = set(range(5585, 5755, 2))
    ld_extra = [] if ADB_IS_MUMU else _netstat_candidates(ld_extra_ports)
    if ld_extra:
        existing = set()
        try:
            out = subprocess.run([adb_path, 'devices'], capture_output=True, timeout=5, **invis)
            for line in out.stdout.decode('utf-8', errors='replace').splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    existing.add(parts[0])
        except Exception:
            pass
        for ip, port in ld_extra:
            emu_serial = f'emulator-{port - 1}'
            addr = f'{ip}:{port}'
            if emu_serial in existing or addr in existing:
                continue
            try:
                out = subprocess.run([adb_path, 'connect', addr], shell=False,
                                     capture_output=True, check=False, timeout=2, **invis)
                out_str = (out.stdout + out.stderr).decode('utf-8', errors='replace')
                if 'connected' in out_str.lower() and 'cannot' not in out_str.lower():
                    log(f'补连雷电高端口 {addr}')
                    connected = True
            except Exception:
                pass
    return connected


def _refresh_mumu_titles():
    """尝试通过 MuMuManager.exe 读取 MuMu 12 实例名称（adb_port → name），失败静默忽略"""
    if not adb_path or not os.path.isfile(adb_path):
        return
    d = os.path.dirname(adb_path)
    parent = os.path.dirname(d)
    mgr = next(
        (p for p in (
            os.path.join(d, 'MuMuManager.exe'),
            os.path.join(parent, 'shell', 'MuMuManager.exe'),
            os.path.join(parent, 'nx_main', 'MuMuManager.exe'),
        ) if os.path.isfile(p)),
        None,
    )
    if not mgr:
        return
    try:
        out = subprocess.run([mgr, 'info', '-v', 'all'], capture_output=True,
                             timeout=5, **_subprocess_kwargs()).stdout
        data = json.loads(out.decode('utf-8', errors='replace'))
    except Exception:
        return
    items = [data] if isinstance(data, dict) and 'adb_port' in data else (
        list(data.values()) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    )
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get('name') or '').strip()
        if not name:
            continue
        port = item.get('adb_port')
        if isinstance(port, int) and port > 0:
            _device_titles[f'127.0.0.1:{port}'] = name
            _device_titles[f'localhost:{port}'] = name
        idx_raw = item.get('index')
        try:
            idx = int(idx_raw) if idx_raw is not None else None
        except (TypeError, ValueError):
            idx = None
        if idx is not None and idx >= 0:
            std_port = 16384 + idx * 32
            _device_titles.setdefault(f'127.0.0.1:{std_port}', name)
            _device_titles.setdefault(f'localhost:{std_port}', name)
            if ADB_IS_MUMU:
                _device_titles.setdefault(f'emulator-{5554 + idx * 2}', name)


def _refresh_device_titles():
    """刷新模拟器窗口/实例名称映射（雷电 ldconsole / MuMu MuMuManager）"""
    _device_titles.clear()
    _refresh_ld_titles()
    _refresh_mumu_titles()


def _refresh_ld_titles():
    """读取雷电多开窗口名称（idx → title），优先读 UTF-8 配置文件，再用 ldconsole list2 补全"""
    base_dir = None
    if LDCONSOLE_PATH and os.path.isfile(LDCONSOLE_PATH):
        base_dir = os.path.dirname(LDCONSOLE_PATH)
    elif adb_path and os.path.isfile(adb_path) and 'ldplayer' in adb_path.lower():
        base_dir = os.path.dirname(adb_path)
    # 1. 优先从 vms/config/leidian<idx>.config (UTF-8 JSON) 读取，完整支持中文/特殊字符
    if base_dir:
        cfg_dir = os.path.join(base_dir, 'vms', 'config')
        if os.path.isdir(cfg_dir):
            try:
                for fn in os.listdir(cfg_dir):
                    if not (fn.startswith('leidian') and fn.endswith('.config')):
                        continue
                    idx_str = fn[7:-7]
                    if not idx_str.isdigit():
                        continue
                    idx = int(idx_str)
                    try:
                        with open(os.path.join(cfg_dir, fn), 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        title = str(data.get('statusSettings.playerName') or '').strip()
                        if title:
                            _device_titles[f'emulator-{5554 + idx * 2}'] = title
                            _device_titles[f'127.0.0.1:{5555 + idx * 2}'] = title
                    except Exception:
                        continue
            except OSError:
                pass
    # 2. ldconsole list2 兜底补全（处理尚未生成/自定义位置的实例）
    if not LDCONSOLE_PATH or not os.path.isfile(LDCONSOLE_PATH):
        return
    try:
        out = subprocess.run([LDCONSOLE_PATH, 'list2'], capture_output=True,
                             timeout=5, **_subprocess_kwargs()).stdout
    except Exception:
        return
    for line in out.decode('gbk', errors='replace').splitlines():
        parts = line.split(',')
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0].strip())
        except ValueError:
            continue
        title = parts[1].strip()
        if title:
            _device_titles.setdefault(f'emulator-{5554 + idx * 2}', title)
            _device_titles.setdefault(f'127.0.0.1:{5555 + idx * 2}', title)


def device_port(serial):
    """提取设备序列号中的数字端口号（127.0.0.1:16384 → 16384，emulator-5554 → 5554），无则返回 None"""
    if not serial:
        return None
    host, sep, port = serial.rpartition(':')
    if sep and host and port.isdigit():
        return int(port)
    if serial.startswith('emulator-') and serial[9:].isdigit():
        return int(serial[9:])
    return None


def list_devices(log=print):
    """adb devices → 去重并按端口号升序排列的在线设备序列号列表（仅保留 device 状态）"""
    if not adb_path:
        return []
    _refresh_device_titles()
    try:
        # 首次运行adb会先启动server，给足超时避免误报ADB error
        out = subprocess.run([adb_path, 'devices'], capture_output=True,
                             timeout=10, **_subprocess_kwargs())
        out_str = out.stdout.decode('utf-8', errors='replace')
    except Exception:
        log('ADB error')
        return []
    log(out_str.strip())
    raw_online = []
    abnormal = []
    for line in out_str.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] == 'List':
            continue
        serial, state = parts[0], parts[1]
        if state == 'device':
            raw_online.append(serial)
        else:
            abnormal.append(f'{serial} ({state})')
    if abnormal:
        log('提示：以下设备未就绪（启动中或离线），就绪后可重新点击连接：' + ', '.join(abnormal))

    # 去重：
    # 1) 雷电模拟器同时存在 emulator-<even> 与 127.0.0.1:<even+1> → 保留 emulator-<even>
    # 2) MuMu 12 同时暴露原生端口 127.0.0.1:(16384+idx*32) 与兼容别名 emulator-(5554+idx*2) / 127.0.0.1:7555
    #    → 过滤重复的兼容别名与 7555，仅保留原生 127.0.0.1:(16384+idx*32) 端口
    emu_ports = {
        int(s[9:]) for s in raw_online
        if s.startswith('emulator-') and s[9:].isdigit()
    }
    mumu12_indices = {
        (p - 16384) // 32
        for s in raw_online
        for p in (device_port(s),)
        if p is not None and p >= 16384 and (p - 16384) % 32 == 0
    }
    devices = []
    seen = set()
    for serial in raw_online:
        if serial in seen:
            continue
        p = device_port(serial)
        if mumu12_indices and p is not None:
            # 存在 MuMu 12 原生端口时跳过老版 7555 转发别名
            if p == 7555:
                continue
            # MuMu 环境下同时暴露的 emulator-(5554+idx*2) / 127.0.0.1:(5555+idx*2) 为原生 16384+idx*32 兼容别名，去重保留原生端口
            if ADB_IS_MUMU and 5554 <= p <= 5754 and ((p - 5554) // 2) in mumu12_indices:
                continue
        host, sep, port_str = serial.rpartition(':')
        if sep and host in ('127.0.0.1', 'localhost') and port_str.isdigit():
            port_num = int(port_str)
            if (port_num - 1) in emu_ports:
                continue
        seen.add(serial)
        devices.append(serial)

    # 按端口号数值升序排列（无端口号的设备排在末尾按字典序）
    devices.sort(key=lambda s: (0, device_port(s)) if device_port(s) is not None else (1, s))
    return devices


def device_short_name(serial):
    """设备简短显示名：优先使用模拟器自身窗口名（不直接暴露端口号）；无窗口名时按规则简化为易读名称"""
    if not serial:
        return ''
    title = _device_titles.get(serial)
    if title:
        return title
    p = device_port(serial)
    if p is not None:
        if 5554 <= p <= 5754:
            idx = (p - 5554) // 2 + 1
            return f'MuMu{idx}' if ADB_IS_MUMU else f'雷电{idx}'
        if p == 7555:
            return 'MuMu'
        if p >= 16384 and (p - 16384) % 32 == 0:
            idx = (p - 16384) // 32 + 1
            return f'MuMu{idx}'
        return f'模拟器{p}'
    return serial


def device_title(serial):
    """返回模拟器窗口名（如雷电多开标题），无则返回 None"""
    return _device_titles.get(serial)


def attach_device(thread_id, serial, log=print):
    """绑定线程到ADB模拟器设备：验证截图、按需修改分辨率。成功返回True"""
    devices_tab[thread_id] = serial
    _raw_fail.pop(serial, None)
    _sock_fail.pop(serial, None)
    screen = screenshot(thread_id)
    if not isinstance(screen, np.ndarray):
        devices_tab[thread_id] = None
        log('截屏失败，断开ADB')
        return False
    h, w = screen.shape[:2]
    log(f'使用设备：{device_short_name(serial)}')
    log(f'原始分辨率：{w}x{h}')
    if {w, h} == {640, 1136}:
        log('无需修改分辨率')
    else:
        size = '1136x640' if w > h else '640x1136'
        try:
            subprocess.run([adb_path, '-s', serial, 'shell', 'wm', 'size', size],
                           shell=False, timeout=10, **_subprocess_kwargs())
        except Exception as e:
            devices_tab[thread_id] = None
            log(f'修改分辨率失败，断开ADB：{e}')
            return False
        log(f'修改模拟器分辨率: {size}')
    return True


def reset_resolution(thread_id):
    """断开ADB并重置设备分辨率，返回日志消息列表"""
    msgs = []
    serial = _get_device(thread_id)
    if not serial:
        return msgs
    msgs.append('重置安卓分辨率')
    try:
        subprocess.run([adb_path, '-s', serial, 'shell', 'wm', 'size', 'reset'],
                       shell=False, timeout=10, **_subprocess_kwargs())
    except Exception:
        msgs.append('重置分辨率命令执行失败')
    _last_verify_frame.pop(thread_id, None)
    devices_tab[thread_id] = None
    msgs.append('已断开连接')
    return msgs


# ============================================================
# 截图
# ============================================================

def _subprocess_kwargs():
    """Windows下隐藏子进程窗口"""
    if sys.platform == 'win32':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        return {"startupinfo": startupinfo,
                "creationflags": subprocess.CREATE_NO_WINDOW,
                "start_new_session": True}
    return {}


def _adb_server_port():
    """本地 ADB Server 端口（遵循 ANDROID_ADB_SERVER_PORT，默认 5037）"""
    try:
        return int(os.environ.get('ANDROID_ADB_SERVER_PORT', 5037))
    except (TypeError, ValueError):
        return 5037


def _recv_exact(sock, n):
    """从 TCP socket 精确读取 n 字节，连接提前关闭返回 None"""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _adb_sock_exchange(serial, service, timeout=5.0):
    """直连本地 ADB Server 协议执行单次设备服务请求，省去 Windows 下 adb.exe 进程冷启动（~55ms）。
    通信失败或返回非 OKAY 时返回 None（调用方自动回退 subprocess）"""
    s = None
    try:
        s = socket.create_connection(('127.0.0.1', _adb_server_port()), timeout=timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(timeout)
        for req in (f'host:transport:{serial}', service):
            payload = req.encode('utf-8')
            s.sendall(f'{len(payload):04x}'.encode('ascii') + payload)
            if _recv_exact(s, 4) != b'OKAY':
                return None
        buf = bytearray()
        while True:
            chunk = s.recv(262144)
            if not chunk:
                break
            buf.extend(chunk)
        return buf
    except Exception:
        return None
    finally:
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


def _parse_raw_screencap(out, to_rgb=False):
    """解析 Android screencap 原始帧（12/16 字节头 + RGBA_8888），返回 BGR 或 RGB ndarray；非法返回 None"""
    if not out or len(out) < 16:
        return None
    w, h, fmt = (int(v) for v in np.frombuffer(out, np.uint32, count=3))
    n = w * h * 4
    hdr = len(out) - n
    # 头部：老版本12字节(w,h,format)，Android 9+ 16字节(多 colorspace)；format 1 = RGBA_8888
    if fmt != 1 or not (0 < w <= 4096 and 0 < h <= 4096) or hdr not in (12, 16):
        return None
    rgba = np.frombuffer(out, np.uint8, count=n, offset=hdr).reshape(h, w, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB if to_rgb else cv2.COLOR_RGBA2BGR)


def _adb_sock_screenshot(serial):
    """ADB Server 直连原始帧截图（exec:screencap），直接输出 RGB，省去进程启动与二次转色"""
    out = _adb_sock_exchange(serial, 'exec:screencap', timeout=5.0)
    return _parse_raw_screencap(out, to_rgb=True)


def _adb_sock_shell_rc(serial, cmd, timeout=10.0):
    """通过 ADB Server 直连执行 shell 命令并校验退出码。
    返回 True=命令成功(rc==0)，False=命令明确失败(rc!=0)，None=Socket 通信/截断异常需回退 subprocess"""
    out = _adb_sock_exchange(serial, f'shell:{cmd};echo __RC:$?', timeout=timeout)
    if out is None:
        return None
    lines = [ln.strip() for ln in out.replace(b'\r', b'').splitlines() if ln.strip()]
    if not lines or not lines[-1].startswith(b'__RC:'):
        return None
    return lines[-1] == b'__RC:0'


def _adb_raw_screenshot(serial, invis):
    """ADB原始帧截图（screencap 不加 -p）：免去设备端 PNG 编码与本地解码，
    实测 1136x640 下约 120ms，PNG 约 340ms。格式非 RGBA_8888 或长度不符时返回 None"""
    try:
        res = subprocess.run([adb_path, '-s', serial, 'exec-out', 'screencap'],
                             shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             timeout=10, **invis)
        if res.returncode != 0:
            return None
        out = res.stdout
    except Exception:
        return None
    return _parse_raw_screencap(out, to_rgb=False)


def _adb_screenshot(serial):
    """ADB截图：优先原始帧（最快），连续失败3次后回退 exec-out PNG，再回退 shell 方式"""
    invis = _subprocess_kwargs()
    if _raw_fail.get(serial, 0) < 3:
        screen = _adb_raw_screenshot(serial, invis)
        if screen is not None:
            _raw_fail[serial] = 0
            return screen
        _raw_fail[serial] = _raw_fail.get(serial, 0) + 1
    out = b''
    try:
        res = subprocess.run([adb_path, '-s', serial, 'exec-out', 'screencap', '-p'],
                             shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             timeout=10, **invis)
        out = res.stdout
    except Exception:
        out = b''
    if not out:
        try:
            res = subprocess.run([adb_path, '-s', serial, 'shell', 'screencap', '-p'],
                                 shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 timeout=10, **invis)
            out = res.stdout
        except Exception:
            out = b''
    if not out:
        return None
    # 先按原始字节解码（PNG二进制流中天然含有\r\n，提前replace会破坏数据）
    screen = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    if screen is None and b'\r\n' in out:
        # 解码失败才尝试CRLF污染兜底
        screen = cv2.imdecode(np.frombuffer(out.replace(b'\r\n', b'\n'), np.uint8),
                              cv2.IMREAD_COLOR)
    return screen


def screenshot(thread_id):
    """截取当前线程绑定模拟器的屏幕（ADB），返回RGB ndarray，未连接或失败返回None"""
    serial = _get_device(thread_id)
    if not serial:
        return None
    with _screencap_sem:
        if _sock_fail.get(serial, 0) < 3:
            rgb = _adb_sock_screenshot(serial)
            if rgb is not None:
                _sock_fail[serial] = 0
                return rgb
            _sock_fail[serial] = _sock_fail.get(serial, 0) + 1
        screen = _adb_screenshot(serial)
        if screen is None:
            return None
        return cv2.cvtColor(screen, cv2.COLOR_BGR2RGB)


# ============================================================
# 点击有效性验证（帧差）
# ============================================================

def frame_diff(a, b, roi=None):
    """两帧差异比例(0~1)：灰度差>25的像素占比。roi=(x,y,w,h)仅比较该区域。
    形状不同或输入非法时返回1.0（视为已变化）"""
    if (a is None or b is None or not isinstance(a, np.ndarray)
            or not isinstance(b, np.ndarray) or a.shape != b.shape):
        return 1.0
    if roi is not None:
        x, y, w, h = roi
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(a.shape[1], x + w), min(a.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return 1.0
        a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(ga, gb)
    return float(np.count_nonzero(diff > 25)) / diff.size


def pop_verify_frame(thread_id):
    """取出并清空 click_and_verify 最近一次确认生效时的截图（无则返回 None）"""
    return _last_verify_frame.pop(thread_id, None)


def click_and_verify(pos, thread_id, ref, roi=None, timeout=3.0, retries=2,
                     poll=0.25, threshold=0.003, interrupt=None,
                     first_poll=None, gone_want=None):
    """点击并验证画面变化（点击生效的客观判据）：
    点击后轮询截图与参考帧比对，画面变化即认为生效；超时未变则重新点击。
    interrupt: 可调用对象，返回True时立即中止（用于响应停止按钮）。
    first_poll: 首轮验证等待（None 时沿用 poll；ADB 点击本身耗时约 120ms，首轮可显著缩短）。
    gone_want: 可选局部模板 [img, thr, name, roi]；若按钮在该 ROI 已消失也直接判定生效，
               配合稍高 threshold 可同时规避 3D 粒子假阳性与暗色弹窗遮罩漏检。
    返回True=点击生效，False=超时/被中断。"""
    _last_verify_frame.pop(thread_id, None)
    for attempt in range(retries + 1):
        if interrupt is not None and interrupt():
            return False
        touch(pos, thread_id)
        # 首次尝试给足超时（覆盖慢加载场景），后续重试减半（尽快完成重试轮次）
        deadline = time.time() + (timeout if attempt == 0 else timeout * 0.5)
        cur = None
        first = True
        while time.time() < deadline:
            if interrupt is not None and interrupt():
                return False
            wait_s = poll if (not first or first_poll is None) else first_poll
            first = False
            if wait_s > 0:
                time.sleep(wait_s)
            if interrupt is not None and interrupt():
                return False
            cur = screenshot(thread_id)
            if isinstance(cur, np.ndarray):
                changed = frame_diff(ref, cur, roi) >= threshold
                if not changed and gone_want is not None:
                    changed = not locate(cur, gone_want, 0, multiscale=False)
                if changed:
                    _last_verify_frame[thread_id] = cur
                    return True
        if isinstance(cur, np.ndarray):
            ref = cur  # 点击无效：以当前画面为新的参考帧再试
    return False


# ============================================================
# 模板匹配
# ============================================================

def _match_scaled(target, want_img, scale):
    """按比例缩放模板并匹配，返回(result, scale)；缩放后尺寸非法时返回(None, scale)"""
    if abs(scale - 1.0) < 1e-3:
        return cv2.matchTemplate(target, want_img, cv2.TM_CCOEFF_NORMED), scale
    h, w = want_img.shape[:2]
    nh, nw = int(h * scale), int(w * scale)
    if nh < 8 or nw < 8 or nh > target.shape[0] or nw > target.shape[1]:
        return None, scale
    resized = cv2.resize(want_img, (nw, nh),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return cv2.matchTemplate(target, resized, cv2.TM_CCOEFF_NORMED), scale


def _locate_core(target, want_img, treshold, c_name, first_only=False, multiscale=True):
    """核心匹配：多尺度灰度区重试 + 峰值迭代提取，
    返回(位置列表[[x,y]...], 最高得分, 实际模板高, 实际模板宽)——后两项为缩放后的尺寸。
    target需为灰度图（灰度匹配速度快3倍，UI按钮靠形状/对比度识别，实测不损失精度）。
    first_only=True 只提取首个峰值（locate_best/first/scores 只用第一个命中，
    跳过多峰值迭代的清零开销）；multiscale=False 关闭原生分辨率下无意义的 6x 多尺度重试"""
    loc_pos = []
    cached = _gray_tpl_cache.get(id(want_img))
    if cached is not None and cached[0] is want_img:
        want_gray = cached[1]
    else:
        want_gray = cv2.cvtColor(want_img, cv2.COLOR_RGB2GRAY)
        if len(_gray_tpl_cache) >= 512:
            _gray_tpl_cache.clear()
        _gray_tpl_cache[id(want_img)] = (want_img, want_gray)
    # 优先使用缓存的缩放比例（按模板名+屏幕尺寸缓存，避免不同分辨率互相污染）
    cache_key = (c_name, target.shape)
    scale = _scale_cache.get(cache_key, 1.0) if multiscale else 1.0
    h, w = want_img.shape[:2]
    if abs(scale - 1.0) > 1e-3:
        h, w = int(h * scale), int(w * scale)
    result, scale = _match_scaled(target, want_gray, scale)
    if result is None:
        return loc_pos, 0.0, h, w
    best = cv2.minMaxLoc(result)[1]
    # 缓存比例失效时回退1.0，并清除失效缓存——
    # 否则此后每帧都先按失效比例匹配再回退，重复两次匹配
    if best < treshold and abs(scale - 1.0) > 1e-3:
        _scale_cache.pop(cache_key, None)
        result, scale = _match_scaled(target, want_gray, 1.0)
        best = cv2.minMaxLoc(result)[1]
        h, w = want_img.shape[:2]
    # 灰度区（0.4~阈值）：尝试其他缩放比例，应对模拟器缩放漂移
    # 失败后5秒冷却，避免无匹配画面反复多尺度匹配拖慢循环
    if multiscale and treshold > best >= 0.4 and time.time() - _scale_retry_cd.get(cache_key, 0) > 5:
        best_scale, best_result, best_score = scale, result, best
        for s in (0.95, 1.05, 0.9, 1.1, 0.85, 1.15):
            if abs(s - scale) < 1e-3:
                continue
            r, _ = _match_scaled(target, want_gray, s)
            if r is None:
                continue
            sc = cv2.minMaxLoc(r)[1]
            if sc > best_score:
                best_result, best_scale, best_score = r, s, sc
        if best_score >= treshold:
            # 采纳新比例并同步更新返回得分（旧代码此处漏更新best，导致得分比较失真）
            result, scale, best = best_result, best_scale, best_score
            _scale_cache[cache_key] = scale
            _scale_retry_cd.pop(cache_key, None)
            h2, w2 = want_img.shape[:2]
            h, w = int(h2 * scale), int(w2 * scale)
        else:
            _scale_retry_cd[cache_key] = time.time()
    # 峰值迭代提取：每次取全局最高分位置（即匹配区域真实中心），就地清零邻域后继续，
    # 避免旧版聚类算法返回漂移的采样点。
    # 注意：matchTemplate结果坐标本身就是屏幕像素坐标，中心点无需再换算
    # result在本函数内已无其他用途，直接就地修改，省去每帧每模板MB级的copy
    search = result
    while True:
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(search)
        if max_val < treshold:
            break
        x = max_loc[0] + int(w / 2)
        y = max_loc[1] + int(h / 2)
        loc_pos.append([x, y])
        if first_only:
            break
        # 零化已提取区域，防止同一按钮重复检出
        x0 = max(0, max_loc[0] - w // 2)
        y0 = max(0, max_loc[1] - h // 2)
        x1 = min(search.shape[1], max_loc[0] + w // 2)
        y1 = min(search.shape[0], max_loc[1] + h // 2)
        search[y0:y1, x0:x1] = -1
    return loc_pos, best, h, w


def _apply_roi(target, want_img, roi):
    """按ROI裁剪目标画面，返回(裁剪后画面, 坐标偏移)。ROI越界或小于模板时退化为全图"""
    if roi is None:
        return target, (0, 0)
    rx, ry, rw, rh = roi
    if (rx < 0 or ry < 0 or rx + rw > target.shape[1] or ry + rh > target.shape[0]
            or want_img.shape[0] > rh or want_img.shape[1] > rw):
        return target, (0, 0)
    return target[ry:ry + rh, rx:rx + rw], (rx, ry)


def locate(target, want, show=bool(0), msg=bool(0), multiscale=True):
    """在背景查找目标图片，返回坐标列表[[x,y]...]。want格式: [img, 阈值, 名称, roi?]"""
    loc_pos = []
    want_img, treshold, c_name = want[0], want[1], want[2]
    roi = want[3] if len(want) > 3 else None
    if target is None or want_img is None:
        return loc_pos
    if not isinstance(target, np.ndarray) or not isinstance(want_img, np.ndarray):
        return loc_pos
    if want_img.shape[0] > target.shape[0] or want_img.shape[1] > target.shape[1]:
        return loc_pos

    if msg:  # 显示正式寻找目标名称，调试时开启
        print(c_name, 'searching... ')

    work_target, offset = _apply_roi(target, want_img, roi)
    target_gray = cv2.cvtColor(work_target, cv2.COLOR_RGB2GRAY)
    loc_pos, _, _, _ = _locate_core(target_gray, want_img, treshold, c_name, multiscale=multiscale)
    if offset != (0, 0):
        loc_pos = [[x + offset[0], y + offset[1]] for x, y in loc_pos]

    if msg:
        for x, y in loc_pos:
            print(c_name, 'we find it !!! ,at', x, y)

    if show:  # 在图上显示寻找的结果，调试时开启
        print(f'Debug: locate {c_name}, found {len(loc_pos)} matches')
        cv2.imshow('we get', target)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return loc_pos


def locate_best(target, wants, multiscale=True):
    """在多个模板中查找得分最高的匹配，返回(name,[x,y],h,w,score)或None
    wants格式: [(name, want), ...]，want为load_imgs中的[img, treshold, c_name, roi?]条目"""
    if target is None or not isinstance(target, np.ndarray):
        return None
    target_gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)  # 全模板共享一次灰度转换
    best = None  # (score, name, x, y, h, w)
    for name, want in wants:
        want_img = want[0]
        if not isinstance(want_img, np.ndarray):
            continue
        if want_img.shape[0] > target.shape[0] or want_img.shape[1] > target.shape[1]:
            continue
        roi = want[3] if len(want) > 3 else None
        work_target, offset = _apply_roi(target_gray, want_img, roi)
        pos, score, h, w = _locate_core(work_target, want_img, want[1], want[2],
                                        first_only=True, multiscale=multiscale)
        if pos and (best is None or score > best[0]):
            best = (score, name, pos[0][0] + offset[0], pos[0][1] + offset[1], h, w)
    if best is None:
        return None
    return best[1], [best[2], best[3]], best[4], best[5], best[0]


def locate_ordered(target, wants, multiscale=True):
    """按wants列表顺序返回第一个命中的(name,[x,y],h,w)或None（优先级语义）。
    全模板共享一次灰度转换——order模式逐个调用locate会对同一画面重复转灰度"""
    if target is None or not isinstance(target, np.ndarray):
        return None
    target_gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    for name, want in wants:
        want_img = want[0]
        if not isinstance(want_img, np.ndarray):
            continue
        if want_img.shape[0] > target.shape[0] or want_img.shape[1] > target.shape[1]:
            continue
        roi = want[3] if len(want) > 3 else None
        work_target, offset = _apply_roi(target_gray, want_img, roi)
        pos, _, h, w = _locate_core(work_target, want_img, want[1], want[2],
                                    first_only=True, multiscale=multiscale)
        if pos:
            return name, [pos[0][0] + offset[0], pos[0][1] + offset[1]], h, w
    return None


def locate_scores(target, wants):
    """诊断用：返回各模板在画面上的最高得分 {name: score}"""
    if target is None or not isinstance(target, np.ndarray):
        return {}
    target_gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    out = {}
    for name, want in wants:
        want_img = want[0]
        if not isinstance(want_img, np.ndarray):
            continue
        if want_img.shape[0] > target.shape[0] or want_img.shape[1] > target.shape[1]:
            continue
        try:
            roi = want[3] if len(want) > 3 else None
            work_target, _ = _apply_roi(target_gray, want_img, roi)
            _, score, _, _ = _locate_core(work_target, want_img, want[1], want[2],
                                          first_only=True)
            out[name] = round(float(score), 3)
        except Exception:
            out[name] = 0.0
    return out


# ============================================================
# 模板加载与诊断
# ============================================================

def _load_template_cfg(game_name):
    """读取可选模板配置 {game}/templates.json"""
    cfg_path = os.path.join(get_base_path(), game_name, 'templates.json')
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding='utf-8') as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


def load_imgs(game_name):
    """批量加载游戏模板：[img, 阈值, 名称, roi]。默认阈值0.95，名称为文件名。
    可配置 {game}/templates.json: {"模板名": {"threshold": 0.93, "roi": [x,y,w,h]}}"""
    global _imgs_cache
    if game_name in _imgs_cache:
        return _imgs_cache[game_name]
    cfg = _load_template_cfg(game_name)
    mubiao = {}
    path = os.path.join(get_base_path(), game_name, 'png')
    if not os.path.isdir(path):
        _imgs_cache[game_name] = mubiao
        return mubiao
    for file in os.listdir(path):
        if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        name = file.split('.')[0]
        img = cv2.imread(os.path.join(path, file), cv2.IMREAD_COLOR)
        if img is None:
            continue
        t = cfg.get(name, {}) if isinstance(cfg, dict) else {}
        if isinstance(t, dict):
            try:
                threshold = float(t.get('threshold', 0.95))
            except (TypeError, ValueError):
                threshold = 0.95
            roi = None
            if isinstance(t.get('roi'), (list, tuple)) and len(t['roi']) == 4:
                try:
                    roi = tuple(int(v) for v in t['roi'])
                except (TypeError, ValueError):
                    roi = None
        else:
            threshold, roi = 0.95, None
        mubiao[name] = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), threshold, name, roi]
    _imgs_cache[game_name] = mubiao
    return mubiao


def save_diag(screen, game_name, thread_id, state):
    """诊断：保存卡住画面到 logs/ 目录（打包后位于exe同目录），返回路径或None"""
    if not isinstance(screen, np.ndarray):
        return None
    logs = os.path.join(get_data_path(), 'logs')
    try:
        os.makedirs(logs, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S')
        path = os.path.join(logs, f'diag_{ts}_t{thread_id}_{game_name}_{state}.png')
        cv2.imwrite(path, cv2.cvtColor(screen, cv2.COLOR_RGB2BGR))
        return path
    except OSError:
        return None


# ============================================================
# 交互原语
# ============================================================

def alarm(n):
    """蜂鸣报警器，参数n为鸣叫次数"""
    frequency = 1500
    duration = 500
    if os.name == 'nt':
        import winsound
        winsound.Beep(frequency, duration)
    else:
        sys.stdout.write('\a')
        sys.stdout.flush()


def cut(screen, upleft, downright):
    """裁剪图片以缩小匹配范围"""
    a, b = upleft
    c, d = downright
    return screen[b:d, a:c]


def cheat(p, w, h):
    """拟人随机偏移：三角分布集中在目标点附近（真人反复瞄准同一区域），
    小概率手滑产生较大偏移，替代统计特征明显的均匀分布。
    p=目标坐标，w/h=目标图像宽高"""
    a, b = p
    w, h = int(w / 6), int(h / 6)
    if w < 1:
        w = 1
    if h < 1:
        h = 1
    x = a + random.triangular(-w, w, 0)
    y = b + random.triangular(-h, h, 0)
    if random.random() < 0.04:
        x += random.uniform(-w * 1.5, w * 1.5)
        y += random.uniform(-h * 1.5, h * 1.5)
    return [int(x), int(y)]


def human_delay(lo, hi, distract_p=0.03, distract=(1.0, 3.0)):
    """拟人等待：三角分布使多数操作贴近下限（真人手速），
    少数拖到上限，并有小概率明显迟疑（分心/看手机），替代统计特征明显的均匀分布。
    distract_p/distract：迟疑概率与额外时长，可按任务调低以提速"""
    t = random.triangular(lo, hi, lo + (hi - lo) * 0.25)
    if distract_p and random.random() < distract_p:
        t += random.uniform(*distract)
    return t


def touch(pos, thread_id):
    """点击模拟器屏幕（ADB），参数pos为目标坐标"""
    serial = _get_device(thread_id)
    if not serial:
        return
    x, y = pos
    duration = random.randint(*PRESS_MS) if PRESS_DURATION else None
    # 优先直连 ADB Server Socket（省去每次 ~55ms adb.exe 进程冷启动）
    if _sock_fail.get(serial, 0) < 3:
        if PRESS_DURATION:
            rc_ok = _adb_sock_shell_rc(serial, f'input swipe {x} {y} {x} {y} {duration}')
            if rc_ok is True:
                _sock_fail[serial] = 0
                return
            if rc_ok is False:
                # swipe 不受支持但 Socket 通道正常：同通道回退 tap
                _sock_fail[serial] = 0
                _adb_sock_shell_rc(serial, f'input tap {x} {y}')
                return
            _sock_fail[serial] = _sock_fail.get(serial, 0) + 1
        else:
            rc_ok = _adb_sock_shell_rc(serial, f'input tap {x} {y}')
            if rc_ok is not None:
                _sock_fail[serial] = 0
                return
            _sock_fail[serial] = _sock_fail.get(serial, 0) + 1
    invis = _subprocess_kwargs()
    if PRESS_DURATION:
        # 优先用同起止点的 swipe 模拟真实按压时长（PRESS_MS）；
        # 部分模拟器的 input 工具不支持带时长参数，执行失败时回退 tap
        comm = [adb_path, "-s", serial, "shell", "input", "swipe",
                str(x), str(y), str(x), str(y), str(duration)]
        ok = False
        try:
            ok = subprocess.run(comm, shell=False, timeout=10, **invis).returncode == 0
        except Exception:
            ok = False
        if not ok:
            # swipe失败（含超时等异常）时回退 tap
            comm = [adb_path, "-s", serial, "shell", "input", "tap",
                    str(x), str(y)]
            try:
                subprocess.run(comm, shell=False, timeout=10, **invis)
            except Exception:
                pass
    else:
        comm = [adb_path, "-s", serial, "shell", "input", "tap",
                str(x), str(y)]
        try:
            subprocess.run(comm, shell=False, timeout=10, **invis)
        except Exception:
            pass


def swipe_xy(p1, p2, thread_id, duration=None):
    """模拟器任意两点滑动（ADB）：从 p1=(x0,y0) 滑到 p2=(x1,y1)。
    duration: 可选滑动耗时（毫秒）；None 沿用系统默认时长。"""
    serial = _get_device(thread_id)
    if not serial:
        return
    x, y = int(p1[0]), int(p1[1])
    x1, y1 = max(1, int(p2[0])), max(1, int(p2[1]))
    ms = max(50, int(duration)) if duration is not None else None
    if _sock_fail.get(serial, 0) < 3:
        if ms is not None:
            rc_ok = _adb_sock_shell_rc(serial, f'input swipe {x} {y} {x1} {y1} {ms}')
            if rc_ok is True:
                _sock_fail[serial] = 0
                return
            if rc_ok is False:
                _sock_fail[serial] = 0
                _adb_sock_shell_rc(serial, f'input touchscreen swipe {x} {y} {x1} {y1}')
                return
            _sock_fail[serial] = _sock_fail.get(serial, 0) + 1
        else:
            rc_ok = _adb_sock_shell_rc(serial, f'input touchscreen swipe {x} {y} {x1} {y1}')
            if rc_ok is not None:
                _sock_fail[serial] = 0
                return
            _sock_fail[serial] = _sock_fail.get(serial, 0) + 1
    invis = _subprocess_kwargs()
    if ms is not None:
        comm = [adb_path, "-s", serial, "shell", "input", "swipe",
                str(x), str(y), str(x1), str(y1), str(ms)]
        ok = False
        try:
            ok = subprocess.run(comm, shell=False, timeout=10, **invis).returncode == 0
        except Exception:
            ok = False
        if ok:
            return
    comm = [adb_path, "-s", serial, "shell", "input", "touchscreen", "swipe",
            str(x), str(y), str(x1), str(y1)]
    try:
        subprocess.run(comm, shell=False, timeout=10, **invis)
    except Exception:
        pass


def swipe(pos, thread_id, dy, duration=None):
    """模拟器屏幕纵向滑动（ADB）：dy>0 手指上滑（列表下滚），dy<0 手指下滑（列表上滚）。
    duration: 可选滑动耗时（毫秒），增大时长可避免列表惯性飞滚；None 沿用旧默认行为。"""
    x, y = int(pos[0]), int(pos[1])
    swipe_xy((x, y), (x, max(1, y - int(dy))), thread_id, duration=duration)
