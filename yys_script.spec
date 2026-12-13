# -*- mode: python ; coding: utf-8 -*-
import json
import os

_ver_path = os.path.join(SPECPATH, 'version.json')
with open(_ver_path, 'r', encoding='utf-8') as _vf:
    _ver_cfg = json.load(_vf)
EXE_NAME = f"{_ver_cfg['name']}_v{_ver_cfg['version']}"

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('main.ui', '.'),
        ('config.ini', '.'),
        ('icon.png', '.'),
        ('version.json', '.'),
        ('yys/png', 'yys/png'),
        ('yys/templates.json', 'yys'),
    ],
    hiddenimports=[
        'PyQt6',
        'cv2',
        'numpy',
        'action',
        'yys',
        'yys.yys',
        'yys.fsm',
        'yys.common',
        'yys.tasks',
        'yys.tasks.screenshotShowFunc',
        'yys.tasks.liaotufunc',
        'yys.tasks.grtpfunc',
        'yys.tasks.yuhunfunc',
        'yys.tasks.tansuofunc',
        'yys.tasks.qilingfunc',
        'yys.tasks.aotoNewbiePlot_func',
        'yys.tasks.liudaofunc',
        'yys.tasks.pzhjfunc',
        'yys.tasks.zyslfunc',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=EXE_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico',
)
