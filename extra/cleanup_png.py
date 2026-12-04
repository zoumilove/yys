# -*- coding: utf-8 -*-
"""
清理 yys/png 下未被代码引用的模板文件。

扫描 yys/yys.py 中的字符串字面量，与 png 目录下文件名（不含扩展名）做交集，
未被引用的文件移动到 yys/png_unused/（不删除，可随时移回恢复）。

用法：
    python extra/cleanup_png.py            # 预览：只列出将移动的文件
    python extra/cleanup_png.py --apply    # 执行移动
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PNG_DIR = ROOT / 'yys' / 'png'
BACKUP_DIR = ROOT / 'yys' / 'png_unused'

# 模板引用全部在 yys/yys.py 中（img_list、TANSUO_CONFIG、NEWBIE_* 等），只扫这一个文件
SOURCE_FILES = [ROOT / 'yys' / 'yys.py']

LITERAL_RE = re.compile(r"""['"]([A-Za-z][A-Za-z0-9_]*)['"]""")


def collect_referenced():
    """收集代码中出现的所有字符串字面量（与文件名做交集后即为被引用的模板）"""
    referenced = set()
    for src in SOURCE_FILES:
        if not src.exists():
            print(f'警告：找不到源码文件 {src}，请确认目录结构')
            continue
        text = src.read_text(encoding='utf-8', errors='ignore')
        for m in LITERAL_RE.finditer(text):
            referenced.add(m.group(1))
    return referenced


def main():
    apply_move = '--apply' in sys.argv
    referenced = collect_referenced()
    files = sorted(
        p for p in PNG_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg')
    )
    unused = [p for p in files if p.stem not in referenced]

    print(f'模板总数: {len(files)}，被引用: {len(files) - len(unused)}，未引用: {len(unused)}')
    print()
    if not unused:
        print('没有未引用的模板')
        return

    for p in unused:
        mark = ''
        if apply_move:
            BACKUP_DIR.mkdir(exist_ok=True)
            dst = BACKUP_DIR / p.name
            n = 1
            while dst.exists():
                dst = BACKUP_DIR / f'{p.stem}_dup{n}{p.suffix}'
                n += 1
            shutil.move(str(p), str(dst))
            mark = '  [已移动]'
        print(f'  {p.name}{mark}')

    print()
    if apply_move:
        print(f'完成：{len(unused)} 个文件已移动到 {BACKUP_DIR}')
        print('确认脚本各功能正常后，可手动删除该备份文件夹；'
              '需要恢复某个模板时，把文件移回 yys/png/ 即可')
    else:
        print(f'预览模式：以上 {len(unused)} 个文件将被移动到 {BACKUP_DIR}')
        print('确认无误后运行：python extra/cleanup_png.py --apply')


if __name__ == '__main__':
    main()
