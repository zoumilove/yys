# -*- coding: utf-8 -*-
"""将 icon/ 目录下的图标图片转换为脚本使用的 icon.png 和 icon.ico
用法: python extra/make_icon.py
输入: icon/icon.jpg（或 icon/ 下的首个图片文件）
输出: icon.png (256x256 RGBA 圆角), icon.ico (多尺寸，用于打包exe图标)
"""
import os
import sys
from PIL import Image, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICON_DIR = os.path.join(ROOT, 'icon')
SUPPORTED_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def find_source_icon():
    for preferred in ('icon.png', 'icon.jpg', 'icon.jpeg', 'icon.webp'):
        candidate = os.path.join(ICON_DIR, preferred)
        if os.path.isfile(candidate):
            return candidate
    if os.path.isdir(ICON_DIR):
        for name in sorted(os.listdir(ICON_DIR)):
            if name.lower().endswith(SUPPORTED_EXTS):
                return os.path.join(ICON_DIR, name)
    raise FileNotFoundError(f'未在 {ICON_DIR} 找到可用的图标图片')


def make_rounded_square(src_path, work_size=1024, radius_ratio=0.19):
    im = Image.open(src_path)
    im = ImageOps.exif_transpose(im).convert('RGBA')
    # 居中裁剪为正方形（若原图已是正方形则无损保持）
    w, h = im.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))

    im = im.resize((work_size, work_size), Image.Resampling.LANCZOS)

    # 抗锯齿圆角遮罩（超采样后随图片一起缩放，边缘平滑）
    mask = Image.new('L', (work_size, work_size), 0)
    draw = ImageDraw.Draw(mask)
    radius = round(work_size * radius_ratio)
    draw.rounded_rectangle((0, 0, work_size - 1, work_size - 1), radius=radius, fill=255)

    out = Image.new('RGBA', (work_size, work_size), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask=mask)
    return out


def main():
    src_path = sys.argv[1] if len(sys.argv) > 1 else find_source_icon()
    print('源图标:', src_path)

    hi_res = make_rounded_square(src_path, work_size=1024, radius_ratio=0.19)

    png_path = os.path.join(ROOT, 'icon.png')
    icon_256 = hi_res.resize((256, 256), Image.Resampling.LANCZOS)
    icon_256.save(png_path, 'PNG')
    print('已生成:', png_path)

    ico_path = os.path.join(ROOT, 'icon.ico')
    hi_res.save(ico_path, format='ICO', sizes=ICO_SIZES)
    print('已生成:', ico_path)


if __name__ == '__main__':
    main()
