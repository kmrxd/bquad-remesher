#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the 1200x630 link preview from the website picture.

    python tools/social_image.py site/hero.png site/social.png
"""
import sys

from PIL import Image, ImageDraw, ImageFont

source, out = sys.argv[1:3]
card = Image.new("RGB", (1200, 630), (20, 15, 31))
shape = Image.open(source).convert("RGBA")
shape = shape.resize((int(shape.width * 570 / shape.height), 570), Image.LANCZOS)
card.paste(shape, (1200 - shape.width - 50, 30), shape)
pen = ImageDraw.Draw(card)


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


pen.text((70, 170), "BQuad Remesher", fill=(255, 255, 255), font=font(64))
pen.text((70, 270), "Automatic quad remeshing", fill=(185, 140, 255), font=font(40))
pen.text((70, 320), "for Blender. Free and open source.", fill=(180, 168, 204), font=font(32))
card.save(out, optimize=True)
