# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""A test image (red circle and a yellow square on blue, 448 x 448) -> HF Qwen3.5 pixel rows (bf16 [gh gw][1536], merge-block order).

  IOUT=<out stem> [IH=320 IW=576] python -I test/make_image.py   # writes <stem>.png and <stem>.bin, prints "gh gw"
The ids files that go with it: image_ids.txt (448 x 448, 196 pad ids), wide_ids.txt (320 x 576), small_ids.txt (128 x 128).
"""
import sys
import numpy as np
from PIL import Image, ImageDraw
import os
H, W = int(os.environ.get("IH", 448)), int(os.environ.get("IW", 448))
img = Image.new("RGB", (W, H), (30, 60, 200))
d = ImageDraw.Draw(img)
if W == H:
    d.ellipse((60, 60, 220, 220), fill=(230, 20, 20))
    d.rectangle((260, 250, 400, 390), fill=(250, 220, 30))
else:
    d.rectangle((40, 40, 180, 180), fill=(250, 220, 30))
    d.ellipse((W - 200, H - 200, W - 40, H - 40), fill=(230, 20, 20))
img.save(os.environ.get("IOUT", "test_image") + ".png")
x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5           # [H][W][3]
x = x.transpose(2, 0, 1)                                                # [C][H][W]
P, T, M = 16, 2, 2
gh, gw = H // P, W // P
p = np.stack([x, x])                                                    # [T][C][H][W]
p = p.reshape(T, 3, gh // M, M, P, gw // M, M, P).transpose(2, 5, 3, 6, 1, 0, 4, 7)
rows = p.reshape(gh * gw, 3 * T * P * P).astype(np.float32)
u = rows.view(np.uint32).astype(np.uint64)
b = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16)).astype(np.uint16)
b.tofile(os.environ.get("IOUT", "pixels") + ".bin")
print(gh, gw)
