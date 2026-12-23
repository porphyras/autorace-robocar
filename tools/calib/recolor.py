"""Перекрасить кадры симулятора в цвета настоящей трассы.

    python3 tools/calib/recolor.py SIM_FRAMES --out REAL_FRAMES [--glare 6]
Нужно, чтобы проверить детекторы, пока нет записи с робота. Цвета взяты с фото, у камеры
робота они немного другие.
"""

import argparse
import math
import os

import cv2
import numpy as np

# Для каждой поверхности: цвет на трассе (H, S, V) и её яркость в симуляторе.
REAL = {
    'asphalt': ((107, 46, 94), 105),
    'floor': ((75, 6, 198), 145),
    'white': ((12, 48, 206), 245),
    'yellow': ((21, 157, 230), 230),
    'zone': ((74, 90, 68), 140),
    'brake': ((17, 150, 78), 130),
    'blue': ((109, 126, 150), 200),
}
WALL = (104, 170, 120)
SKY = (106, 42, 129)
# Угол обзора и наклон камеры в симуляторе. По ним считается строка горизонта.
HFOV, PITCH = 2.0071286, 0.20


def classes(hsv):
    """Найти по цвету, где какая поверхность симулятора."""
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    gray = s <= 60
    out = {
        'zone': (h >= 78) & (h <= 98) & (s >= 100),
        'yellow': (h >= 15) & (h <= 40) & (s >= 110) & (v >= 140),
        'brake': (h >= 5) & (h <= 25) & (s >= 50) & (s < 110) & (v >= 70) & (v < 170),
        'blue': (h >= 100) & (h <= 125) & (s >= 90),
        'white': (s <= 30) & (v >= 200),
        'floor': gray & (v >= 125) & (v < 200),
        'asphalt': gray & (v < 125) & (v >= 40),
    }
    return out


def recolor(image, rng=None, glare=0, windows=True, noise=4.0):
    """Перекрасить один кадр. Можно добавить окна, блики и шум."""
    rng = rng or np.random.default_rng(0)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    out = hsv.astype(np.float32)
    height, width = image.shape[:2]
    horizon = int(height / 2 - width / 2 / math.tan(HFOV / 2) * math.tan(PITCH))
    sky = (np.abs(hsv[..., 0].astype(int) - SKY[0]) <= 2) \
        & (np.abs(hsv[..., 1].astype(int) - SKY[1]) <= 4) \
        & (np.abs(hsv[..., 2].astype(int) - SKY[2]) <= 4)
    sky[horizon:] = False
    taken = sky.copy()
    for name, mask in classes(hsv).items():
        mask = mask & ~taken
        taken |= mask
        (th, ts, tv), ref = REAL[name]
        out[mask, 0] = th
        out[mask, 1] = ts
        # Тени и сглаженные края из симулятора остаются.
        out[mask, 2] = tv * hsv[mask, 2].astype(np.float32) / ref
    out[sky] = WALL
    if windows:
        # Большие окна — яркие белые прямоугольники над горизонтом.
        for x0 in range(int(0.08 * width), width, int(0.3 * width)):
            out[int(0.05 * height):max(int(0.05 * height) + 1, horizon - 25),
                x0:x0 + int(0.18 * width)] = (100, 12, 250)
    out[..., 2] += rng.normal(0.0, noise, out.shape[:2])
    out[..., 1] += rng.normal(0.0, noise, out.shape[:2])
    out = np.clip(out, 0, (179, 255, 255)).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_HSV2BGR)
    for _ in range(glare):
        # Блики от окон на глянцевом полу — яркие белые пятна под горизонтом.
        x, y = int(rng.integers(0, width)), int(rng.integers(horizon + 10, height))
        axes = (int(rng.integers(8, 60)), int(rng.integers(3, 18)))
        layer = bgr.copy()
        cv2.ellipse(layer, (x, y), axes, float(rng.uniform(-30, 30)), 0, 360, (235, 230, 225), -1)
        bgr = cv2.addWeighted(layer, 0.7, bgr, 0.3, 0)
    return bgr


def mirror_light(image, box):
    """Перенести светофор на другую сторону кадра. box — его рамка (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    out = image.copy()
    width = image.shape[1]
    patch = image[y0:y1, x0:x1][:, ::-1]
    out[y0:y1, width - x1:width - x0] = patch
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('frames', help='папка кадров симулятора')
    parser.add_argument('--out', required=True)
    parser.add_argument('--glare', type=int, default=0, help='число бликов на кадр')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    names = sorted(n for n in os.listdir(args.frames) if n.lower().endswith(('.png', '.jpg')))
    for name in names:
        image = cv2.imread(os.path.join(args.frames, name), cv2.IMREAD_COLOR)
        cv2.imwrite(os.path.join(args.out, name), recolor(image, rng, args.glare))
    csv = os.path.join(args.frames, 'frames.csv')
    if os.path.exists(csv):
        with open(csv, encoding='utf-8') as src, \
                open(os.path.join(args.out, 'frames.csv'), 'w', encoding='utf-8') as dst:
            dst.write(src.read())
    print(f'{len(names)} кадров -> {args.out}')


if __name__ == '__main__':
    main()
