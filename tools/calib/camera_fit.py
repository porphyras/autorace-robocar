#!/usr/bin/env python3
"""Посчитать объектив, наклон и высоту камеры по кадрам заезда."""

# В зоне торможения пять жёлтых полосок, и их размеры известны: шаг 62.75 мм, длина 475 мм,
# толщина 13 мм. По ним находятся объектив и высота камеры. Объектив описывается формулой
# r = f * (a + k * a^3), где a — угол от оси.
# Наклон по полоскам виден плохо: от 0.09 до 0.13 рад ошибка почти одинаковая. Поэтому он
# выбирается по дороге: на прямой её ширина должна получаться одной и той же на любом расстоянии.
#
#   tools/calib/camera_fit.py ЗАПИСЬ --stripes 18.6 21.2 --straight 6.5 17
# ЗАПИСЬ — папка с кадрами f_*.jpg от tools/robot/fetch_runs.sh. Числа — секунды, они есть в
# именах кадров.
import argparse
import glob
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack  # noqa: E402
from robocar_perception import lane as detector  # noqa: E402
from robocar_perception.lens import rectify, rectify_maps  # noqa: E402

STEP, HALF, THICK = 0.06275, 0.2375, 0.013
CX, CY, HFOV = 319.5, 239.5, 2.0071286


def to_raw(u, v, lens):
    """Перевести точку выпрямленного кадра в точку исходного."""
    focal = 320.0 / np.tan(HFOV / 2)
    x, y = (u - CX) / focal, (v - CY) / focal
    radius = np.hypot(x, y) + 1e-9
    angle = np.arctan(radius)
    scale = lens[0] * (angle + lens[1] * angle ** 3) / radius
    return x * scale + CX, y * scale + CY


def ground(u, v, f, k, pitch, height):
    """Перевести точку исходного кадра в точку на полу: (вперёд, влево), м."""
    x, y = (u - CX) / f, (v - CY) / f
    radius = np.hypot(x, y) + 1e-9
    angle = radius.copy()
    for _ in range(12):
        angle -= (angle + k * angle ** 3 - radius) / (1 + 3 * k * angle ** 2)
    scale = np.tan(np.clip(angle, 0, 1.45)) / radius
    x, y = x * scale, y * scale
    cos, sin = np.cos(pitch), np.sin(pitch)
    forward = height * (cos - y * sin) / (y * cos + sin)
    return forward, -x * (cos * forward + sin * height)


def find_stripes(image, blue_gain):
    """Найти полоски в кадре, от ближней к дальней."""
    # Для каждой возвращаются столбцы, верхний и нижний край в них и концы полоски.
    img = image.astype(np.float32)
    yellow = np.minimum(img[..., 2], img[..., 1]) - img[..., 0] * blue_gain
    around = cv2.blur(yellow, (1, 121), borderType=cv2.BORDER_REPLICATE)
    mask = ((yellow > around + 12) & (yellow > 45)).astype(np.uint8)
    mask[:240] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 25), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = []
    for i in range(1, count):
        x, _, w, h, area = stats[i]
        if w < 260 or h > 75 or area < 400:
            continue
        cols = np.arange(x + 4, x + w - 4, 12)
        rows = [np.nonzero(labels[:, c] == i)[0] for c in cols]
        top = np.array([r.min() for r in rows], float)
        bottom = np.array([r.max() + 1 for r in rows], float)
        # Слишком тонкая полоска — блик, а наклонная — лента.
        if np.median(bottom - top) < 3 or abs(np.polyfit(cols, top, 1)[0]) > 0.08:
            continue
        ends = [(c, np.nonzero(labels[:, c + d] == i)[0].mean(), side)
                for c, d, side, inside in ((x, 1, 1, x > 4), (x + w, -2, -1, x + w < 636)) if inside]
        found.append((cols.astype(float), top, bottom, ends))
    return sorted(found, key=lambda s: -np.median(s[2]))


class Stripes:

    def __init__(self, frames):
        rows = []
        for i, stripes in enumerate(frames):
            for j, (cols, top, bottom, ends) in enumerate(stripes):
                rows += [(i, j, 0, u, v) for u, v in zip(cols[::3], top[::3])]
                rows += [(i, j, 1, u, v) for u, v in zip(cols[::3], bottom[::3])]
                rows += [(i, j, 2 if side > 0 else 3, u, v) for u, v, side in ends]
        data = np.array(rows, float)
        self.frame, self.stripe, self.kind = data[:, :3].astype(int).T
        self.u, self.v = data[:, 3], data[:, 4]
        self.frames = len(frames)

    def errors(self, f, k, pitch, height):
        """Насколько полоски не сходятся с известными размерами, в пикселях."""
        # Где стоял робот, неизвестно, поэтому его место в каждом кадре тоже подбирается.
        forward, left = ground(self.u, self.v, f, k, pitch, height)
        out = np.zeros(len(self.u))
        for i in range(self.frames):
            m = np.nonzero(self.frame == i)[0]
            x, y, kind, stripe = forward[m], left[m], self.kind[m], self.stripe[m]
            near = np.abs(self.u[m] - CX) < 120
            middle = np.array([np.median(x[(stripe == s) & (kind < 2) & near])
                               for s in range(stripe.max() + 1)])
            number = np.round((middle - middle[0]) / STEP)
            edge = kind < 2
            a, b = np.zeros((len(m), 3)), np.zeros(len(m))
            a[edge] = np.c_[np.ones(edge.sum()), np.zeros(edge.sum()), y[edge]]
            b[edge] = (x[edge] - number[stripe[edge]] * STEP
                       - np.where(kind[edge] == 0, THICK / 2, -THICK / 2))
            a[~edge] = np.c_[np.zeros((~edge).sum()), np.ones((~edge).sum()), -x[~edge]]
            b[~edge] = y[~edge] - np.where(kind[~edge] == 2, HALF, -HALF)
            pixels = np.where(edge, f * height / np.maximum(x, 0.1) ** 2,
                              0.5 * f / np.maximum(x, 0.1))
            weight = pixels.copy()
            for _ in range(6):
                pose = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)[0]
                error = (b - a @ pose) * pixels
                weight = pixels / np.sqrt(np.maximum(1, np.abs(error)))
            out[m] = error
        return np.nan_to_num(np.clip(out, -40, 40))

    def fit(self, pitch, start=(229.0, 0.45, 0.092)):
        """Подобрать объектив и высоту, если наклон известен."""
        def cost(r):
            return np.where(np.abs(r) < 1, 0.5 * r * r, np.abs(r) - 0.5).sum()

        def errors(q):
            return self.errors(q[0], q[1], pitch, q[2])
        q, lam, step = np.array(start), 1e-2, np.array([0.05, 1e-3, 1e-4])
        r = errors(q)
        for _ in range(30):
            jac = np.stack([(errors(q + step * (np.arange(3) == i)) - r) / step[i]
                            for i in range(3)], axis=1)
            w = 1 / np.maximum(1, np.abs(r))
            a, b = jac.T @ (jac * w[:, None]), jac.T @ (w * r)
            before = cost(r)
            for _ in range(7):
                trial = q - np.linalg.solve(a + lam * np.diag(np.diag(a)), b)
                error = errors(trial)
                if cost(error) < before:
                    q, r, lam = trial, error, lam / 6
                    break
                lam *= 6
            if before - cost(r) < 1e-4 * before:
                break
        return q, r


def road_width(pairs, f, k, pitch, height):
    """Измерить ширину дороги на разных расстояниях от робота."""
    widths = {}
    for ul, vl, ur, vr in pairs:
        (xl, yl), (xr, yr) = (ground(u, v, f, k, pitch, height) for u, v in ((ul, vl), (ur, vr)))
        one, zero = np.ones(len(xl)), np.zeros(len(xl))
        a = np.r_[np.c_[one, zero, xl], np.c_[zero, one, xr]]
        heading = np.arctan(np.linalg.lstsq(a, np.r_[yl, yr], rcond=None)[0][2])
        left = np.cos(heading) * yl - np.sin(heading) * xl
        right = np.cos(heading) * yr - np.sin(heading) * xr
        for near in np.arange(0.2, 0.85, 0.1):
            i, j = (xl >= near) & (xl < near + 0.1), (xr >= near) & (xr < near + 0.1)
            if i.any() and j.any():
                widths.setdefault(round(near + 0.05, 2), []).append(left[i].mean() - right[j].mean())
    return {d: float(np.median(w)) for d, w in sorted(widths.items()) if len(w) >= 10}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run')
    ap.add_argument('--stripes', nargs=2, type=float, required=True, metavar='С',
                    help='когда в кадре полосы зоны торможения')
    ap.add_argument('--straight', nargs=2, type=float, required=True, metavar='С',
                    help='когда робот едет по прямой')
    ap.add_argument('--calib', default=os.path.join(stack.ROOT, 'tools', 'robot', 'track.yaml'))
    ap.add_argument('--raw', action='store_true',
                    help='кадры не выпрямлены (lens_f: 0)')
    args = ap.parse_args()
    lane = stack.configs([stack.DEFAULT_CONFIG, args.calib])['lane']
    lens = stack.load_params([args.calib])['camera']
    lens = lens['lens_f'], lens['lens_k']
    maps = rectify_maps(640, 480, HFOV, *lens)
    names = sorted((float(re.search(r'f_([\d.]+)\.jpg$', p)[1]), p)
                   for p in glob.glob(os.path.join(args.run, 'f_*.jpg')))

    def pick(span, count):
        inside = [p for t, p in names if span[0] <= t <= span[1]]
        return [cv2.imread(p) for p in inside[::max(1, len(inside) // count)]]

    frames = []
    for image in pick(args.stripes, 25):
        stripes = find_stripes(image, lane.blue_gain)
        if len(stripes) >= 2:
            frames.append(stripes)
    if len(frames) < 5:
        sys.exit(f'полосы видны только в {len(frames)} кадрах, нужно хотя бы 5')
    points = Stripes(frames)
    if not args.raw:
        points.u, points.v = to_raw(points.u, points.v, lens)
    pairs = []
    for image in pick(args.straight, 60):
        found = detector.detect(rectify(image, maps) if args.raw else image, lane, None)
        if found.mode == 'pair' and len(found.pairs) >= 8:
            p = np.array(found.pairs, float)
            pairs.append((*to_raw(p[:, 0], p[:, 1], lens), *to_raw(p[:, 2], p[:, 3], lens)))
    print(f'полосы: {len(frames)} кадров, дорога: {len(pairs)} кадров')
    best = None
    for pitch in np.arange(0.06, 0.201, 0.02):
        q, r = points.fit(pitch)
        width = road_width(pairs, q[0], q[1], pitch, q[2])
        slope = np.polyfit(list(width), list(width.values()), 1)[0] if len(width) > 2 else np.nan
        print(f'наклон {pitch:.2f}: ошибка {np.median(np.abs(r)):.2f} пикс, f {q[0]:.1f}, '
              f'k {q[1]:.3f}, высота {q[2]:.4f}, дорога '
              + ' '.join(f'{w:.2f}' for w in width.values()) + f' м, наклон ширины {slope:+.3f}')
        if best is not None and best[1] * slope < 0:
            pitch = best[0] + (pitch - best[0]) * best[1] / (best[1] - slope)
            q, r = points.fit(pitch)
            print(f'\nширина одинакова при наклоне {pitch:.3f}, ошибка полос '
                  f'{np.median(np.abs(r)):.2f} пикс:\n  lens_f: {q[0]:.1f}\n  lens_k: {q[1]:.3f}\n'
                  f'  camera_pitch: {pitch:.3f}\n  camera_height: {q[2]:.3f}')
            return
        best = pitch, slope
    print('\nодинаковой ширины не нашлось: проверить, что --straight — прямая между двумя лентами')


if __name__ == '__main__':
    main()
