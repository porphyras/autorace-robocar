"""Калибровка камеры по шахматной доске 9x6 с клеткой 25 мм.

python3 cam_calib.py ПАПКА [ПАПКА2 ...] --ground ПАПКА_ПОЛ --ground-last N
По кадрам доски с разных сторон считает параметры объектива и пишет их в ~/camera_calib.yaml.
По последним N кадрам из ПАПКА_ПОЛ, где доска лежит на полу перед роботом, считает высоту
камеры и её наклон.
"""
import argparse, glob, math, os, sys
import numpy as np
import cv2

COLS, ROWS, SQ = 9, 6, 0.025
OBJ = np.zeros((ROWS * COLS, 3), np.float32)
OBJ[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQ
FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def detect(path):
    img = cv2.imread(path)
    if img is None:
        return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, (COLS, ROWS), FLAGS)
    if not ok:
        return gray.shape[::-1], None
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), CRIT)
    return gray.shape[::-1], corners


ap = argparse.ArgumentParser()
ap.add_argument('dirs', nargs='+')
ap.add_argument('--ground', required=True)
ap.add_argument('--ground-last', type=int, default=60)
ap.add_argument('--step', type=int, default=2)
args = ap.parse_args()

views = []
size = None
for d in args.dirs:
    files = sorted(glob.glob(os.path.join(d, '*.jpg')))[::args.step]
    found = 0
    for f in files:
        s, c = detect(f)
        size = size or s
        if c is not None:
            views.append((f, c))
            found += 1
    print(f'{d}: кадров {len(files)}, доска найдена в {found}')

# Одинаковые кадры калибровке не помогают. Поэтому они делятся по месту доски в кадре, её
# размеру и наклону, и от каждой группы берётся один.
picked = {}
for f, c in views:
    p = c.reshape(-1, 2)
    cx, cy = p.mean(axis=0)
    span = np.ptp(p[:, 0]) + np.ptp(p[:, 1])
    tilt = (p[COLS - 1, 1] - p[0, 1]) / max(1.0, np.ptp(p[:, 0]))
    key = (int(cx / size[0] * 8), int(cy / size[1] * 6), int(min(2, span / 250)), int(np.clip(tilt * 4 + 2, 0, 4)))
    picked.setdefault(key, (f, c))
sel = list(picked.values())
print(f'ракурсов для калибровки: {len(sel)}')
if len(sel) < 8:
    sys.exit('мало разных ракурсов')

obj = [OBJ for _ in sel]
img = [c for _, c in sel]
rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, None, None)
print(f'обычная модель: RMS {rms:.3f} px')
print('K =', np.round(K, 2).tolist())
print('D =', np.round(D.ravel(), 4).tolist())
hfov = 2 * math.degrees(math.atan(size[0] / 2 / K[0, 0]))
vfov = 2 * math.degrees(math.atan(size[1] / 2 / K[1, 1]))
print(f'угол обзора без учёта искажения: {hfov:.1f} x {vfov:.1f} град')

try:
    Kf = np.zeros((3, 3)); Df = np.zeros((4, 1))
    objf = [OBJ.reshape(-1, 1, 3).astype(np.float64) for _ in sel]
    imgf = [c.reshape(-1, 1, 2).astype(np.float64) for c in img]
    rmsf, Kf, Df, _, _ = cv2.fisheye.calibrate(
        objf, imgf, size, Kf, Df,
        flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    print(f'fisheye: RMS {rmsf:.3f} px, K = {np.round(Kf, 2).tolist()}, D = {np.round(Df.ravel(), 4).tolist()}')
except cv2.error as e:
    print('fisheye не сошёлся:', str(e).splitlines()[-1])

out = os.path.expanduser('~/camera_calib.yaml')
with open(out, 'w') as fh:
    fh.write('image_width: %d\nimage_height: %d\ncamera_name: robocar_camera\n' % size)
    fh.write('camera_matrix:\n  rows: 3\n  cols: 3\n  data: [%s]\n' % ', '.join('%.6f' % v for v in K.ravel()))
    fh.write('distortion_model: plumb_bob\n')
    fh.write('distortion_coefficients:\n  rows: 1\n  cols: 5\n  data: [%s]\n' % ', '.join('%.6f' % v for v in D.ravel()[:5]))
    fh.write('rectification_matrix:\n  rows: 3\n  cols: 3\n  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]\n')
    P = np.hstack([K, np.zeros((3, 1))])
    fh.write('projection_matrix:\n  rows: 3\n  cols: 4\n  data: [%s]\n' % ', '.join('%.6f' % v for v in P.ravel()))
print('записан', out)

# Высота и наклон камеры по кадрам, где доска лежит на полу.
files = sorted(glob.glob(os.path.join(args.ground, '*.jpg')))[-args.ground_last:]
res = []
for f in files:
    s, c = detect(f)
    if c is None:
        continue
    ok, r, t = cv2.solvePnP(OBJ, c, K, D)
    if not ok:
        continue
    R, _ = cv2.Rodrigues(r)
    cam = (-R.T @ t).ravel()          # где камера относительно доски, z = 0 — пол
    axis = R.T @ np.array([0, 0, 1.0])  # куда камера смотрит
    height = abs(cam[2])
    up = np.sign(cam[2])                # вверх — туда, где камера
    down_pitch = math.degrees(math.asin(np.clip(-axis[2] * up, -1, 1)))
    res.append((height, down_pitch, cam, axis, f))
if not res:
    sys.exit('в кадрах --ground доска не найдена')
h = np.median([r[0] for r in res])
pitch = np.median([r[1] for r in res])
cam = np.median(np.array([r[2] for r in res]), axis=0)
axis = np.median(np.array([r[3] for r in res]), axis=0)
# Расстояние по полу от камеры до углов доски. Его можно проверить рулеткой.
board_pts = OBJ[:, :2]
dists = np.linalg.norm(board_pts - cam[:2], axis=1)
print(f'кадров с доской на полу: {len(res)} из {len(files)}')
print(f'высота камеры над полом: {h * 1000:.0f} мм')
print(f'наклон оптической оси вниз: {pitch:.1f} град ({math.radians(pitch):.3f} рад)')
print(f'по полу до ближайшего угла доски: {dists.min() * 1000:.0f} мм, до дальнего: {dists.max() * 1000:.0f} мм')
