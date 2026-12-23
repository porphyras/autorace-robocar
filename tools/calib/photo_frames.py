"""Сделать из фото трассы кадры, как будто их сняла камера робота.

    python3 tools/calib/photo_frames.py track_photo.png --out ~/calib/photo_frames \\
        --points tools/calib/track_photo_points.yaml --pose finish_a -1.85 -1.74 0
Так можно проверить детекторы на настоящих цветах, пока нет записи с робота. Точно как с
камеры не получится: фото снято телефоном сверху, а над горизонтом просто синяя стена.
"""

import argparse
import math
import os

import cv2
import numpy as np
import yaml

# Камера как в robocar.yaml: сколько вперёд от оси колёс, высота, наклон вниз, угол обзора.
CAMERA = {'x': 0.06, 'height': 0.103, 'pitch': 0.20, 'hfov': 2.0071286}
# Синяя стена комнаты и светлое поле вокруг трассы, BGR.
WALL = (120, 80, 20)
FIELD = (175, 190, 200)


def homography(points):
    """По парам точек найти матрицу из координат трассы в пиксели фото."""
    world = np.float32([p['world'] for p in points])
    photo = np.float32([p['photo'] for p in points])
    matrix, _ = cv2.findHomography(world, photo, 0)
    return matrix


def render(photo, matrix, x, y, yaw, size=(640, 480), camera=CAMERA):
    """Нарисовать, что увидела бы камера, если робот стоит в (x, y) с курсом yaw."""
    width, height = size
    f = width / 2 / math.tan(camera['hfov'] / 2)
    u, v = np.meshgrid(np.arange(width, dtype=np.float32) + 0.5,
                       np.arange(height, dtype=np.float32) + 0.5)
    xn, yn = (u - width / 2) / f, (v - height / 2) / f
    c, s = math.cos(camera['pitch']), math.sin(camera['pitch'])
    down = s + c * yn
    floor = down > 1e-3
    t = np.where(floor, camera['height'] / np.maximum(down, 1e-3), 0.0)
    fwd, left = t * (c - s * yn), -t * xn
    cx, cy = x + camera['x'] * math.cos(yaw), y + camera['x'] * math.sin(yaw)
    gx = cx + fwd * math.cos(yaw) - left * math.sin(yaw)
    gy = cy + fwd * math.sin(yaw) + left * math.cos(yaw)
    pts = np.stack([gx, gy, np.ones_like(gx)], axis=-1) @ matrix.T
    map_x = (pts[..., 0] / pts[..., 2]).astype(np.float32)
    map_y = (pts[..., 1] / pts[..., 2]).astype(np.float32)
    image = cv2.remap(photo, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=FIELD)
    image[~floor] = WALL
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('photo')
    parser.add_argument('--points', required=True, help='YAML: список {world: [x, y], '
                        'photo: [u, v]} (не меньше 4 точек)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--pose', nargs=4, action='append', metavar=('NAME', 'X', 'Y', 'YAW'),
                        default=[], help='имя кадра и поза оси колёс')
    parser.add_argument('--size', nargs=2, type=int, default=(640, 480))
    args = parser.parse_args()
    photo = cv2.imread(args.photo, cv2.IMREAD_COLOR)
    with open(args.points, encoding='utf-8') as f:
        matrix = homography(yaml.safe_load(f)['points'])
    os.makedirs(args.out, exist_ok=True)
    for name, x, y, yaw in args.pose:
        image = render(photo, matrix, float(x), float(y), float(yaw), tuple(args.size))
        cv2.imwrite(os.path.join(args.out, f'{name}.png'), image)
        print(name)


if __name__ == '__main__':
    main()
