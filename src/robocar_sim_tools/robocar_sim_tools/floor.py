"""Блики и складки на полу: рисуются на карте пола и переносятся в кадр камеры."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov: float
    # Где камера: вперёд от оси колёс и вверх от пола, м.
    x: float
    z: float
    # Наклон вниз, рад.
    pitch: float


def rotation(roll, pitch, yaw):
    """Матрица поворота корпуса, порядок углов ZYX."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def ground_homography(pose, camera):
    """Матрица 3x3, которая переводит точку пола в пиксель кадра."""
    # Из точки (X, Y, 1) в мире получается (u, v, 1), умноженное на глубину.
    x, y, z, roll, pitch, yaw = pose
    body = rotation(roll, pitch, yaw)
    c, s = math.cos(camera.pitch), math.sin(camera.pitch)
    # Оси камеры в осях корпуса: вправо, вниз, вперёд.
    mount = np.array([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]])
    axes = body @ mount
    position = np.array([x, y, z]) + body @ np.array([camera.x, 0.0, camera.z])
    focal = camera.width / (2.0 * math.tan(camera.hfov / 2.0))
    intrinsic = np.array([[focal, 0.0, (camera.width - 1) / 2.0],
                          [0.0, focal, (camera.height - 1) / 2.0],
                          [0.0, 0.0, 1.0]])
    extrinsic = np.column_stack((axes.T[:, 0], axes.T[:, 1], -axes.T @ position))
    return intrinsic @ extrinsic


def below_horizon(pose, camera):
    """Маска пикселей ниже горизонта, то есть тех, где виден пол."""
    back = np.linalg.inv(ground_homography(pose, camera))
    u, v = np.meshgrid(np.arange(camera.width, dtype=np.float32),
                       np.arange(camera.height, dtype=np.float32))
    # Третья координата после обратного перевода — это 1 / глубина. У пола она положительная.
    return back[2, 0] * u + back[2, 1] * v + back[2, 2] > 0


def facing(yaw, direction, share):
    """Сила блика при таком курсе: 1 лицом к окнам, 1 - share спиной к ним."""
    return 1.0 - share + share * max(0.0, math.cos(yaw - direction))


class FloorMaps:
    """Карта бликов и складок на полу."""

    # Пол трассы — глянцевый баннер, в нём отражаются окна и лампы. Получаются большие пятна с
    # тёмными переплётами, длинные узкие полосы и тонкие яркие складки. От складок яркость пола
    # ещё и плавно меняется волнами.
    # Карта рисуется один раз при запуске, а в кадр переносится по позе робота. Поэтому блик
    # остаётся на своём месте пола, когда робот едет мимо.

    def __init__(self, rng, half=3.0, resolution=0.01, patches=14, stripes=8, folds=25,
                 direction=math.pi / 2):
        self.half = half
        self.resolution = resolution
        self.size = int(round(2 * half / resolution))
        self.rng = rng
        glare = np.zeros((self.size, self.size), np.float32)
        layer = np.zeros_like(glare)
        for _ in range(patches):
            center = rng.uniform(-0.8 * half, 0.8 * half, 2)
            length, width = rng.uniform(0.5, 1.3), rng.uniform(0.3, 0.7)
            angle = direction + rng.normal(0.0, 0.25)
            self.quad(layer, center, length, width, angle, rng.uniform(0.5, 1.0))
            # Переплёт окна — тёмная полоса поперёк пятна.
            offset = rng.uniform(-0.3, 0.3) * length
            bar = center + offset * np.array([math.cos(angle), math.sin(angle)])
            self.quad(layer, bar, rng.uniform(0.04, 0.07), width * 1.1, angle, 0.0)
        glare = np.maximum(glare, cv2.GaussianBlur(layer, (0, 0), 0.03 / resolution))
        layer[:] = 0
        for _ in range(stripes):
            center = rng.uniform(-0.8 * half, 0.8 * half, 2)
            self.quad(layer, center, rng.uniform(0.8, 2.0), rng.uniform(0.04, 0.10),
                      direction + rng.normal(0.0, 0.4), rng.uniform(0.6, 1.0))
        glare = np.maximum(glare, cv2.GaussianBlur(layer, (0, 0), 0.01 / resolution))
        layer[:] = 0
        creases = []
        for _ in range(folds):
            center = rng.uniform(-0.8 * half, 0.8 * half, 2)
            crease = (center, rng.uniform(0.3, 1.0), rng.uniform(0.010, 0.025),
                      rng.uniform(0.0, math.pi))
            creases.append(crease)
            self.quad(layer, *crease, rng.uniform(0.4, 0.9))
        glare = np.maximum(glare, cv2.GaussianBlur(layer, (0, 0), 0.005 / resolution))

        # Волны баннера: плавный шум двух размеров и тень рядом с каждой складкой.
        shade = np.zeros_like(glare)
        for cell, gain in ((0.40, 0.6), (0.12, 0.3)):
            count = max(2, int(round(2 * half / cell)))
            coarse = rng.normal(0.0, 1.0, (count, count)).astype(np.float32)
            shade += gain * cv2.resize(coarse, (self.size, self.size),
                                       interpolation=cv2.INTER_CUBIC)
        layer[:] = 0
        for center, length, width, angle in creases:
            side = 1.5 * width * np.array([-math.sin(angle), math.cos(angle)])
            self.quad(layer, center + side, length, 2 * width, angle, 1.0)
        shade -= 1.5 * cv2.GaussianBlur(layer, (0, 0), 0.01 / resolution)
        self.maps = np.dstack((np.clip(glare * 255.0, 0, 255),
                               np.clip(128.0 + 127.0 * shade / 1.5, 0, 255))).astype(np.uint8)
        # Из клетки карты в мир: X = col * res - half, Y = row * res - half.
        self.to_world = np.array([[resolution, 0.0, -half], [0.0, resolution, -half],
                                  [0.0, 0.0, 1.0]])
        self.grid = None

    def quad(self, layer, center, length, width, angle, level):
        """Закрасить повёрнутый прямоугольник, размеры в метрах."""
        c, s = math.cos(angle), math.sin(angle)
        corners = np.array([[-length, -width], [length, -width], [length, width],
                            [-length, width]]) / 2.0
        points = np.asarray(center) + corners @ np.array([[c, s], [-s, c]])
        pixels = np.rint((points + self.half) / self.resolution).astype(np.int32)
        cv2.fillConvexPoly(layer, pixels, float(level))

    def render(self, pose, camera):
        """Блики и складки в кадре и первая строка, где виден пол."""
        # Блики от 0 до 1, складки от -1 до 1.
        size = (camera.width, camera.height)
        to_image = ground_homography(pose, camera) @ self.to_world
        warped = cv2.warpPerspective(self.maps, to_image, size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 128))
        if self.grid is None or self.grid[0].shape != (camera.height, camera.width):
            self.grid = np.meshgrid(np.arange(camera.width, dtype=np.float32),
                                    np.arange(camera.height, dtype=np.float32))
        # Третья координата после обратного перевода — 1 / глубина. Пол дальше 10 м не нужен,
        # там он сливается в линию горизонта.
        back = np.linalg.inv(to_image)
        seen = back[2, 0] * self.grid[0] + back[2, 1] * self.grid[1] + back[2, 2] > 0.1
        rows = np.flatnonzero(seen.any(axis=1))
        top = int(rows[0]) if rows.size else camera.height
        glare = warped[..., 0].astype(np.float32) * (seen / 255.0)
        shade = (warped[..., 1].astype(np.float32) - 128.0) * (seen / 127.0)
        return glare, shade, top
