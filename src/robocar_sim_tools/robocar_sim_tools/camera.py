"""Помехи камеры: цвета настоящей трассы, блики, яркость, шум и размытие."""

import math

import cv2
import numpy as np
from robocar_sim_tools import floor

# Цвета поверхностей в симуляторе, BGR. Сняты с кадров камеры по всему кругу.
SIM_COLORS = {
    'asphalt': (105, 97, 90),
    'white': (245, 245, 245),
    'yellow': (42, 213, 248),
    'zone': (131, 144, 36),
    'brake': (83, 112, 130),
    'bay': (154, 110, 62),
    'island': (146, 144, 139),
    'outline': (40, 38, 38),
    'sky': (129, 118, 108),
}
# На эти цвета ложатся блики и складки. Обводки лент здесь нет: она того же цвета, что полосы
# на блоках стройки, и блик лёг бы на блоки.
FLOOR = tuple(name for name in SIM_COLORS if name not in ('sky', 'outline'))
# Какие цвета в кадре соседствуют. На их границах бывают сглаженные пиксели.
EDGES = (
    ('asphalt', 'white'), ('asphalt', 'yellow'), ('asphalt', 'zone'), ('asphalt', 'brake'),
    ('asphalt', 'bay'), ('asphalt', 'outline'), ('asphalt', 'sky'), ('white', 'outline'),
    ('white', 'zone'), ('white', 'bay'), ('white', 'sky'), ('yellow', 'outline'),
    ('yellow', 'brake'), ('yellow', 'zone'), ('yellow', 'sky'), ('island', 'outline'),
    ('island', 'sky'), ('island', 'bay'), ('zone', 'sky'), ('zone', 'brake'), ('brake', 'sky'),
    ('bay', 'sky'), ('outline', 'sky'),
)


def hsv_to_bgr(hsv):
    """Перевести цвет из HSV в BGR."""
    h, s, v = hsv
    pixel = np.uint8([[[int(round(h)) % 180, np.clip(round(s), 0, 255),
                        np.clip(round(v), 0, 255)]]])
    return cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


class Palette:
    """Таблица, по которой цвета симулятора меняются на цвета настоящей трассы."""

    # Все возможные цвета разбиты на ячейки по 4 уровня. Для ячейки ищется ближайший отрезок
    # между двумя соседними цветами из EDGES. На концах отрезка сами цвета, внутри сглаженная
    # граница между ними. Сдвиг вдоль отрезка меняется плавно, поэтому края лент после
    # перекраски остаются гладкими.
    # Цвета дальше 2 * tolerance от всех отрезков не меняются. Это блоки, светофор и стрела.

    def __init__(self, real_hsv=None, spread=(0.0, 0.0, 0.0), rng=None, tolerance=12.0,
                 bits=6):
        real_hsv = real_hsv or {}
        self.bits = bits
        self.cells = 1 << bits
        self.tolerance = tolerance
        names = list(SIM_COLORS)
        sim = np.array([SIM_COLORS[name] for name in names], np.float32)
        delta = np.zeros_like(sim)
        self.real_bgr = {}
        for i, name in enumerate(names):
            if real_hsv.get(name) is None:
                continue
            hsv = np.array(real_hsv[name], np.float32)
            if rng is not None:
                hsv = hsv + rng.uniform(-1.0, 1.0, 3) * np.array(spread, np.float32)
            self.real_bgr[name] = hsv_to_bgr(hsv)
            delta[i] = self.real_bgr[name] - sim[i]
        on_floor = np.array([name in FLOOR for name in names], np.float32)
        # Для пола нужна отдельная таблица без неба. Дальний асфальт светлее ближнего, по цвету
        # он между асфальтом и небом, и с общей таблицей перекрасился бы в синюю стену.
        self.shift, self.floor = self.table(names, sim, delta, on_floor, EDGES)
        ground = [edge for edge in EDGES if 'sky' not in edge]
        self.ground_shift, self.ground_floor = self.table(names, sim, delta, on_floor, ground)

    def table(self, names, sim, delta, on_floor, edges):
        """Для каждой ячейки цвета посчитать сдвиг и насколько это похоже на пол."""
        step = 256 >> self.bits
        levels = np.arange(self.cells, dtype=np.float32) * step + (step - 1) / 2
        grid = np.stack(np.meshgrid(levels, levels, levels, indexing='ij'), -1).reshape(-1, 3)
        best = np.full(len(grid), np.inf, np.float32)
        shift = np.zeros_like(grid)
        weight = np.zeros(len(grid), np.float32)
        used = set()
        for first, second in edges:
            i, j = names.index(first), names.index(second)
            used.update((i, j))
            axis = sim[j] - sim[i]
            t = np.clip(((grid - sim[i]) * axis).sum(axis=1) / (axis * axis).sum(), 0.0, 1.0)
            distance = np.linalg.norm(grid - sim[i] - t[:, None] * axis, axis=1)
            closer = distance < best
            t = t[closer, None]
            shift[closer] = (1 - t) * delta[i] + t * delta[j]
            weight[closer] = ((1 - t) * on_floor[i] + t * on_floor[j])[:, 0]
            best[closer] = distance[closer]
        # Ячейка с самим цветом симулятора получает точно его сдвиг, без соседей.
        for i in sorted(used):
            own = np.abs(grid - sim[i]).max(axis=1) <= step / 2
            shift[own], weight[own], best[own] = delta[i], on_floor[i], 0.0
        fade = np.clip(2.0 - best / self.tolerance, 0.0, 1.0)
        return np.rint(shift * fade[:, None]).astype(np.int16), weight * fade

    def index(self, image):
        """Номер ячейки цвета для каждого пикселя."""
        cut = 8 - self.bits
        b, g, r = (image[..., k].astype(np.int32) >> cut for k in range(3))
        return (b << (2 * self.bits)) | (g << self.bits) | r

    def recolor(self, image, index=None, ground=None):
        """Перекрасить кадр. ground — маска пикселей ниже горизонта."""
        index = self.index(image) if index is None else index
        shift = self.shift[index]
        if ground is not None:
            shift = np.where(ground[..., None], self.ground_shift[index], shift)
        return np.clip(image.astype(np.int16) + shift, 0, 255).astype(np.uint8)

    def floor_weight(self, image, index=None, ground=None):
        """Насколько пиксель похож на пол, от 0 до 1."""
        index = self.index(image) if index is None else index
        if ground is None:
            return self.floor[index]
        return np.where(ground, self.ground_floor[index], 0.0)


def tone_table(brightness=1.0, contrast=1.0, gamma=1.0, white_balance=(1.0, 1.0, 1.0)):
    """Таблица для cv2.LUT: гамма, яркость, баланс белого и контраст."""
    x = (np.arange(256) / 255.0) ** gamma
    table = np.empty((256, 1, 3), np.uint8)
    # white_balance задан как (R, G, B), а кадр в BGR.
    for channel, gain in enumerate(reversed(tuple(white_balance))):
        y = (x * brightness * gain - 0.5) * contrast + 0.5
        table[:, 0, channel] = np.clip(np.rint(y * 255.0), 0, 255)
    return table


class Noise:
    """Шум камеры. Кадры шума готовятся заранее, считать их каждый раз долго."""

    def __init__(self, rng, sigma, frames=6):
        self.rng = rng
        self.sigma = sigma
        self.frames = frames
        self.pool = None

    def apply(self, image):
        if self.pool is None or self.pool[0].shape != image.shape:
            self.pool = [np.rint(self.rng.normal(0.0, self.sigma, image.shape)).astype(np.int16)
                         for _ in range(self.frames)]
        noise = self.pool[self.rng.integers(self.frames)]
        # Кадр шума случайно сдвигается, чтобы не повторяться.
        rows, cols = self.rng.integers(image.shape[0]), self.rng.integers(image.shape[1])
        noise = np.roll(noise, (rows, cols), axis=(0, 1))
        return np.clip(image + noise, 0, 255).astype(np.uint8)


def tilt_homography(width, height, hfov, tilt):
    """Матрица, которая переводит кадр камеры, поднятой на tilt, в исходный кадр."""
    focal = width / (2 * math.tan(hfov / 2))
    camera = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])
    c, s = math.cos(tilt), math.sin(tilt)
    return camera @ np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]]) @ np.linalg.inv(camera)


class CameraPipeline:
    """Накладывает на кадр все помехи из профиля."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        real = cfg.real_colors() if cfg.palette else None
        self.palette = Palette(real, cfg.palette_spread, rng)
        self.recolor = cfg.palette
        self.maps = None
        if cfg.glare_strength > 0 or cfg.shade > 0:
            self.maps = floor.FloorMaps(rng, patches=cfg.glare_patches,
                                        stripes=cfg.glare_stripes, folds=cfg.glare_folds,
                                        direction=cfg.glare_direction)
        self.table = None
        if (cfg.brightness, cfg.contrast, cfg.gamma) != (1.0, 1.0, 1.0) or any(
                gain != 1.0 for gain in cfg.white_balance):
            self.table = tone_table(cfg.brightness, cfg.contrast, cfg.gamma, cfg.white_balance)
        self.noise = Noise(rng, cfg.noise) if cfg.noise > 0 else None

    def camera(self, width, height):
        cfg = self.cfg
        return floor.Camera(width, height, cfg.camera_hfov, cfg.camera_x, cfg.camera_height,
                            cfg.camera_pitch)

    def apply(self, image, pose=None):
        """Испортить кадр. Без позы (x, y, z, roll, pitch, yaw) блики и складки не рисуются."""
        cfg = self.cfg
        out = image
        height, width = image.shape[:2]
        camera = self.camera(width, height)
        draw = self.maps is not None and pose is not None
        if self.recolor or draw:
            index = self.palette.index(image)
            # Без позы считаем, что робот стоит ровно.
            ground = floor.below_horizon(pose or (0.0,) * 6, camera)
        if self.recolor:
            out = self.palette.recolor(image, index, ground)
        if draw:
            glare, shade, top = self.maps.render(pose, camera)
            if top < height:
                on_floor = self.palette.floor_weight(image[top:], index[top:], ground[top:])
                work = out[top:].astype(np.float32)
                if cfg.shade > 0:
                    work *= (1.0 + cfg.shade * on_floor * shade[top:])[..., None]
                if cfg.glare_strength > 0:
                    level = cfg.glare_strength * floor.facing(pose[5], cfg.glare_direction,
                                                              cfg.glare_directional)
                    color = np.array(cfg.glare_color, np.float32)
                    work += (level * on_floor * glare[top:])[..., None] * color
                out = out.copy() if out is image else out
                out[top:] = np.clip(work, 0, 255).astype(np.uint8)
        if self.table is not None:
            out = cv2.LUT(out, self.table)
        if cfg.camera_tilt != 0:
            # Сверху исходного кадра не хватает, там повторяется его край.
            out = cv2.warpPerspective(
                out, tilt_homography(width, height, cfg.camera_hfov, cfg.camera_tilt),
                (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
        if cfg.blur > 0:
            out = cv2.GaussianBlur(out, (0, 0), cfg.blur)
        if self.noise is not None:
            out = self.noise.apply(out)
        return out
