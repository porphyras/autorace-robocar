"""Все параметры узла помех."""

from dataclasses import dataclass
import math

# Цвета настоящей трассы, сняты с фото. HSV как в OpenCV, H от 0 до 179.
REAL_HSV = {
    'asphalt': (107.0, 46.0, 94.0),
    'white': (12.0, 48.0, 206.0),
    'yellow': (21.0, 157.0, 230.0),
    'zone': (74.0, 90.0, 68.0),
    'brake': (17.0, 150.0, 78.0),
    'bay': (109.0, 126.0, 150.0),
    'island': (75.0, 6.0, 198.0),
    'outline': (110.0, 60.0, 45.0),
    'sky': (102.0, 155.0, 110.0),
}


@dataclass(frozen=True)
class Profile:
    seed: int = 1
    # Камера. Яркость — множитель, контраст считается от середины, баланс белого — (R, G, B).
    brightness: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    white_balance: tuple = (1.0, 1.0, 1.0)
    # Сигма шума в уровнях яркости и сигма размытия в пикселях.
    noise: float = 0.0
    blur: float = 0.0
    # Перекрасить кадр симулятора в цвета настоящей трассы.
    palette: bool = False
    # Насколько каждый цвет может случайно сдвинуться при запуске: H, S, V.
    palette_spread: tuple = (2.0, 12.0, 10.0)
    palette_asphalt: tuple = REAL_HSV['asphalt']
    palette_white: tuple = REAL_HSV['white']
    palette_yellow: tuple = REAL_HSV['yellow']
    palette_zone: tuple = REAL_HSV['zone']
    palette_brake: tuple = REAL_HSV['brake']
    palette_bay: tuple = REAL_HSV['bay']
    palette_island: tuple = REAL_HSV['island']
    palette_outline: tuple = REAL_HSV['outline']
    # Вместо серого неба симулятора рисовать синюю стену, как в комнате с трассой.
    palette_sky: bool = True
    palette_wall: tuple = REAL_HSV['sky']
    # Блики. Сила от 0 до 1 — какая доля glare_color прибавляется к кадру. Дальше число пятен
    # от окон, полос и складок на площадке 6 x 6 м.
    glare_strength: float = 0.0
    glare_color: tuple = (255.0, 250.0, 240.0)
    glare_patches: int = 14
    glare_stripes: int = 8
    glare_folds: int = 25
    # Окна стоят со стороны +y. glare_directional — какая часть блика видна, только если
    # смотреть на окна. 0 — блик одинаков с любой стороны.
    glare_direction: float = math.pi / 2
    glare_directional: float = 0.0
    # Насколько складки на полу меняют его яркость, доля.
    shade: float = 0.0
    # Где стоит камера. Нужно, чтобы нарисовать блики на полу в правильном месте кадра.
    camera_x: float = 0.06
    camera_height: float = 0.103
    camera_pitch: float = 0.20
    camera_hfov: float = 2.0071286
    # Насколько камера смотрит выше, чем в симуляторе, рад. На нашем роботе — на 0.08.
    camera_tilt: float = 0.0
    # Откуда брать положение робота: gazebo — точное из симулятора, odom — из одометрии.
    pose_source: str = 'gazebo'
    world: str = 'autorace_2026'
    model: str = 'robocar'
    # Лидар: сигма шума в метрах и доля пропавших точек.
    scan_sigma: float = 0.0
    scan_dropout: float = 0.0
    # Одометрия: во сколько раз врёт путь и как уходит курс, рад/с и рад/м.
    odom_scale: float = 1.0
    odom_yaw_drift: float = 0.0
    odom_yaw_per_meter: float = 0.0
    # Гироскоп: смещение нуля и шум, рад/с.
    gyro_bias: float = 0.0
    gyro_noise: float = 0.0
    # Добавочная задержка сообщений, с.
    delay_camera: float = 0.0
    delay_scan: float = 0.0
    delay_odom: float = 0.0
    delay_imu: float = 0.0

    def real_colors(self):
        """Во что перекрасить каждый цвет симулятора. None — не менять."""
        colors = {name: getattr(self, 'palette_' + name) for name in REAL_HSV if name != 'sky'}
        colors['sky'] = self.palette_wall if self.palette_sky else None
        return colors

    def validate(self):
        numbers = [v for v in vars(self).values() if isinstance(v, float)]
        numbers += [x for v in vars(self).values() if isinstance(v, tuple) for x in v]
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError('profile values must be finite')
        if not (0 < self.brightness <= 4 and 0 < self.contrast <= 4 and 0.2 <= self.gamma <= 5):
            raise ValueError('brightness, contrast must be in (0, 4], gamma in [0.2, 5]')
        if len(self.white_balance) != 3 or not all(0 < g <= 4 for g in self.white_balance):
            raise ValueError('white_balance must be three gains in (0, 4]')
        if not (0 <= self.noise <= 80 and 0 <= self.blur <= 10):
            raise ValueError('noise must be in [0, 80], blur in [0, 10]')
        for name, color in self.real_colors().items():
            if color is not None and (len(color) != 3 or not (
                    0 <= color[0] <= 179 and 0 <= color[1] <= 255 and 0 <= color[2] <= 255)):
                raise ValueError(f'palette color {name} must be HSV with H=0..179, S,V=0..255')
        if len(self.palette_spread) != 3 or min(self.palette_spread) < 0:
            raise ValueError('palette_spread must be three nonnegative numbers')
        if not (0 <= self.glare_strength <= 1 and 0 <= self.glare_directional <= 1
                and 0 <= self.shade <= 0.5 and len(self.glare_color) == 3):
            raise ValueError('glare_strength, glare_directional in [0, 1], shade in [0, 0.5]')
        if min(self.glare_patches, self.glare_stripes, self.glare_folds) < 0:
            raise ValueError('glare counts must be nonnegative')
        if not (0.02 < self.camera_height < 1 and 0 <= self.camera_pitch <= 0.8
                and 0.2 < self.camera_hfov < 2.6):
            raise ValueError('invalid camera calibration')
        if abs(self.camera_tilt) > 0.3:
            raise ValueError('camera_tilt must be in [-0.3, 0.3]')
        if self.pose_source not in ('gazebo', 'odom'):
            raise ValueError('pose_source must be gazebo or odom')
        if not (0 <= self.scan_sigma <= 0.5 and 0 <= self.scan_dropout <= 1):
            raise ValueError('scan_sigma must be in [0, 0.5], scan_dropout in [0, 1]')
        if not 0.5 <= self.odom_scale <= 1.5:
            raise ValueError('odom_scale must be in [0.5, 1.5]')
        if min(self.gyro_noise, self.delay_camera, self.delay_scan, self.delay_odom,
               self.delay_imu) < 0:
            raise ValueError('gyro_noise and delays must be nonnegative')
