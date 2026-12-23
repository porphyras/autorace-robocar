"""Объезд блоков: путь между ними и команды, чтобы его держать."""

from dataclasses import dataclass
import math

import numpy as np
from robocar_lidar.blocks import block_centers, nominal_layout
from robocar_lidar.geometry import wrap


@dataclass(frozen=True)
class BlockPathConfig:
    """Форма змейки, скорости и коэффициенты."""

    # Сколько места оставлять между колесом и блоком, м. По нему считается амплитуда змейки
    # у каждого блока, когда расстановка уточнена по скану (amplitude тогда не нужна).
    pass_gap: float = 0.14
    # Если блоки стоят близко, робот даже на min_speed не успевает поворачивать по такой
    # змейке. Тогда амплитуда уменьшается до доли bend_share от посильной. 0 — не уменьшать.
    bend_share: float = 0.0
    # Но до блока всё равно должно остаться не меньше least_gap м.
    least_gap: float = 0.03
    # Если шаг между блоками меньше pivot_step м, вместо змейки едем по ломаной: по прямым
    # между блоками, с поворотами на месте напротив них. Так проход шире, и следующий блок
    # не попадает в коридор защиты. 0 — всегда змейка.
    pivot_step: float = 0.0
    # Наибольший наклон прямых (тангенс угла) и отход вершин от оси, м.
    pivot_slope: float = 0.84
    pivot_side: float = 0.17
    # Поворот на месте: коэффициент по ошибке курса и наименьшая скорость, рад/с.
    # Медленнее колёса не страгиваются.
    pivot_gain: float = 1.5
    pivot_turn: float = 0.4
    # С какой ошибкой курса поворот считаем законченным, рад.
    pivot_tolerance: float = 0.12
    # За сколько секунд до вершины начинать поворот.
    pivot_lead: float = 0.3
    # Полуширина робота по колёсам, м.
    robot_half_width: float = 0.108
    # Змейка, по которой едет ось колёс: амплитуда и сдвиг вершин от центров блоков, м.
    amplitude: float = 0.15
    phase: float = -0.02
    # Заход к первому блоку начинается там, где включилась станция. Если это место
    # неизвестно, берём entry_length м до первой вершины.
    entry_length: float = 0.60
    # Но начинаем не ближе min_entry м. Чем раньше робот отвернёт, тем дальше первый блок
    # от коридора защиты.
    min_entry: float = 0.25
    # После третьего блока плавно возвращаемся на ось за exit_length м и ещё exit_settle м
    # едем прямо, чтобы отдать управление без вращения.
    exit_length: float = 0.45
    exit_settle: float = 0.02
    # Обычная и наименьшая скорость объезда, м/с.
    speed: float = 0.10
    min_speed: float = 0.03
    # Пределы робота: скорость поворота, рад/с, и как быстро она набирается, рад/с^2.
    max_angular: float = 1.0
    angular_accel: float = 0.75
    # Какую долю этих пределов тратим на саму траекторию. Где она слишком крутая, робот едет
    # медленнее. Остаток идёт на исправление ошибок.
    path_share: float = 0.6
    # Запаздывание привода, с. Команду считаем для места, где робот окажется через это время.
    turn_lag: float = 0.2
    # Коэффициент по ошибке курса.
    heading_gain: float = 3.0
    # На каком расстоянии убираем уход вбок, м, и под каким наибольшим углом, рад.
    lookahead: float = 0.12
    max_approach: float = 0.7
    # Защитный останов срабатывает, если в коридоре впереди что-то ближе 0.35 м от лидара,
    # и дальше ждёт человека. Чтобы до этого не дошло, станция сбавляет ход уже
    # с corridor_slow м, а на corridor_stop м встаёт. corridor_stop = 0 — выключено.
    corridor_stop: float = 0.0
    corridor_slow: float = 0.45
    # Потом робот отворачивает от блока на месте, не медленнее corridor_turn рад/с.
    corridor_turn: float = 0.3
    # Между близкими блоками он так качался бы от одного к другому. Поэтому на одном месте
    # поворачивает не больше corridor_budget рад, а потом едет по траектории на min_speed.
    corridor_budget: float = 0.5


def quintic(t, length, begin, end):
    """Плавная кривая 5-й степени между двумя точками: y, y', y'' в точке t."""
    # begin и end — y, y', y'' на концах участка, length — его длина, t идёт от 0 до 1.
    # Производные берутся по x.
    c0, c1, c2 = begin[0], begin[1] * length, begin[2] * length ** 2 / 2
    h = end[0] - c0 - c1 - c2
    v = end[1] * length - c1 - 2 * c2
    a = end[2] * length ** 2 - 2 * c2
    c3, c4, c5 = 10 * h - 4 * v + a / 2, -15 * h + 7 * v - a, 6 * h - 3 * v + a / 2
    y = c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    dy = c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
    ddy = 2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
    return y, dy / length, ddy / length ** 2


def pivots(side, cfg, layout):
    """Вершины ломаной напротив блоков и наклоны двух прямых между ними."""
    s1, s2, *offsets = layout
    x = (0.0, s1, s1 + s2)
    inner = [s * side * (o - cfg.block_width / 2) for s, o in zip((1, -1, 1), offsets)]
    lines = []
    for i in range(2):
        # Проход между задним углом этого блока и передним углом следующего.
        length = x[i + 1] - x[i] - cfg.block_length
        width = inner[i + 1] - inner[i]
        steep = min(cfg.pivot_slope, 2 * cfg.pivot_side / (x[i + 1] - x[i]))
        slope = -math.copysign(min(steep, length / max(abs(width), 1e-3)), width)
        lines.append((slope, (inner[i] + inner[i + 1]) / 2 - slope * (x[i] + x[i + 1]) / 2))
    (k1, b1), (k2, b2) = lines
    middle = (b2 - b1) / (k1 - k2)
    return ((0.0, b1), (middle, k1 * middle + b1), (x[2], k2 * x[2] + b2)), (k1, k2)


def vertices(side, cfg, layout):
    """Вершины змейки у каждого блока, когда расстановка уточнена: x, y и y''."""
    s1, s2 = layout[:2]
    if min(s1, s2) < cfg.pivot_step:
        return [(x, y, 0.0) for x, y in pivots(side, cfg, layout)[0]]
    result = []
    for x, offset, sign, span in zip((0.0, s1, s1 + s2), layout[2:], (-side, side, -side),
                                     (s1, (s1 + s2) / 2, s2)):
        inner = offset - cfg.block_width / 2
        a = max(0.0, cfg.pass_gap + cfg.robot_half_width - inner)
        if cfg.bend_share > 0:
            able = cfg.bend_share * cfg.max_angular / cfg.min_speed * (span / math.pi) ** 2
            a = min(a, max(able, cfg.least_gap + cfg.robot_half_width - inner, 0.0))
        result.append((x + cfg.phase, sign * a, -sign * a * (math.pi / span) ** 2))
    return result


def path_end(cfg, layout=None):
    """Где по x робот снова на оси полосы."""
    s1, s2 = (nominal_layout(cfg) if layout is None else layout)[:2]
    return cfg.phase + s1 + s2 + cfg.exit_length


def path(x, side, cfg, entry=None, layout=None):
    """Траектория в точке x: смещение вбок, курс и кривизна."""
    # Заход от точки entry (x, y, наклон), змейка с вершинами напротив блоков и возврат на ось.
    # Между блоками это косинусоида, а заход, возврат и весь путь при уточнённой расстановке —
    # полиномы. На стыках совпадают смещение, наклон и кривизна, поэтому поворот нигде
    # не меняется рывком.
    a = -side * cfg.amplitude
    k = math.pi / cfg.block_spacing
    start = cfg.phase
    end = path_end(cfg, layout) - cfg.exit_length
    x0, y0, slope0 = entry if entry is not None else (start - cfg.entry_length, 0.0, 0.0)
    x0 = min(x0, start - cfg.min_entry)
    vertex = last = (a, 0.0, -a * k * k)
    if layout is not None:
        points = vertices(side, cfg, layout)
        vertex, last = ((y, 0.0, bend) for _, y, bend in (points[0], points[2]))
    if start <= x <= end and layout is not None:
        one, two = points[:2] if x < points[1][0] else points[1:]
        length = two[0] - one[0]
        y, dy, ddy = quintic((x - one[0]) / length, length, (one[1], 0.0, one[2]),
                             (two[1], 0.0, two[2]))
    elif start <= x <= end:
        u = k * (x - start)
        y, dy, ddy = a * math.cos(u), -a * k * math.sin(u), -a * k * k * math.cos(u)
    elif x0 < x < start:
        y, dy, ddy = quintic((x - x0) / (start - x0), start - x0, (y0, slope0, 0.0), vertex)
    elif x <= x0:
        y, dy, ddy = y0 + slope0 * (x - x0), slope0, 0.0
    elif end < x < end + cfg.exit_length:
        y, dy, ddy = quintic((x - end) / cfg.exit_length, cfg.exit_length, last,
                             (0.0, 0.0, 0.0))
    else:
        y, dy, ddy = 0.0, 0.0, 0.0
    return y, math.atan(dy), ddy / (1 + dy * dy) ** 1.5


def speed_limit(x, side, cfg, entry=None, step=0.02, layout=None):
    """С какой скоростью ехать в точке x, чтобы успевать поворачивать."""
    # Скорость поворота равна v * кривизна, а набирать её надо с ускорением
    # v^2 * (изменение кривизны на метр пути). Оба числа держим в пределах доли path_share
    # и смотрим ещё немного вперёд.
    turn = cfg.path_share * cfg.max_angular
    accel = cfg.path_share * cfg.angular_accel
    _, heading, curvature = path(x, side, cfg, entry, layout)
    limit = cfg.speed
    for i in (1, 2, 3):
        _, next_heading, ahead = path(x + i * step, side, cfg, entry, layout)
        change = abs(ahead - curvature) * math.cos(heading) / step
        if abs(curvature) * limit > turn:
            limit = turn / abs(curvature)
        if change * limit * limit > accel:
            limit = math.sqrt(accel / change)
        heading, curvature = next_heading, ahead
    return max(limit, cfg.min_speed)


def predict(pose, speed, rate, lag):
    """Где робот будет через lag секунд, если скорости не изменятся."""
    x, y, th = pose
    mid = th + rate * lag / 2
    return (x + speed * lag * math.cos(mid), y + speed * lag * math.sin(mid), th + rate * lag)


def steer(pose, side, cfg, speed=None, rate=0.0, entry=None, layout=None):
    """Команда (linear, angular), чтобы ехать по траектории из позы (x, y, th)."""
    # speed и rate — измеренные скорости хода и поворота (без speed берём его из настроек).
    # Команда дойдёт до колёс с задержкой, поэтому считаем её для места, где робот
    # к тому времени окажется.
    moving = cfg.speed if speed is None else max(speed, 0.0)
    x, y, th = predict(pose, moving, rate, cfg.turn_lag)
    y_ref, th_ref, curvature = path(x, side, cfg, entry, layout)
    cross = (y - y_ref) * math.cos(th_ref)
    approach = math.atan(cross / cfg.lookahead)
    approach = max(-cfg.max_approach, min(cfg.max_approach, approach))
    error = wrap(th_ref - approach - th)
    # Если курс сильно сбит, едем медленнее и сначала доворачиваем.
    linear = speed_limit(x, side, cfg, entry, layout=layout) * max(0.3, math.cos(error))
    # Скорость поворота меняется не быстрее angular_accel. Поэтому доворачиваем с такой
    # скоростью, чтобы успеть затормозить у нужного курса: v = sqrt(2 * a * ошибка).
    # Иначе робот проскочит его и начнёт качаться.
    spare = (1 - cfg.path_share) * cfg.angular_accel
    fix = min(cfg.heading_gain * abs(error), math.sqrt(2 * spare * abs(error)))
    angular = max(moving, linear) * curvature + math.copysign(fix, error)
    return linear, max(-cfg.max_angular, min(cfg.max_angular, angular))


class BlockDriver:
    """Ведёт робота по ломаной между близкими блоками и отворачивает от блока впереди."""

    def keep_clear(self, front, pose, command):
        """Притормозить и отвернуть от блока, пока не сработал защитный останов."""
        cfg = self.cfg
        linear, angular = command
        if front >= cfg.corridor_slow:
            if self.turning and front > cfg.corridor_slow + 0.05:
                self.note, self.turning = '', False
            return command
        share = max(0.0, (front - cfg.corridor_stop) / (cfg.corridor_slow - cfg.corridor_stop))
        if share > 0.0:
            return max(linear * share, min(linear, cfg.min_speed)), angular
        if self.turn_pose is None or math.dist(self.turn_pose[:2], pose[:2]) > 0.05:
            self.turn_pose, self.turned = pose, 0.0
        self.turned += abs(wrap(pose[2] - self.turn_pose[2]))
        self.turn_pose = (*self.turn_pose[:2], pose[2])
        # Смотрим, с какой стороны ближайший блок впереди, и отворачиваем в другую.
        centers = block_centers(self.side, cfg, self.layout) - pose[:2]
        forward = math.cos(pose[2]) * centers[:, 0] + math.sin(pose[2]) * centers[:, 1]
        left = math.cos(pose[2]) * centers[:, 1] - math.sin(pose[2]) * centers[:, 0]
        if self.turned > cfg.corridor_budget or forward.max() <= 0:
            return min(linear, cfg.min_speed), angular
        nearest = np.argmin(np.where(forward > 0, forward, np.inf))
        away = -math.copysign(1.0, left[nearest])
        self.note = f'блок {nearest + 1} в коридоре защиты, отворачиваю на месте'
        self.turning = True
        return 0.0, away * max(cfg.corridor_turn, away * angular)

    def broken_line(self, obs, pose, cfg):
        """Команда на ломаной; None на заходе и выходе, там едем по обычному пути."""
        points, slopes = pivots(self.side, cfg, self.layout)
        # Курс после каждой вершины: по первой прямой, по второй и дальше вдоль полосы.
        courses = [math.atan(slopes[0]), math.atan(slopes[1]), 0.0]
        x, y, th = pose
        if self.corner < 3 and not self.pivoting:
            arrive = 0.0 if self.corner == 0 else courses[self.corner - 1]
            left = (points[self.corner][0] - x) / math.cos(arrive)
            if left <= max(obs.speed, 0.0) * cfg.pivot_lead:
                self.pivoting = True
                self.corner += 1
        if self.pivoting:
            error = wrap(courses[self.corner - 1] - predict(pose, 0.0, obs.yaw_rate, 0.2)[2])
            if abs(error) > cfg.pivot_tolerance:
                rate = min(cfg.max_angular, max(cfg.pivot_turn, cfg.pivot_gain * abs(error)))
                return 0.0, math.copysign(rate, error)
            self.pivoting = False
        if self.corner in (0, 3):
            return None
        # Едем по прямой: держим курс и убираем уход вбок.
        k = slopes[self.corner - 1]
        px, py = points[self.corner - 1]
        x, y, th = predict(pose, max(obs.speed, 0.0), obs.yaw_rate, 0.3)
        cross = (y - py - k * (x - px)) * math.cos(courses[self.corner - 1])
        approach = max(-0.3, min(0.3, math.atan(cross / cfg.lookahead)))
        error = wrap(courses[self.corner - 1] - approach - th)
        turn = max(-cfg.max_angular, min(cfg.max_angular, cfg.heading_gain * error))
        return cfg.speed * max(0.6, math.cos(error)), turn
