from dataclasses import replace
import math

import cv2
import numpy as np
import pytest
from robocar_lidar import barrier
from robocar_mission import finish, gate, mission
from robocar_perception import finish_line, stop_line

CFG = gate.GateConfig()
ROAD = (92, 88, 86)
WHITE = (245, 245, 245)
RED = (25, 43, 132)
ORANGE = (10, 87, 245)
TEAL = (122, 140, 34)
# Цвета настоящей трассы (BGR) по фото: тёмно-синий асфальт, белая стоп-линия и белая лента.
REAL_ROAD = (94, 84, 77)
REAL_LINE = (235, 241, 244)
REAL_TAPE = (167, 178, 206)


def to_pixel(forward, lateral, cfg=CFG, width=640, height=480):
    f = stop_line.focal(width, cfg)
    c, s = math.cos(cfg.camera_pitch), math.sin(cfg.camera_pitch)
    depth = c * forward + s * cfg.camera_height
    return (width / 2 + f * lateral / depth,
            height / 2 + f * (c * cfg.camera_height - s * forward) / depth)


def road(*quads, ground=ROAD, paint=WHITE):
    """Кадр с дорогой и белыми фигурами на полу; их углы — (вперёд, вбок), м."""
    image = np.full((480, 640, 3), ground, np.uint8)
    for quad in quads:
        pts = np.array([to_pixel(f, la) for f, la in quad]) * 16
        cv2.fillPoly(image, [np.round(pts).astype(np.int32)], paint, shift=4)
    return image


def band(near, far, left=-0.16, right=0.16):
    return ((near, left), (near, right), (far, right), (far, left))


def tilted(near, angle, thick=0.04, half=0.18):
    """Линия поперёк дороги, повёрнутая на angle рад; near — дальность до неё по оси."""
    t = math.tan(angle)
    return ((near - half * t, -half), (near + half * t, half),
            (near + thick + half * t, half), (near + thick - half * t, -half))


def brighter(image, gain):
    return np.clip(image.astype(float) * gain, 0, 255).astype(np.uint8)


def glare(image, row, col, sy, sx, amp=180):
    """Добавить на кадр мягкое пятно блика."""
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    spot = amp * np.exp(-0.5 * (((yy - row) / sy) ** 2 + ((xx - col) / sx) ** 2))
    return np.clip(image + spot[..., None], 0, 255).astype(np.uint8)


def ground_band(image, near, far, amp, blur=0.0, mullions=0):
    """Добавить отражение окна: яркую полосу поперёк дороги с переплётами."""
    layer = np.zeros(image.shape[:2], np.float32)
    top, bottom = to_pixel(far, 0.0)[1], to_pixel(near, 0.0)[1]
    layer[int(top):int(math.ceil(bottom))] = 1.0
    if mullions:
        layer[:, ::mullions] = 0.0
        layer[:, 1::mullions] = 0.0
        layer[:, 2::mullions] = 0.0
    if blur:
        layer = cv2.GaussianBlur(layer, (0, 0), blur)
    return np.clip(image + amp * layer[..., None], 0, 255).astype(np.uint8)


@pytest.mark.parametrize('near', [0.12, 0.30, 0.55, 0.80])
def test_stop_line_distance(near):
    d = stop_line.stop_line_distance(road(band(near, near + 0.04)), CFG)
    assert d == pytest.approx(near, abs=0.02)


def test_nearest_of_two_lines():
    lines = stop_line.stop_lines(road(band(0.6, 0.64), band(0.3, 0.34)), CFG)
    assert [d for d, _ in lines] == pytest.approx([0.3, 0.6], abs=0.02)


@pytest.mark.parametrize('quad', [
    band(0.3, 0.34, -0.06, 0.06),  # надпись «СТОП», она короче линии
    band(0.3, 0.6),  # широкое белое пятно, а не линия
    ((0.1, 0.18), (0.1, 0.21), (0.9, 0.21), (0.9, 0.18)),  # лента вдоль дороги
    ((0.2, -0.3), (0.23, -0.3), (0.7, 0.3), (0.67, 0.3)),  # косая лента на повороте
    tilted(0.4, 0.45),  # линия, повёрнутая на 26 градусов
])
def test_not_a_stop_line(quad):
    assert stop_line.stop_line_distance(road(quad), CFG) is None


def test_line_out_of_range_is_ignored():
    assert stop_line.stop_line_distance(road(band(1.2, 1.24)), CFG) is None


@pytest.mark.parametrize('angle', [-0.15, 0.1, 0.18])
def test_slightly_tilted_line(angle):
    d = stop_line.stop_line_distance(road(tilted(0.45, angle)), CFG)
    assert d == pytest.approx(0.45, abs=0.03)


@pytest.mark.parametrize('gain', [0.5, 0.7, 1.0, 1.3, 1.6])
@pytest.mark.parametrize('ground, paint', [(ROAD, WHITE), (REAL_ROAD, REAL_LINE),
                                           (REAL_ROAD, REAL_TAPE)])
def test_line_under_other_light_and_palette(gain, ground, paint):
    # Белое ищем не по самой яркости, а в сравнении с асфальтом перед роботом.
    image = brighter(road(band(0.5, 0.54), ground=ground, paint=paint), gain)
    assert stop_line.stop_line_distance(image, CFG) == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize('row, col, sy, sx', [
    (300, 320, 6, 160),  # по форме как линия, но края мягкие
    (260, 300, 4, 200),
    (380, 320, 12, 250),  # широкое пятно у робота
    (225, 320, 3, 300),   # у горизонта
])
@pytest.mark.parametrize('ground', [ROAD, REAL_ROAD])
def test_soft_glare_is_not_a_line(row, col, sy, sx, ground):
    image = glare(np.full((480, 640, 3), ground, np.uint8), row, col, sy, sx)
    assert stop_line.stop_lines(image, CFG) == []


@pytest.mark.parametrize('blur', [2.0, 3.0])
def test_window_reflection_band_is_not_a_line(blur):
    # Отражение окна похоже на линию, но края у него размытые.
    image = ground_band(np.full((480, 640, 3), REAL_ROAD, np.uint8), 0.35, 0.40, 170, blur,
                        mullions=40)
    assert stop_line.stop_lines(image, CFG) == []


def test_line_still_found_with_glare_nearby():
    image = road(band(0.5, 0.54), ground=REAL_ROAD, paint=REAL_LINE)
    image = glare(image, 400, 200, 10, 120)
    image = glare(image, 330, 500, 5, 90, amp=120)
    assert stop_line.stop_line_distance(image, CFG) == pytest.approx(0.5, abs=0.02)


def test_folds_are_not_a_line():
    image = np.full((480, 640, 3), REAL_ROAD, np.uint8)
    xs = np.arange(640)
    for row, period, amp in ((300, 60.0, 12.0), (350, 90.0, 20.0), (260, 45.0, 6.0)):
        ys = (row + amp * np.sin(xs / period)).astype(int)
        for dy in range(3):
            image[ys + dy, xs] = REAL_LINE
    assert stop_line.stop_lines(image, CFG) == []


def upright(image, left, right, top, bottom, color=RED):
    """Нарисовать высокий предмет; left и right — его края на уровне горизонта."""
    f = stop_line.focal(640, CFG)
    vanish = 240 + f / math.tan(CFG.camera_pitch)
    horizon = 240 - f * math.tan(CFG.camera_pitch)

    def x(u, v):
        return 320 + (u - 320) * (vanish - v) / (vanish - horizon)
    pts = [(x(left, top), top), (x(right, top), top), (x(right, bottom), bottom),
           (x(left, bottom), bottom)]
    cv2.fillConvexPoly(image, np.round(np.array(pts) * 16).astype(np.int32), color, shift=4)
    return image


def boom_frame(closed, image=None):
    image = np.full((480, 640, 3), ROAD, np.uint8) if image is None else image
    if closed:
        image[212:222, 280:380] = RED  # полосы опущенной стрелы чуть ниже горизонта
    else:
        image[60:190, 420:432] = RED  # поднятая стрела справа, выше горизонта
    return image


def state_of(image):
    return stop_line.boom_state(stop_line.boom_pixels(image, CFG), CFG)


def test_boom_states():
    assert state_of(boom_frame(True)) == barrier.CLOSED
    assert state_of(boom_frame(False)) == stop_line.OPEN
    view = stop_line.boom_pixels(np.full((480, 640, 3), ROAD, np.uint8), CFG)
    assert (view.down, view.up, view.bottom) == (0, 0, None)
    assert stop_line.boom_state(view, CFG) is None


def test_striped_boom_with_flag_is_closed():
    # Три красные полосы с белым между ними и флажок на конце, он заходит за горизонт.
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[214:220, 250:400] = WHITE
    for left in (262, 312, 362):
        image[214:220, left:left + 22] = RED
    image[180:220, 240:250] = RED
    view = stop_line.boom_pixels(image, CFG)
    assert stop_line.boom_state(view, CFG) == barrier.CLOSED
    assert 0.2 < view.width < 0.4


def test_low_flag_alone_is_not_an_open_boom():
    # Робот ещё в шпильке: полосы стрелы сбоку, а флажок виден чуть выше горизонта.
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[185:199, 40:52] = RED
    assert state_of(image) is None


def test_red_off_the_lane_is_not_a_closed_boom():
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[230:260, 0:60] = RED
    assert stop_line.boom_pixels(image, CFG).down == 0


@pytest.mark.parametrize('color', [RED, ORANGE])
def test_tall_objects_are_not_a_closed_boom(color):
    # Блоки стройки и люди выше камеры, поэтому в кадре они пересекают горизонт.
    image = np.full((480, 640, 3), ROAD, np.uint8)
    upright(image, 300, 330, 170, 235, color)  # блок высотой 0.2 м в 1.5 м от камеры
    upright(image, 360, 380, 90, 260, color)   # человек
    upright(image, 40, 80, 150, 290, color)    # человек сбоку: рёбра в кадре наклонены
    upright(image, 560, 600, 170, 250, color)  # блок с другой стороны
    view = stop_line.boom_pixels(image, CFG)
    assert view.down == 0 and stop_line.boom_state(view, CFG) != barrier.CLOSED


def test_person_behind_boom_with_floor_between_keeps_it_closed():
    image = boom_frame(True)
    upright(image, 300, 340, 60, 208)  # ноги человека за стрелой кончаются выше неё в кадре
    assert state_of(image) == barrier.CLOSED


def test_boom_hidden_by_person_is_not_open():
    # Человек в красном загородил опущенную стрелу. Её не видно, но она не поднята.
    image = upright(np.full((480, 640, 3), ROAD, np.uint8), 270, 390, 60, 300)
    view = stop_line.boom_pixels(image, CFG)
    assert stop_line.boom_state(view, CFG) == stop_line.OPEN  # по одному кадру не отличить
    assert stop_line.boom_state(view, CFG, cols=(280, 380)) is None
    raised = stop_line.boom_pixels(boom_frame(False), CFG)
    assert stop_line.boom_state(raised, CFG, cols=(280, 380)) == stop_line.OPEN


def test_person_beside_closed_boom_does_not_hide_it():
    image = upright(boom_frame(True), 420, 450, 60, 300)  # судья в красном у стрелы
    assert state_of(image) == barrier.CLOSED


def test_raised_boom_with_person_at_its_foot_opens():
    image = upright(boom_frame(False), 200, 230, 150, 320)  # человек выше камеры
    assert state_of(image) == stop_line.OPEN


def test_camera_noise_on_brown_zone_is_not_a_closed_boom():
    # Тёмно-коричневая зона торможения. Из-за шума камеры отдельные пиксели выходят красными.
    rng = np.random.default_rng(3)
    brown = cv2.cvtColor(np.uint8([[[17, 150, 78]]]), cv2.COLOR_HSV2BGR)[0, 0]
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[205:260] = brown
    noisy = np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    assert stop_line.red_mask(noisy, CFG)[205:260].sum() > 30  # отдельные красные пиксели есть
    assert state_of(noisy) is None
    boom = np.clip(boom_frame(True) + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    assert state_of(boom) == barrier.CLOSED


def test_small_red_spot_is_not_a_closed_boom():
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[250:262, 310:322] = RED  # узкое красное пятно на полу
    assert state_of(image) is None


def test_line_distance_from_boom_row():
    # Стрела в 0.55 м от камеры, значит, линия ближе на line_to_boom.
    depression = math.atan((CFG.camera_height - CFG.boom_bottom) / 0.55)
    row = 240 + stop_line.focal(640, CFG) * math.tan(depression - CFG.camera_pitch)
    d = stop_line.boom_line_distance(int(row), 480, 640, CFG)
    assert d == pytest.approx(0.55 - CFG.line_to_boom, abs=0.02)


class FakeGate(gate.GateStation):
    """Вместо кадра получает готовый ответ: линия, стрела и где линия по стреле."""

    def measure(self, image):
        line, state, by_boom = image
        return ([] if line is None else [line]), state, by_boom


class Run:
    """Гоняет станцию по шагам: помнит путь и время, а кадры уже готовые."""

    def __init__(self, station, path=0.0):
        self.station, self.path, self.t = station, path, 0.0

    def obs(self, frame, linear=0.09, angular=0.1):
        self.t += 0.1
        return mission.Observation(now=self.t, path=self.path, speed=0.0, lane_linear=linear,
                                   lane_angular=angular, image=frame, image_stamp=self.t)

    def start(self, frame, advance=0.0):
        self.path += advance
        return self.station.should_start(self.obs(frame))

    def step(self, frame, advance=0.0, path=None, **kwargs):
        self.path = self.path + advance if path is None else path
        return self.station.step(self.obs(frame, **kwargs))

    def line(self, at, state=None, advance=0.05):
        """Кадр с линией на пути at после того, как робот проехал advance."""
        self.path += advance
        return at - self.path, state, None


def test_gate_starts_on_confirmed_near_line_only():
    run = Run(FakeGate(CFG))
    assert not run.start((1.2, None, None))
    # Линии на пути 0.95 верим, только когда робот проехал confirm_travel.
    results = [run.station.should_start(run.obs(run.line(0.95))) for _ in range(4)]
    assert results == [False, False, False, True]
    assert run.station.line_path == pytest.approx(0.95)


def test_glare_moving_with_robot_is_not_confirmed():
    run = Run(FakeGate(CFG))
    for _ in range(30):
        assert not run.start((0.5, None, None), advance=0.03)
    assert run.station.confirmed is None


def test_glare_drifting_slower_than_robot_is_not_confirmed():
    # Отражение далёкого окна приближается в десять раз медленнее, чем едет робот.
    run = Run(FakeGate(CFG))
    for i in range(30):
        assert not run.start((0.6 - 0.003 * i, None, None), advance=0.03)


def test_line_seen_while_turning_is_not_confirmed():
    # В шпильке поперёк дороги лежит полоса блика, и вместе с роботом она не едет.
    run = Run(FakeGate(CFG))
    for i in range(10):
        run.path += 0.03
        obs = run.obs((0.9 - run.path, None, None))
        obs.yaw = 0.06 * i
        assert not run.station.should_start(obs)
    assert run.station.confirmed is None


def test_line_seen_from_standstill_is_not_confirmed():
    run = Run(FakeGate(CFG))
    for _ in range(10):
        assert not run.start((0.5, None, None))


def test_line_with_glare_flicker_is_confirmed():
    # Линию иногда закрывает блик, а иногда её просто не находим.
    run = Run(FakeGate(CFG))
    starts = []
    for seen in ('line', 'glare', 'line', 'none', 'line', 'line'):
        frame = run.line(0.9, advance=0.03)
        if seen != 'line':
            frame = (0.3 if seen == 'glare' else None, None, None)
        starts.append(run.station.should_start(run.obs(frame)))
    assert starts == [False] * 5 + [True]
    assert run.station.line_path == pytest.approx(0.9)


def test_gate_starts_on_closed_boom():
    run = Run(FakeGate(CFG))
    assert not run.start((None, barrier.CLOSED, None))
    assert run.start((None, barrier.CLOSED, None))


def started(run, line=10.6):
    """Подъехать к линии на пути line, пока станция не начнётся."""
    run.path = line - 0.75
    for _ in range(10):
        if run.station.should_start(run.obs(run.line(line, None, 0.03))):
            return
    raise AssertionError('станция не началась')


def test_gate_stops_before_line_waits_and_passes():
    # Линия на пути 10.6, робот должен встать за stop_gap до неё.
    run = Run(FakeGate(CFG))
    started(run)
    assert run.step(run.line(10.6, barrier.CLOSED, 0.01)) == (0.08, 0.1)  # подъезжаем медленнее
    assert run.step(run.line(10.6, barrier.CLOSED, 0.3)) == (0.08, 0.1)
    stop = 10.6 - CFG.stop_gap + 0.005
    assert run.step((10.6 - stop, barrier.CLOSED, None), path=stop) == (0.0, 0.0)
    for _ in range(30):
        assert run.step((10.6 - stop, barrier.CLOSED, None)) == (0.0, 0.0)
    for _ in range(CFG.open_frames - 1):
        assert run.step((10.6 - stop, stop_line.OPEN, None)) == (0.0, 0.0)
    assert run.step((10.6 - stop, stop_line.OPEN, None)) == (0.09, 0.1)
    # Под стрелой её не видно. Едем, пока не окажемся на pass_distance за линией.
    end = 10.6 + CFG.pass_distance
    assert run.step((None, None, None), path=end - 0.01) == (0.09, 0.1)
    assert run.step((None, None, None), path=end + 0.01) is None


def test_glare_nearer_than_line_does_not_move_the_stop():
    run = Run(FakeGate(CFG))
    started(run)
    # Блик едет вместе с роботом в 0.3 м впереди, точка остановки не меняется.
    for _ in range(10):
        run.step((0.3, barrier.CLOSED, None), advance=0.01)
    assert run.station.line_path == pytest.approx(10.6)
    assert run.station.phase == gate.APPROACH


class TwoLines(gate.GateStation):
    """Вместо кадра получает путь робота, места линий и видна ли стрела."""

    def measure(self, image):
        here, spots, boom = image
        lines = [p - here for p in spots if 0.1 < p - here < CFG.line_max_distance]
        boom_at = 10.6 + CFG.line_to_boom - here
        if boom and boom_at < 2.5:
            return lines, barrier.CLOSED, boom_at - CFG.line_to_boom
        return lines, None, None


def drive(station, frames_path, spots, boom=True, speed_step=0.02):
    """Ехать, пока станция не остановит робота, и вернуть путь до остановки."""
    t, path = 0.0, frames_path
    started = False
    for _ in range(400):
        t += 0.1
        obs = mission.Observation(now=t, path=path, lane_linear=0.2, lane_angular=0.0,
                                  image=(path, spots, boom), image_stamp=t)
        if not started:
            started = station.should_start(obs)
            path += speed_step
            continue
        v, _ = station.step(obs)
        if v == 0.0 and station.phase == gate.WAIT:
            return path
        path += speed_step
    return None


def test_glare_stripe_before_line_is_ignored_while_boom_is_seen():
    # За 0.4 м до линии лежит полоса блика и вместе с роботом не едет.
    stop = drive(TwoLines(CFG), 9.2, [10.2, 10.6])
    assert stop == pytest.approx(10.6 - CFG.stop_gap, abs=0.03)


def test_stopped_at_false_line_moves_on_when_boom_shows_it_is_further():
    station = TwoLines(CFG)
    # Из поворота стрелы не видно, поэтому встаём у блика на 10.0.
    stop = drive(station, 9.2, [10.0], boom=False)
    assert stop == pytest.approx(10.0 - CFG.stop_gap, abs=0.03)
    # Стрела показалась, и по ней линия на 10.6. Подъезжаем туда.
    t, path = 100.0, stop
    for _ in range(200):
        t += 0.1
        obs = mission.Observation(now=t, path=path, lane_linear=0.2, lane_angular=0.0,
                                  image=(path, [10.0, 10.6], True), image_stamp=t)
        v, _ = station.step(obs)
        if v == 0.0 and station.phase == gate.WAIT and path > stop + 0.1:
            break
        path += v * 0.1
    assert path == pytest.approx(10.6 - CFG.stop_gap, abs=0.03)


def test_open_boom_on_approach_means_no_stop():
    run = Run(FakeGate(CFG))
    started(run)
    commands = [run.step(run.line(10.6, stop_line.OPEN, 0.05)) for _ in range(10)]
    assert all(c in ((0.09, 0.1), (0.08, 0.1)) for c in commands)
    assert commands[-1] == (0.09, 0.1)


def test_open_boom_without_confirmed_line_does_not_pass():
    # Красное наверху видно раньше линии. Это может быть человек, а стрела ещё опущена.
    run = Run(FakeGate(CFG))
    run.start((None, barrier.CLOSED, 0.9))
    run.start((None, barrier.CLOSED, 0.9))
    for _ in range(10):
        run.step((None, stop_line.OPEN, None), advance=0.01)
    assert run.station.phase == gate.APPROACH


def test_red_above_horizon_far_from_line_does_not_count_as_open():
    run = Run(FakeGate(CFG))
    for _ in range(10):
        run.start((None, stop_line.OPEN, None), advance=0.03)  # человек в красном, линии нет
    started(run)
    assert run.step(run.line(10.6, stop_line.OPEN, 0.03)) == (0.08, 0.1)
    assert run.station.phase == gate.APPROACH


def test_flicker_does_not_open_and_closed_again_stops():
    run = Run(FakeGate(CFG))
    started(run)
    stop = 10.6 - CFG.stop_gap
    assert run.step((0.15, barrier.CLOSED, None), path=stop) == (0.0, 0.0)
    for state in (stop_line.OPEN,) * 2 + (None,) + (stop_line.OPEN,) * 4:
        assert run.step((0.15, state, None)) == (0.0, 0.0)
    assert run.step((0.15, stop_line.OPEN, None)) == (0.09, 0.1)
    assert run.step((None, barrier.CLOSED, None), advance=0.05) == (0.0, 0.0)


def test_same_frame_is_counted_once():
    run = Run(FakeGate(CFG))
    started(run)
    run.step((0.15, barrier.CLOSED, None), path=10.6 - CFG.stop_gap)
    obs = run.obs((0.15, stop_line.OPEN, None))
    for _ in range(10):
        assert run.station.step(obs) == (0.0, 0.0)


def test_lane_lost_on_approach_stops():
    run = Run(FakeGate(CFG))
    started(run)
    # Полосы нет: вперёд не едем, можно только поворачивать в поисках полосы.
    linear, _ = run.step(run.line(10.6, barrier.CLOSED, 0.0), linear=0.0)
    assert linear == 0.0


def test_boom_estimate_used_until_line_is_confirmed():
    run = Run(FakeGate(CFG))
    run.start((None, barrier.CLOSED, 0.9))
    assert run.start((None, barrier.CLOSED, 0.9))
    assert run.station.line_path == pytest.approx(0.9)
    for _ in range(4):
        run.step(run.line(0.75, barrier.CLOSED, 0.03))
    run.step((None, barrier.CLOSED, 0.2))  # линия подтверждена, оценка по стреле не нужна
    assert run.station.line_path == pytest.approx(0.75)


def test_no_boom_at_line_rearms_and_finds_the_gate_later():
    run = Run(FakeGate(CFG))
    started(run, line=5.0)
    run.step((None, None, None), path=5.0 - CFG.stop_gap)
    assert run.station.phase == gate.WAIT
    waited = 0.0
    while run.step((0.17, None, None)) == (0.0, 0.0):
        waited += 0.1
    # Стрелы так и не было, едем дальше по полосе.
    assert waited == pytest.approx(CFG.blind_wait, abs=0.15)
    assert run.station.phase == gate.SEEK
    # На ту же линию второй раз не реагируем, а настоящий шлагбаум дальше находим.
    assert run.step(run.line(5.0, None, 0.05)) == (0.09, 0.1)
    run.path = 6.0
    for _ in range(6):
        command = run.step(run.line(6.7, barrier.CLOSED, 0.03))
    assert run.station.phase == gate.APPROACH and command == (0.08, 0.1)
    assert run.station.line_path == pytest.approx(6.7)


def test_rearmed_gate_gives_up_after_rearm_path():
    run = Run(FakeGate(CFG))
    started(run, line=5.0)
    run.step((None, None, None), path=5.0 - CFG.stop_gap)
    for _ in range(int(CFG.blind_wait / 0.1) + 1):
        run.step((None, None, None))
    assert run.station.phase == gate.SEEK
    assert run.step((None, None, None), advance=CFG.rearm_path - 0.05) == (0.09, 0.1)
    assert run.step((None, None, None), advance=0.1) is None


def test_closed_boom_at_line_waits_without_limit():
    run = Run(FakeGate(CFG))
    started(run)
    run.step((0.15, barrier.CLOSED, None), path=10.6 - CFG.stop_gap)
    for _ in range(int(3 * CFG.blind_wait / 0.1)):
        assert run.step((0.15, None, None)) == (0.0, 0.0)


def waiting(image):
    """Настоящая станция, которая подъехала и встала перед опущенной стрелой."""
    run = Run(gate.GateStation(CFG))
    assert not run.start(image)
    assert run.start(image)
    for _ in range(200):
        run.step(image, advance=0.05)
        if run.station.phase == gate.WAIT:
            return run
    raise AssertionError('не доехали до линии')


def test_goes_when_boom_is_gone_but_raised_one_is_not_seen():
    run = waiting(boom_frame(True))
    empty = np.full((480, 640, 3), ROAD, np.uint8)
    steps = int(CFG.clear_wait / 0.1)
    for _ in range(steps - 1):
        assert run.step(empty) == (0.0, 0.0)
    # Стрела мелькнула снова, отсчёт сначала.
    assert run.step(boom_frame(True)) == (0.0, 0.0)
    for _ in range(steps - 1):
        assert run.step(empty) == (0.0, 0.0)
    for _ in range(3):
        linear, _ = run.step(empty)
    assert linear > 0 and run.station.phase == gate.PASS


def test_base_of_raised_boom_does_not_look_like_closed_one():
    # Наклон камеры задан неточно, и красное основание поднятой стрелы ниже горизонта.
    run = waiting(boom_frame(True))
    base = np.full((480, 640, 3), ROAD, np.uint8)
    row = np.flatnonzero(stop_line.red_mask(boom_frame(True), CFG).any(axis=1))[-1]
    base[row - 5:row + 1, 383:387] = RED
    view = stop_line.boom_pixels(base, CFG)
    assert CFG.open_pixels < view.down < CFG.closed_pixels
    for _ in range(int(CFG.clear_wait / 0.1) + 2):
        linear, _ = run.step(base)
    assert linear > 0


def test_waits_while_person_hides_the_boom():
    run = waiting(boom_frame(True))
    person = upright(np.full((480, 640, 3), ROAD, np.uint8), 200, 460, 60, 300)
    for _ in range(int(3 * CFG.clear_wait / 0.1)):
        assert run.step(person) == (0.0, 0.0)


def test_missing_frames_do_not_count_as_raised_boom():
    run = waiting(boom_frame(True))
    for _ in range(int(3 * CFG.clear_wait / 0.1)):
        assert run.step(None) == (0.0, 0.0)


LIDAR = replace(CFG, flag_lidar=True)


def scan(*objects):
    """Точки лидара: предметы (вперёд, влево, ширина) и стена вдалеке."""
    rows = [(3.0, y) for y in np.arange(-1.0, 1.0, 0.03)]
    for x, y, width in objects:
        rows += [(x, y + d) for d in np.linspace(-width / 2, width / 2, max(3, int(width / 0.01)))]
    return np.array(rows)


def test_find_flag_takes_narrow_object_in_the_lane():
    points = scan((0.9, 0.04, 0.05), (0.88, 0.33, 0.04), (0.9, -0.26, 0.05))
    x, y = barrier.find_flag(points, LIDAR)
    assert (x, y) == (pytest.approx(0.9), pytest.approx(0.04))
    assert barrier.find_flag(scan((0.9, 0.0, 0.3)), LIDAR) is None  # широкий предмет
    assert barrier.find_flag(scan((0.9, -0.26, 0.05)), LIDAR) is None  # основание стрелы
    assert barrier.find_flag(scan(), LIDAR) is None
    assert barrier.find_flag(None, LIDAR) is None


class LidarRun(Run):
    """Подъезд к табличке на пути flag; line — место стоп-линии, None — её не видно."""

    def __init__(self, flag=10.96, line=10.6):
        super().__init__(FakeGate(LIDAR), path=9.6)
        self.flag, self.at = flag, line

    def tick(self, flag=True, color=stop_line.OPEN, v=0.0):
        self.path += 0.1 * v
        ahead = self.flag - self.path + LIDAR.front_x
        line = None if self.at is None or not 0.1 < self.at - self.path < 0.9 \
            else self.at - self.path
        obs = self.obs((line, color, None), linear=0.2)
        obs.scan_xy = scan((ahead, 0.02, 0.05)) if flag and 0.1 < ahead else scan()
        obs.scan_stamp = self.t
        return obs

    def approach(self, flag=True):
        for _ in range(100):
            if self.station.should_start(self.tick(flag, v=0.2)):
                break
        else:
            raise AssertionError('станция не началась')
        for _ in range(200):
            if self.station.step(self.tick(flag, v=0.08)) == (0.0, 0.0):
                return
        raise AssertionError('не остановились')


@pytest.mark.parametrize('line', [10.6, None])
def test_lidar_flag_holds_robot_whatever_color_says(line):
    # Линию может залить блик, тогда встаём по табличке.
    run = LidarRun(line=line)
    run.approach()
    assert run.path == pytest.approx(10.6 - CFG.stop_gap, abs=0.03)
    # До таблички дальше 0.35 м, защитный останов не сработает.
    assert run.flag - run.path + LIDAR.front_x + 0.13 > 0.6
    for _ in range(100):
        assert run.station.step(run.tick()) == (0.0, 0.0)
    for _ in range(LIDAR.flag_open_scans - 1):
        assert run.station.step(run.tick(flag=False)) == (0.0, 0.0)
    assert run.station.step(run.tick()) == (0.0, 0.0)  # мелькнула, отсчёт сначала
    for _ in range(LIDAR.flag_open_scans):
        linear, _ = run.station.step(run.tick(flag=False, color=barrier.CLOSED))
    assert linear > 0 and run.station.phase == gate.PASS
    # Опустили снова, встаём.
    run.station.step(run.tick())
    assert run.station.phase == gate.WAIT


def test_lidar_person_before_flag_is_not_an_open_boom():
    run = LidarRun()
    run.approach()
    for _ in range(50):
        obs = run.tick(flag=False)
        obs.scan_xy = scan((0.4, 0.1, 0.12))
        assert run.station.step(obs) == (0.0, 0.0)


def test_lidar_line_without_flag_waits_and_goes_on():
    run = LidarRun()
    run.approach(flag=False)
    for _ in range(int(CFG.blind_wait / 0.1) - 2):
        assert run.station.step(run.tick(flag=False)) == (0.0, 0.0)
    for _ in range(4):
        run.station.step(run.tick(flag=False))
    assert run.station.phase == gate.SEEK


def test_bad_gate_config_rejected():
    with pytest.raises(ValueError):
        gate.GateConfig(stop_gap=0.9).validate()
    with pytest.raises(ValueError):
        gate.GateConfig(open_pixels=40).validate()
    with pytest.raises(ValueError):
        gate.GateConfig(line_margin=(0.06, 0.02)).validate()
    with pytest.raises(ValueError):
        gate.GateConfig(confirm_frames=0).validate()


def teal_frame(rows):
    image = np.full((480, 640, 3), ROAD, np.uint8)
    image[480 - rows:] = TEAL
    return image


def test_zone_fraction():
    cfg = finish.FinishConfig()
    assert finish_line.zone_fraction(teal_frame(120), cfg) == pytest.approx(1.0)
    assert finish_line.zone_fraction(teal_frame(0), cfg) == 0.0
    side = np.full((480, 640, 3), ROAD, np.uint8)
    side[200:480, :150] = TEAL  # зона сбоку, как от шлагбаума
    assert finish_line.zone_fraction(side, cfg) == 0.0


def finish_run(cfg, frames, step=0.1):
    """Прогнать финиш по кадрам и вернуть, сколько проехали до остановки."""
    station = finish.FinishStation(cfg)
    run = Run(station, path=5.0)
    assert run.start(frames[0])
    for frame in frames:
        if run.step(frame, advance=step) is None:
            return run.path - 5.0
    return None


def test_finish_stops_after_teal():
    cfg = finish.FinishConfig(min_path=1.0, stop_after=0.3, max_path=3.0)
    frames = [teal_frame(0)] * 15 + [teal_frame(100)] * 20
    # Бирюзовое видно с пути 1.6, второй кадр подряд — на 1.7.
    assert finish_run(cfg, frames) == pytest.approx(1.7 + 0.3, abs=0.11)


def test_finish_ignores_teal_before_min_path():
    cfg = finish.FinishConfig(min_path=1.0, stop_after=0.3, max_path=3.0)
    frames = [teal_frame(100)] * 5 + [teal_frame(0)] * 12 + [teal_frame(100)] * 20
    assert finish_run(cfg, frames) == pytest.approx(1.9 + 0.3, abs=0.11)


def test_finish_falls_back_to_path():
    cfg = finish.FinishConfig(min_path=1.0, stop_after=0.3, max_path=2.0)
    assert finish_run(cfg, [teal_frame(0)] * 40) == pytest.approx(2.0, abs=0.11)


def test_gate_then_finish_ends_attempt():
    gate_station = FakeGate(CFG)
    fin = finish.FinishStation(finish.FinishConfig(min_path=0.5, stop_after=0.2, max_path=2.0))
    m = mission.Mission(mission.MissionConfig(), [gate_station, fin], state='GATE')
    run = Run(gate_station)
    run.path = 0.0
    for _ in range(40):
        m.path = run.path
        m.step(run.obs(run.line(0.8, stop_line.OPEN if run.path > 0.1 else None, 0.0)))
        run.path += 0.05
    assert m.state == 'FINISH'
    for _ in range(40):
        run.path += 0.05
        m.path = run.path
        m.step(run.obs(teal_frame(100)))
    assert m.state == mission.DONE
    assert m.step(run.obs(teal_frame(100))) == (0.0, 0.0)
