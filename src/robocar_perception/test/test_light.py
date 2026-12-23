from dataclasses import replace


import cv2
import numpy as np
import pytest
from robocar_mission import mission
from robocar_perception import light

CFG = light.LightConfig()
# Цвета ламп как в симуляторе, BGR.
BGR = {'red': (97, 97, 255), 'yellow': (77, 242, 255), 'green': (174, 255, 97)}
# В симуляторе светофор слева, лампы через 6.5 пикселя по вертикали. На трассе он справа.
SIM = {'red': (200, 179), 'yellow': (200, 186), 'green': (201, 192)}
RIGHT = {'red': (520, 120), 'yellow': (520, 131), 'green': (520, 142)}


def room(width=640, height=480):
    """Фон: синяя стена сверху, тёмный пол снизу."""
    image = np.zeros((height, width, 3), np.uint8)
    image[:height // 2] = (150, 90, 30)
    image[height // 2:] = (70, 50, 40)
    return image


def frame(lamps=(), radius=3, image=None):
    image = room() if image is None else image
    for color, (x, y) in lamps:
        cv2.circle(image, (x, y), radius, BGR[color], -1)
    return image


def run(frames, cfg=CFG, dt=1 / 15):
    """Прогнать кадры через трекер и стейт-машину заезда, вернуть сигналы и машину."""
    tracker = light.LightTracker(cfg)
    m = mission.Mission(mission.MissionConfig(green_frames=3))
    states = []
    for i, image in enumerate(frames):
        state = tracker.update(light.find_lamps(image, cfg), i * dt, image.shape[1])
        states.append(state)
        m.on_light(state)
    return states, m


def cycle(place, red=8, yellow=8, green=4):
    return ([frame([('red', place['red'])])] * red
            + [frame([('yellow', place['yellow'])])] * yellow
            + [frame([('green', place['green'])])] * green)


@pytest.mark.parametrize('color', ['red', 'yellow', 'green'])
def test_lamp_color_and_place(color):
    lamps = light.find_lamps(frame([(color, SIM[color])]), CFG)
    assert len(lamps) == 1
    assert lamps[0].color == color
    assert abs(lamps[0].x - SIM[color][0]) < 1 and abs(lamps[0].y - SIM[color][1]) < 1


def test_overexposed_lamp_with_white_core():
    image = frame([('green', RIGHT['green'])], radius=6)
    cv2.circle(image, RIGHT['green'], 3, (255, 255, 255), -1)
    lamps = light.find_lamps(image, CFG)
    assert [lamp.color for lamp in lamps] == ['green']


@pytest.mark.parametrize('box', [
    (300, 40, 380, 140),   # человек в ярко-зелёной одежде, пятно слишком большое
    (100, 150, 160, 152),  # полоса блика, слишком вытянутая
    (420, 60, 421, 61),    # пара пикселей шума, слишком мелко
])
def test_green_things_that_are_not_lamps(box):
    image = room()
    image[box[1]:box[3] + 1, box[0]:box[2] + 1] = BGR['green']
    assert light.find_lamps(image, CFG) == []


def test_dark_green_zone_and_white_window_are_not_lamps():
    image = room()
    image[20:150, 100:500] = (255, 255, 255)   # окно яркое, но белое и большое
    image[230:, :] = (50, 68, 40)              # тёмно-зелёная зона разгона
    image[200:216, 250:260] = (180, 255, 200)  # светлое ненасыщенное пятно
    assert light.find_lamps(image, CFG) == []


def test_lamp_below_roi_is_ignored():
    assert light.find_lamps(frame([('green', (320, 300))]), CFG) == []


def test_larger_camera_frame_is_scaled():
    image = cv2.resize(frame([('red', RIGHT['red'])], radius=3), (896, 672),
                       interpolation=cv2.INTER_NEAREST)
    lamps = light.find_lamps(image, CFG)
    assert [lamp.color for lamp in lamps] == ['red']


@pytest.mark.parametrize('place', [SIM, RIGHT])
def test_normal_cycle_starts(place):
    states, m = run(cycle(place))
    assert states[:16] == ['red'] * 8 + ['yellow'] * 8
    assert states[16:] == ['green'] * 4
    assert m.state == mission.RUNUP


def test_small_leds_far_apart_start():
    # Мелкие светодиоды стоят редко: от красного до зелёного почти 6 диаметров.
    leds = {'red': (500, 100), 'yellow': (500, 114), 'green': (500, 128)}
    frames = [frame([('red', leds['red'])], radius=2)] * 6 \
        + [frame([('green', leds['green'])], radius=2)] * 4
    assert run(frames)[1].state == mission.RUNUP


def test_green_without_red_before_does_not_start():
    states, m = run([frame([('green', RIGHT['green'])])] * 30)
    assert 'green' not in states
    assert m.state == mission.WAIT_GREEN


def test_green_in_other_place_does_not_start():
    frames = cycle(SIM, green=0) + [frame([('green', RIGHT['green'])])] * 20
    states, m = run(frames)
    assert 'green' not in states
    assert m.state == mission.WAIT_GREEN


def test_too_short_red_does_not_arm():
    frames = [frame([('red', RIGHT['red'])])] * 2 + [frame([('green', RIGHT['green'])])] * 10
    assert run(frames)[1].state == mission.WAIT_GREEN


def test_red_seen_long_ago_is_forgotten():
    cfg = light.LightConfig(memory=5.0)
    frames = cycle(RIGHT, green=0) + [frame()] * 100 + [frame([('green', RIGHT['green'])])] * 10
    assert run(frames, cfg)[1].state == mission.WAIT_GREEN


def test_green_with_red_still_lit_in_same_place_is_not_green():
    both = frame([('red', RIGHT['red']), ('green', RIGHT['green'])])
    states, m = run(cycle(RIGHT, green=0) + [both] * 10)
    assert 'green' not in states
    assert m.state == mission.WAIT_GREEN


def test_blinking_green_with_one_frame_gaps_starts():
    on = frame([('green', RIGHT['green'])])
    states, m = run(cycle(RIGHT, green=0) + [on, frame(), on, frame(), on])
    assert m.state == mission.RUNUP


def test_single_green_flashes_do_not_start():
    on = frame([('green', RIGHT['green'])])
    frames = cycle(RIGHT, green=0) + [on, frame(), frame(), on, frame(), frame(), on]
    assert run(frames)[1].state == mission.WAIT_GREEN


def test_random_green_noise_does_not_start():
    rng = np.random.default_rng(1)
    frames = cycle(RIGHT, green=0)
    for _ in range(60):
        image = frame([('yellow', RIGHT['yellow'])]) if rng.random() < 0.3 else frame()
        # Мелкий шум по всему кадру и случайные зелёные пятна размером с лампу.
        noise = rng.random(image.shape[:2]) < 0.01
        image[noise] = BGR['green']
        x, y = int(rng.integers(20, 620)), int(rng.integers(10, 200))
        if abs(x - RIGHT['green'][0]) > 40:
            cv2.circle(image, (x, y), 3, BGR['green'], -1)
        frames.append(image)
    states, m = run(frames)
    assert 'green' not in states
    assert m.state == mission.WAIT_GREEN


def test_without_cycle_requirement_any_green_starts():
    cfg = light.LightConfig(require_cycle=False)
    assert run([frame([('green', RIGHT['green'])])] * 3, cfg)[1].state == mission.RUNUP


def test_bad_config_rejected():
    for bad in ({'roi': (0.5, 0.0, 0.4, 0.5)}, {'green_hue': (55,)},
                {'min_area': 50.0, 'max_area': 10.0}, {'memory': 0.0}):
        with pytest.raises(ValueError):
            light.LightConfig(**bad).validate()


def test_red_housing_is_not_a_lamp():
    # На трассе корпус светофора тёмно-красный. Его пятна рядом с зелёной лампой не должны
    # мешать старту.
    image = np.full((240, 640, 3), 90, np.uint8)
    cfg = replace(light.LightConfig(), min_value=60, min_saturation=110, roi=(0.0, 0.0, 1.0, 1.0))
    cv2.circle(image, (78, 184), 4, (20, 20, 90), -1)
    cv2.circle(image, (78, 200), 3, (40, 250, 60), -1)
    assert sorted(lamp.color for lamp in light.find_lamps(image, cfg)) == ['green', 'red']
    peak = replace(cfg, min_peak=190.0)
    assert [lamp.color for lamp in light.find_lamps(image, peak)] == ['green']
