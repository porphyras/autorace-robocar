from dataclasses import replace

import cv2
import numpy as np
import pytest
from robocar_control.guard import (across, floor_points, Guard, GuardConfig, rollout,
                                   tape_like)
from robocar_perception.lane import detect, DetectorConfig

ON = GuardConfig(guard=True)


def tape(side, ahead=(0.15, 0.50)):
    """Лента вдоль курса в side м от робота (слева плюс): строки x, y, время."""
    x = np.arange(ahead[0], ahead[1], 0.01)
    return np.c_[x, np.full_like(x, side), np.zeros_like(x)]


def guard_with(left=None, right=None, config=ON):
    guard = Guard(config)
    guard.left = np.zeros((0, 3)) if left is None else left
    guard.right = np.zeros((0, 3)) if right is None else right
    return guard


def test_command_is_kept_when_tapes_are_far():
    guard = guard_with(tape(0.30), tape(-0.30))
    for angular in (-0.2, 0.0, 0.2):
        assert guard.steer(0.11, angular, 0.6) == (angular, False)
    assert Guard(ON).steer(0.11, 0.5, 0.6) == (0.5, False)


@pytest.mark.parametrize('side,sign', [(0.20, 1), (-0.20, -1)])
def test_turn_towards_near_tape_is_limited(side, sign):
    guard = guard_with(tape(side) if sign > 0 else None, tape(side) if sign < 0 else None)
    angular, changed = guard.steer(0.11, 0.6 * sign, 0.6)
    assert changed and angular * sign < 0.3
    # На новом пути между колесом и лентой остаётся запас.
    path = rollout(0.11, angular, angular, ON)
    assert np.all(abs(side) - sign * path[:, 1] >= ON.guard_half_width + ON.guard_margin - 0.011)


def test_tape_under_the_wheel_turns_the_robot_away():
    angular, changed = guard_with(tape(0.12)).steer(0.11, 0.0, 0.6)
    assert changed and angular < -0.3
    angular, changed = guard_with(None, tape(-0.12)).steer(0.11, 0.0, 0.6)
    assert changed and angular > 0.3


def test_lag_keeps_turning_at_measured_rate():
    lag = replace(ON, guard_lag=1.0)
    quick, slow = rollout(0.11, 0.0, 0.6, ON), rollout(0.11, 0.0, 0.6, lag)
    assert abs(quick[-1, 1]) < 1e-9 and slow[-1, 1] > 0.05
    # Робот ещё поворачивает влево, к ленте, и команды «прямо» уже мало.
    angular, changed = guard_with(tape(0.22)).steer(0.11, 0.0, 0.6, 0.6)
    assert not changed
    angular, changed = guard_with(tape(0.22), config=lag).steer(0.11, 0.0, 0.6, 0.6)
    assert changed and angular < -0.1


def test_memory_moves_with_the_robot():
    guard = guard_with(tape(0.25, (0.10, 0.12)))
    guard.move(0.05, 0.0)
    assert guard.left[:, 0] == pytest.approx([0.05, 0.06])
    guard.move(0.0, 0.5)
    assert guard.left[0, :2] == pytest.approx([0.1637, 0.1954], abs=1e-3)
    # Одометрия прыгнула, память сбросилась.
    guard.move(0.5, 0.0)
    assert len(guard.left) == 0


def road(yellow=100, white=300, stripe=None):
    image = np.full((300, 400, 3), 40, np.uint8)
    for x, color in [(yellow, (0, 220, 255)), (white, (250, 250, 250))]:
        cv2.line(image, (x, 130), (x - 200 if x < 200 else x + 200, 299), color, 9)
    if stripe is not None:
        cv2.line(image, (0, stripe), (399, stripe), (0, 220, 255), 9)
    return image


def test_boundaries_come_from_side_tapes_not_from_stripes_across():
    cfg = DetectorConfig()
    result = detect(road(), cfg)
    left = floor_points(result.yellow, result.roi, cfg, False, ON)
    right = floor_points(result.white, result.roi, cfg, True, ON)
    assert len(left) and len(right) and left[:, 1].min() > 0.1 and right[:, 1].max() < -0.1
    # Жёлтая полоса поперёк дороги (лежачий полицейский) — не граница.
    striped = detect(road(stripe=250), cfg)
    assert (striped.yellow[250] == 255).all()
    points = floor_points(striped.yellow, striped.roi, cfg, False, ON)
    assert len(points) == len(left)
    assert across(np.c_[np.full(30, 0.3), np.linspace(-0.2, 0.2, 30)])
    assert not across(tape(0.25)[:, :2])


def test_letters_on_the_road_are_not_a_boundary():
    # Буква «Н»: две ножки по 5 см, между ними 10 см, и перекладина.
    x, y = np.meshgrid(np.arange(0.20, 0.45, 0.01), np.arange(-0.30, -0.10, 0.01),
                       indexing='ij')
    letter = (y < -0.25) | (y > -0.15) | (abs(x - 0.32) < 0.025)
    assert not tape_like(np.c_[x[letter], y[letter]], 0.03, 0.12)
    # А лента шириной 3 см узнаётся, и прямая, и изогнутая.
    band = np.vstack([tape(side)[:, :2] for side in (0.24, 0.25, 0.26)])
    assert tape_like(band, 0.03, 0.12) and not tape_like(band, 0.03, 0.40)
    turn = np.linspace(0.0, 1.5, 60)
    arc = np.vstack([np.c_[radius * np.sin(turn), radius * np.cos(turn)]
                     for radius in (0.24, 0.25, 0.26)])
    arc = np.unique(np.rint(arc / 0.01), axis=0) * 0.01
    assert tape_like(arc, 0.03, 0.12)


def test_observe_remembers_tape_that_left_the_frame():
    cfg, guard = DetectorConfig(), Guard(ON)
    guard.observe(detect(road(), cfg), cfg, 1.0)
    assert len(guard.left) and len(guard.right)
    # Одна точка перед камерой, другая сбоку под бампером, где камера её не видит.
    guard.left = np.array([[0.45, 0.05, 1.0], [0.12, 0.20, 1.0]])
    empty = detect(np.full((300, 400, 3), 40, np.uint8), cfg)
    guard.observe(empty, cfg, 1.5)
    assert guard.left[:, :2].tolist() == [[0.12, 0.20]]
    guard.observe(empty, cfg, 1.0 + ON.guard_memory + 0.1)
    assert len(guard.left) == 0


def test_config_validation():
    ON.validate()
    with pytest.raises(ValueError):
        replace(ON, guard_reach=0.01).validate()
    with pytest.raises(ValueError):
        replace(ON, guard_margin=-0.1).validate()
