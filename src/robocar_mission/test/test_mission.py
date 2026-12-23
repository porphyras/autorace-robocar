import numpy as np
import pytest
from robocar_mission import mission
from robocar_perception import light

CFG = mission.MissionConfig(green_frames=3, runup_speed=0.3, brake_distance=1.0,
                            stop_time=1.5)


def obs(now, linear=0.09, angular=0.0, **kwargs):
    return mission.Observation(now=now, lane_linear=linear, lane_angular=angular, **kwargs)


def drive(m, distance, step=0.05, start=0.0):
    x = start
    while x < start + distance - 1e-9:
        x += step
        m.on_odom(0.0, x, 0.0, 0.3)
    return x


def test_waits_on_red_and_yellow():
    m = mission.Mission(CFG)
    for state in ('red', 'yellow', None, 'red'):
        m.on_light(state)
    assert m.state == mission.WAIT_GREEN
    assert m.step(obs(0.0, 0.1, 0.2)) == (0.0, 0.0)


def test_needs_consecutive_green_frames():
    m = mission.Mission(CFG)
    for state in ('green', 'green', 'red', 'green', 'green'):
        m.on_light(state)
    assert m.state == mission.WAIT_GREEN
    m.on_light('green')
    assert m.state == mission.RUNUP


def started(stations=()):
    m = mission.Mission(CFG, stations)
    m.on_odom(0.0, 0.0, 0.0, 0.0)
    for _ in range(3):
        m.on_light('green')
    return m


def test_runup_uses_runup_speed_and_lane_steering():
    m = started()
    assert m.step(obs(1.0, 0.09, -0.2)) == (0.3, -0.2)


def test_stops_at_brake_distance_then_continues():
    m = started()
    drive(m, 0.95)
    assert m.step(obs(10.0))[0] == 0.3
    drive(m, 0.05, start=0.95)
    assert m.step(obs(10.1)) == (0.0, 0.0)
    assert m.state == mission.BRAKE_STOP
    # Робот ещё тормозит, время стоянки не идёт.
    m.on_odom(10.3, 1.02, 0.0, 0.05)
    assert m.step(obs(12.0, 0.09, 0.1)) == (0.0, 0.0)
    m.on_odom(10.5, 1.03, 0.0, 0.0)
    assert m.step(obs(11.9, 0.09, 0.1)) == (0.0, 0.0)
    assert m.step(obs(12.0, 0.09, 0.1)) == (0.09, 0.1)
    assert m.state == mission.CRUISE


def test_path_not_counted_before_green():
    m = mission.Mission(CFG)
    drive(m, 5.0)
    for _ in range(3):
        m.on_light('green')
    assert m.path == 0.0


def test_lane_lost_gives_zero_even_on_runup():
    m = started()
    assert m.step(obs(1.0, 0.0, 0.0)) == (0.0, 0.0)


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        mission.MissionConfig(stop_margin=5.0).validate()
    with pytest.raises(ValueError):
        mission.Mission(CFG, state='FLY')


class FakeStation(mission.Station):
    """Включается на пути start_at и steps шагов отдаёт команду (0.05, 0.5)."""

    def __init__(self, name, start_at, steps, final=False):
        self.name, self.start_at, self.left, self.final = name, start_at, steps, final

    def should_start(self, o):
        return o.path >= self.start_at

    def step(self, o):
        if self.left == 0:
            return None
        self.left -= 1
        return 0.05, 0.5


def cruising(stations, path):
    m = mission.Mission(CFG, stations, state=mission.CRUISE)
    m.path = path
    return m


def test_stations_run_in_order_and_lane_between_them():
    a, b = FakeStation('A', 5.0, 2), FakeStation('B', 8.0, 1)
    m = cruising([a, b], 4.0)
    assert m.step(obs(0.0, 0.09, 0.1)) == (0.09, 0.1)
    m.path = 9.0  # B не может начаться раньше A
    assert m.step(obs(0.1)) == (0.05, 0.5)
    assert m.state == 'A'
    assert m.step(obs(0.2)) == (0.05, 0.5)
    assert m.step(obs(0.3, 0.09, 0.0)) == (0.09, 0.0)  # A закончилась, едем по полосе
    assert m.state == mission.CRUISE
    assert m.step(obs(0.4)) == (0.05, 0.5)
    assert m.state == 'B'
    assert m.step(obs(0.5, 0.09, 0.0)) == (0.09, 0.0)
    assert m.state == mission.CRUISE


def test_final_station_ends_attempt_with_zero():
    m = cruising([FakeStation('FINISH', 0.0, 1, final=True)], 0.0)
    assert m.step(obs(0.0)) == (0.05, 0.5)
    assert m.step(obs(0.1)) == (0.0, 0.0)
    assert m.state == mission.DONE
    assert m.step(obs(5.0, 0.09, 0.0)) == (0.0, 0.0)


def test_station_waits_for_min_path_and_gap_in_full_run():
    a, b = FakeStation('A', 0.0, 1), FakeStation('B', 0.0, 1)
    m = mission.Mission(CFG, [a, b], min_paths=[5.0, 6.0], gaps=[0.0, 2.0])
    m.base = mission.CRUISE
    m.path = 4.9
    assert m.step(obs(0.0, 0.09, 0.0)) == (0.09, 0.0)
    m.path = 5.0
    assert m.step(obs(0.1)) == (0.05, 0.5)
    m.step(obs(0.2, 0.09, 0.0))  # A закончилась на пути 5.0
    m.path = 6.5  # min_path B уже пройден, но после A меньше 2 м
    assert m.step(obs(0.3, 0.09, 0.0)) == (0.09, 0.0)
    m.path = 7.0
    assert m.step(obs(0.4)) == (0.05, 0.5)
    assert m.state == 'B'


def test_missed_station_does_not_block_the_next_one():
    a, b = FakeStation('A', 99.0, 1), FakeStation('B', 0.0, 1)
    m = mission.Mission(CFG, [a, b], gaps=[0.0, 2.0], give_up=[4.0, 0.0])
    m.base = mission.CRUISE
    m.path = 3.9
    assert m.step(obs(0.0, 0.09, 0.0)) == (0.09, 0.0)
    m.path = 4.0  # A так и не нашли, пропускаем; B начнётся не раньше чем через 2 м
    assert m.step(obs(0.1, 0.09, 0.0)) == (0.09, 0.0)
    assert m.missed == ['A']
    m.path = 6.0
    assert m.step(obs(0.2)) == (0.05, 0.5)
    assert m.state == 'B'


def test_lost_lane_passes_only_the_search_turn():
    m = cruising([], 0.0)
    assert m.step(obs(0.0, 0.0, 0.0)) == (0.0, 0.0)
    assert m.step(obs(0.1, 0.0, -0.3)) == (0.0, -0.3)


def test_guards_off_when_debugging_a_station():
    m = mission.Mission(CFG, [FakeStation('A', 0.0, 1)], state='A', min_paths=[10.0],
                        gaps=[3.0])
    m.step(obs(0.0))
    assert m.state == 'A'


def test_start_state_can_be_a_station_for_debugging():
    a, b = FakeStation('A', 0.0, 1), FakeStation('B', 0.0, 1)
    m = mission.Mission(CFG, [a, b], state='B')
    assert m.state == mission.CRUISE
    m.step(obs(0.0))
    assert m.state == 'B'


def test_rgb8_message_with_row_padding_is_decoded():
    from types import SimpleNamespace

    from robocar_mission.node import top_bgr

    bgr = np.full((480, 640, 3), 60, np.uint8)
    bgr[175:182, 196:203] = (174, 255, 97)
    rgb = bgr[..., ::-1]
    padded = np.zeros((480, 640 * 3 + 8), np.uint8)
    padded[:, :640 * 3] = rgb.reshape(480, -1)
    msg = SimpleNamespace(encoding='rgb8', height=480, width=640, step=640 * 3 + 8,
                          data=padded.tobytes())
    cfg = light.LightConfig()
    top = top_bgr(msg, cfg.roi[3])
    assert top.shape == (202, 640, 3)
    lamps = light.find_lamps(top, cfg, msg.height)
    assert [lamp.color for lamp in lamps] == ['green']
