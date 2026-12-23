import math

import pytest
from robocar_safety import runtime_session as session
from robocar_safety.runtime_session import GUIDED, HOLD
from robocar_sim_tools import fake_core

# Сценарии взяты из тестов самого robocar_runtime 0.1.1. Имитация должна вести себя так же.

S = 1_000_000_000
T0 = 1_700_000_000 * S


def status(mode=GUIDED, armed=True, flying=True, failsafe=(), vehicle_type=session.ROVER):
    return session.Status(vehicle_type, armed, mode, flying, failsafe)


def twist(v=0.0, w=0.0):
    return (v, 0.0, 0.0, 0.0, 0.0, w)


class Bench:
    """Имитация runtime с ручными часами. Все её команды складываются в список."""

    def __init__(self, limits=fake_core.Limits()):
        self.wall = T0
        self.mono = 5.0
        self.commands = []
        self.hold_requests = 0
        self.rt = fake_core.Runtime(limits, lambda v, w: self.commands.append((v, w)),
                                    self.request_hold)
        self.state()
        # К моменту enable проверка команд уже запущена.
        self.rt.tick(self.wall, self.mono)

    def request_hold(self):
        self.hold_requests += 1

    def state(self, **kwargs):
        self.rt.on_status(status(**kwargs), self.mono)
        self.rt.on_odom(self.mono)
        self.rt.on_scan(self.mono)

    def advance(self, dt):
        self.mono += dt
        self.wall += int(dt * S)

    def sensors(self):
        self.rt.on_odom(self.mono)
        self.rt.on_scan(self.mono)

    def command(self, v=0.05, w=0.0, frame='base_link', values=None, stamp=None):
        self.rt.on_command(values or twist(v, w), self.wall if stamp is None else stamp,
                           self.wall, self.mono, frame)

    def enable(self, data=True):
        return self.rt.enable(data, self.mono)

    def start_motion(self):
        assert self.enable()[0]
        self.command(0.05)
        self.advance(0.1)
        self.sensors()
        self.rt.tick(self.wall, self.mono)


def test_guard_limits_ramps_and_timeout():
    guard = fake_core.ControlGuard(fake_core.Limits())
    assert guard.step(True, T0, 0.0, 0.1) == (0.0, 0.0)
    assert guard.enable(True)
    assert guard.receive(twist(1.0, 1.0), T0, T0, 0.0, 'base_link')
    v, w = guard.step(True, T0, 0.0, 0.1)
    assert v == pytest.approx(0.025)
    assert w == pytest.approx(0.075)
    for i in range(1, 10):
        t = T0 + i * S // 10
        guard.receive(twist(1.0, 1.0), t, t, i / 10, 'base_link')
        v, w = guard.step(True, t, i / 10, 0.1)
    assert (v, w) == pytest.approx((0.1, 0.3))
    assert guard.step(True, T0 + S, 1.31, 0.1) == (0.0, 0.0)
    assert not guard.enabled


@pytest.mark.parametrize('values, frame, stamp', [
    (twist(0.05), 'odom', T0),
    ((0.05, 0.1, 0.0, 0.0, 0.0, 0.0), 'base_link', T0),
    ((0.05, 0.0, 0.0, 0.0, 0.0, math.nan), 'base_link', T0),
    (twist(0.05), 'base_link', T0 - 400_000_000),
    (twist(0.05), 'base_link', T0 + 100_000_000),
    (twist(0.05), 'base_link', 0),
])
def test_guard_rejects_invalid_command(values, frame, stamp):
    guard = fake_core.ControlGuard(fake_core.Limits())
    guard.enable(True)
    assert not guard.receive(values, stamp, T0, 0.0, frame)
    assert not guard.enabled


def test_limits_are_parameters():
    bench = Bench(fake_core.Limits(max_linear=0.4, max_angular=1.25))
    assert bench.enable()[0]
    for _ in range(30):
        bench.command(1.0, 2.0)
        bench.advance(0.1)
        bench.state()
        bench.rt.tick(bench.wall, bench.mono)
    assert bench.commands[-1] == pytest.approx((0.4, 1.25))
    # Разгон не изменился: 0.25 м/с^2 и 0.75 рад/с^2.
    assert bench.commands[1][0] - bench.commands[0][0] == pytest.approx(0.025)
    assert bench.commands[1][1] - bench.commands[0][1] == pytest.approx(0.075)


def test_startup_and_enabled_without_command_are_silent():
    bench = Bench()
    bench.rt.tick(bench.wall, bench.mono)
    assert bench.commands == []
    assert bench.hold_requests == 0
    assert bench.enable()[0]
    bench.rt.tick(bench.wall, bench.mono)
    assert bench.commands == []


def test_watchdog_requests_hold_once_then_stays_silent():
    bench = Bench()
    bench.start_motion()
    assert bench.commands[-1][0] > 0
    bench.advance(0.31)
    bench.sensors()
    bench.rt.tick(bench.wall, bench.mono)
    assert not bench.rt.guard.enabled
    assert bench.hold_requests == 1
    assert bench.commands[-1] == (0.0, 0.0)
    count = len(bench.commands)
    bench.rt.tick(bench.wall, bench.mono)
    assert len(bench.commands) == count
    assert not bench.enable()[0]


def test_explicit_zero_requests_hold_and_requires_guided_again():
    bench = Bench()
    bench.start_motion()
    bench.command(0.0, 0.0)
    assert bench.hold_requests == 1
    assert bench.commands[-1] == (0.0, 0.0)
    bench.rt.on_hold_result(True, HOLD)
    assert not bench.enable()[0]
    bench.state(mode=HOLD)
    ok, message = bench.enable()
    assert not ok
    assert 'expected Guided=15' in message
    bench.state(mode=GUIDED)
    assert bench.enable()[0]


def test_zero_without_session_is_ignored():
    bench = Bench()
    bench.command(0.0, 0.0)
    bench.rt.tick(bench.wall, bench.mono)
    assert bench.commands == []
    assert bench.hold_requests == 0


def test_operator_mode_change_is_not_overridden_by_hold():
    bench = Bench()
    bench.start_motion()
    count = len(bench.commands)
    bench.state(mode=10)
    bench.rt.tick(bench.wall, bench.mono)
    assert not bench.rt.guard.enabled
    assert bench.hold_requests == 0
    assert len(bench.commands) == count


def test_unavailable_stop_service_blocks_enable():
    bench = Bench()
    bench.rt.mode_switch_ready = False
    ok, message = bench.enable()
    assert not ok
    assert '/ap/mode_switch' in message


def test_failed_hold_blocks_control_until_manual_recovery():
    bench = Bench()
    bench.start_motion()
    bench.enable(False)
    bench.rt.on_hold_result(False, GUIDED)
    assert not bench.enable()[0]
    bench.state(mode=HOLD)
    bench.state(mode=GUIDED)
    assert bench.enable()[0]


def test_hold_status_before_ack_does_not_permit_early_enable():
    bench = Bench()
    bench.start_motion()
    bench.enable(False)
    bench.enable(False)
    assert bench.hold_requests == 1
    bench.state(mode=HOLD)
    bench.state(mode=GUIDED)
    assert not bench.enable()[0]
    bench.rt.on_hold_result(True, HOLD)
    assert bench.enable()[0]


def test_hold_transport_error_latches_until_manual_recovery():
    bench = Bench()
    bench.start_motion()
    bench.enable(False)
    bench.rt.on_hold_result(False, 0, error='link lost')
    ok, message = bench.enable()
    assert not ok
    assert 'link lost' in message


def test_invalid_motion_command_requests_hold():
    bench = Bench()
    bench.start_motion()
    bench.command(0.05, frame='wrong_frame')
    assert not bench.rt.guard.enabled
    assert bench.hold_requests == 1


def test_repeated_enable_stops_active_session():
    bench = Bench()
    bench.start_motion()
    ok, message = bench.enable()
    assert not ok
    assert 'Previous session stopped' in message
    assert bench.hold_requests == 1


def test_ready_check_never_enables_control():
    bench = Bench()
    assert bench.rt.check_ready(bench.mono)[0]
    assert not bench.rt.guard.enabled


def test_armed_guided_with_safety_on_cannot_enable():
    bench = Bench()
    bench.state(flying=False)
    ok, message = bench.enable()
    assert not ok
    assert 'Safety not released (armed=true, flying=false)' in message


def test_safety_reengagement_stops_and_does_not_autoenable():
    bench = Bench()
    bench.start_motion()
    assert bench.commands[-1][0] > 0
    bench.state(flying=False)
    bench.advance(0.1)
    bench.sensors()
    bench.rt.tick(bench.wall, bench.mono)
    assert not bench.rt.guard.enabled
    assert bench.commands[-1] == (0.0, 0.0)
    bench.state(flying=True)
    bench.rt.tick(bench.wall, bench.mono)
    assert not bench.rt.guard.enabled
    assert bench.commands[-1] == (0.0, 0.0)


def test_stale_lidar_or_odometry_stops_session():
    bench = Bench()
    bench.start_motion()
    bench.advance(0.2)
    bench.command(0.05)
    bench.advance(0.2)
    bench.command(0.05)
    bench.advance(0.2)
    bench.command(0.05)
    bench.rt.tick(bench.wall, bench.mono)
    assert not bench.rt.guard.enabled
    assert bench.hold_requests == 1
    ok, message = bench.enable()
    assert '/odom stale' in message and '/scan stale' in message


def test_missing_lidar_blocks_enable_until_scan_arrives():
    bench = Bench()
    bench.rt.scan_received = None
    ok, message = bench.enable()
    assert not ok
    assert 'waiting for /scan' in message
    bench.rt.on_scan(bench.mono)
    assert bench.enable()[0]


def test_autopilot_status_on_change_and_keepalive():
    ap = fake_core.Autopilot()
    assert ap.poll_status(0.0).mode == HOLD
    assert ap.poll_status(0.1) is None
    assert ap.set_mode(GUIDED) == (True, GUIDED)
    # Статус проверяется раз в 0.1 с.
    assert ap.poll_status(0.15) is None
    assert ap.poll_status(0.2).mode == GUIDED
    assert ap.poll_status(0.3) is None
    assert ap.poll_status(0.75).mode == GUIDED
    assert ap.set_mode(99) == (False, GUIDED)


def test_autopilot_executes_commands_only_in_guided_armed_with_safety():
    ap = fake_core.Autopilot()
    ap.on_command(0.1, 0.2, 0.0)
    assert ap.velocity(0.0) == (0.0, 0.0)
    ap.set_mode(GUIDED)
    ap.on_command(0.1, 0.2, 1.0)
    assert ap.velocity(1.5) == (0.1, 0.2)
    # Без новых команд робот останавливается через 3 с.
    assert ap.velocity(4.1) == (0.0, 0.0)
    ap.on_command(0.1, 0.2, 5.0)
    ap.set_mode(HOLD)
    assert ap.velocity(5.0) == (0.0, 0.0)
    ap.set_mode(GUIDED)
    assert ap.velocity(5.0) == (0.0, 0.0)
    ap.on_command(0.1, 0.2, 5.0)
    ap.arm(False)
    assert ap.velocity(5.0) == (0.0, 0.0)
    assert not ap.status().flying


class Loop:
    """Сессия и имитация вместе. Шаг 0.01 с, команды идут с частотой камеры."""

    def __init__(self, limits=fake_core.Limits(), **cfg):
        self.robot = fake_core.FakeRobot(limits, check_sensors=False)
        self.session = session.Session(session.SessionConfig(**cfg))
        self.t = 0
        self.linear = 0.0
        self.reason = 'ok'
        self.mission = 'WAIT_GREEN'
        self.forwarded = []
        self.cycles = []

    @property
    def now(self):
        return (T0 + self.t * S // 100) * 1e-9

    def run(self, actions):
        for action in actions:
            if action[0] == session.FORWARD:
                wall = T0 + self.t * S // 100
                self.forwarded.append(action[1:])
                self.robot.on_command(twist(action[1], action[2]), wall, wall, 'base_link')
            elif action[0] == session.MODE:
                self.cycles.append(action[1])
                ok, mode = self.robot.ap.set_mode(action[1])
                self.run(self.session.on_mode_result(self.now, action[2], action[1], ok, mode))
            elif action[0] == session.ENABLE:
                self.cycles.append('enable')
                ok, message = self.robot.enable(True, self.now)
                self.run(self.session.on_enable_result(self.now, action[1], ok, message))

    def spin(self, seconds):
        for _ in range(round(seconds * 100)):
            self.t += 1
            wall = T0 + self.t * S // 100
            published = self.robot.step(wall)
            if published is not None:
                self.run(self.session.on_status(self.now, published))
            if self.t % 7 == 0:
                self.session.on_mission_state(self.mission)
                linear = 0.0 if self.reason != 'ok' else self.linear
                self.run(self.session.on_command(self.now, twist(linear), 'base_link', 0.0))
                self.run(self.session.on_stop_reason(self.now, self.reason))
            if self.t % 5 == 0:
                self.run(self.session.tick(self.now))

    def speed(self):
        return self.robot.ap.velocity(self.now)[0]


def test_loop_green_start_and_planned_stops():
    loop = Loop()
    loop.spin(2.0)
    assert loop.robot.ap.mode == HOLD
    assert loop.forwarded == []
    # Загорелся зелёный, сессия сама включает Guided и enable.
    loop.mission, loop.linear = 'RUNUP', 0.28
    loop.spin(2.0)
    assert loop.cycles == [GUIDED, 'enable']
    assert loop.session.state == session.ACTIVE
    assert loop.speed() == pytest.approx(0.1)
    for stop in ('BRAKE_STOP', 'PARKING', 'GATE'):
        loop.cycles.clear()
        loop.forwarded.clear()
        loop.mission, loop.linear = stop, 0.0
        loop.spin(2.0)
        # В runtime ушёл один ноль, робот в режиме Hold и стоит.
        assert loop.forwarded == [(0.0, 0.0)]
        assert loop.robot.ap.mode == HOLD
        assert loop.speed() == 0.0
        assert loop.cycles == []
        loop.mission, loop.linear = 'CRUISE', 0.22
        loop.spin(2.0)
        assert loop.cycles == [GUIDED, 'enable']
        assert loop.robot.ap.mode == GUIDED
        assert loop.speed() == pytest.approx(0.1)
    assert loop.session.resumes == 4


def test_loop_short_stop_waits_for_hold():
    loop = Loop()
    loop.mission, loop.linear = 'RUNUP', 0.28
    loop.spin(2.0)
    loop.mission, loop.linear = 'BRAKE_STOP', 0.0
    loop.spin(0.07)
    loop.cycles.clear()
    loop.mission, loop.linear = 'CRUISE', 0.22
    loop.spin(2.0)
    # Guided запрошен только после подтверждённого Hold, поэтому enable прошёл с первого раза.
    assert loop.cycles == [GUIDED, 'enable']
    assert loop.session.attempt == 1
    assert loop.speed() == pytest.approx(0.1)


def test_loop_protection_stop_is_not_resumed():
    loop = Loop()
    loop.mission, loop.linear = 'CRUISE', 0.22
    loop.spin(2.0)
    assert loop.speed() > 0
    loop.cycles.clear()
    loop.reason = 'obstacle'
    loop.spin(1.0)
    assert loop.speed() == 0.0
    loop.reason = 'ok'
    loop.spin(5.0)
    assert loop.session.state == session.BLOCKED
    assert loop.robot.ap.mode == HOLD
    assert loop.speed() == 0.0
    assert loop.cycles == []
    # Оператор проверил робота и разрешил ехать.
    assert loop.session.operator_resume(loop.now)
    loop.spin(2.0)
    assert loop.cycles == [GUIDED, 'enable']
    assert loop.speed() == pytest.approx(0.1)


def test_loop_operator_hold_is_not_overridden():
    loop = Loop()
    loop.mission, loop.linear = 'CRUISE', 0.22
    loop.spin(2.0)
    loop.cycles.clear()
    loop.robot.ap.set_mode(HOLD)
    loop.spin(5.0)
    assert loop.session.state == session.BLOCKED
    assert loop.robot.ap.mode == HOLD
    assert loop.cycles == []
    assert loop.speed() == 0.0


def test_loop_disarmed_rover_blocks_start():
    loop = Loop()
    loop.robot.ap.arm(False)
    loop.mission, loop.linear = 'RUNUP', 0.28
    loop.spin(3.0)
    assert loop.session.state == session.BLOCKED
    assert loop.cycles == []
    assert loop.robot.ap.mode == HOLD


def test_loop_sim_limits():
    loop = Loop(fake_core.Limits(max_linear=0.4, max_angular=1.25))
    loop.mission, loop.linear = 'RUNUP', 0.28
    loop.spin(3.0)
    assert loop.speed() == pytest.approx(0.28)


def test_yaw_lag_follows_command_and_stops_at_once():
    assert fake_core.YawLag(0.0).step((0.1, 0.5), 1.0) == (0.1, 0.5)
    lag = fake_core.YawLag(1.0)
    lag.step((0.1, 0.5), 0.0)
    for i in range(1, 51):
        v, w = lag.step((0.1, 0.5), i * 0.02)
    # Через одну постоянную времени набирается 63 % команды.
    assert v == 0.1 and w == pytest.approx(0.316, abs=0.002)
    assert lag.step((0.0, 0.0), 1.02) == (0.0, 0.0)
