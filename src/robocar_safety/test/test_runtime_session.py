import math

import pytest
from robocar_safety import runtime_session as session
from robocar_safety.runtime_session import (ACTIVE, BLOCKED, ENABLE, ENABLING, FORWARD,
                                            GUIDED, HOLD, LOG, MODE, RETRY, STOPPED,
                                            SWITCHING, WAIT_GUIDED, WAIT_HOLD)


def status(mode=HOLD, armed=True, flying=True, failsafe=(), vehicle_type=session.ROVER):
    return session.Status(vehicle_type, armed, mode, flying, failsafe)


class Rig:
    """Сессия со своими часами. Копит действия, кроме записей в журнал."""

    def __init__(self, **cfg):
        self.s = session.Session(session.SessionConfig(**cfg))
        self.now = 100.0
        self.actions = []
        # Pixhawk повторяет статус раз в 0.5 с, даже если ничего не изменилось.
        self.rover = None
        self.rover_sent = 0.0

    def take(self):
        actions, self.actions = self.actions, []
        return actions

    def add(self, actions):
        self.actions += [a for a in actions if a[0] != LOG]

    def wait(self, dt):
        """Пропустить dt секунд с шагом таймера 0.05 с."""
        end = self.now + dt
        while self.now < end - 1e-9:
            self.now = min(end, self.now + 0.05)
            if self.rover is not None and self.now - self.rover_sent >= 0.5:
                self.status(**self.rover)
            self.add(self.s.tick(self.now))

    def status(self, **kwargs):
        self.rover = kwargs
        self.rover_sent = self.now
        self.add(self.s.on_status(self.now, status(**kwargs)))

    def cmd(self, linear=0.2, angular=0.1, frame='base_link', age=0.01, values=None):
        values = values or (linear, 0.0, 0.0, 0.0, 0.0, angular)
        self.add(self.s.on_command(self.now, values, frame, age))

    def reason(self, text='ok'):
        self.add(self.s.on_stop_reason(self.now, text))

    def mission(self, state):
        self.s.on_mission_state(state)

    def mode_result(self, action, ok=True, curr_mode=None):
        mode, epoch = action[1], action[2]
        self.add(self.s.on_mode_result(self.now, epoch, mode, ok,
                                       mode if curr_mode is None else curr_mode))

    def enable_result(self, action, ok=True, message='Enabled; send a new stamped command'):
        self.add(self.s.on_enable_result(self.now, action[1], ok, message))

    def start(self):
        """Первый пуск: Pixhawk в Hold, пришла команда движения, управление включилось."""
        self.mission('WAIT_GREEN')
        self.reason()
        self.status(mode=HOLD)
        self.wait(1.0)
        self.cmd()
        self.resume_from_switching()

    def resume_from_switching(self):
        """Пройти шаги от запроса Guided до пересылки команд."""
        guided, = self.take()
        assert guided[:2] == (MODE, GUIDED)
        self.mode_result(guided)
        assert self.s.state == WAIT_GUIDED
        self.status(mode=GUIDED)
        self.wait(0.15)
        enable, = self.take()
        assert enable[0] == ENABLE
        self.enable_result(enable)
        assert self.s.state == ACTIVE

    def planned_stop(self, state='BRAKE_STOP'):
        self.mission(state)
        self.cmd(0.0, 0.0)
        self.reason()
        assert self.take() == [(FORWARD, 0.0, 0.0)]


def test_waits_stopped_until_first_motion_command():
    rig = Rig()
    rig.mission('WAIT_GREEN')
    rig.status(mode=HOLD)
    # Пока робот ещё не ехал, остановки защитой и нули ничего не меняют.
    rig.reason('camera_missing')
    rig.cmd(0.0, 0.0)
    rig.reason('command_timeout')
    rig.cmd(0.0, 0.0)
    rig.reason('ok')
    rig.wait(2.0)
    assert rig.take() == []
    assert rig.s.text == 'STOPPED initial'


def test_first_start_switches_to_guided_and_enables():
    rig = Rig()
    rig.start()
    assert rig.s.resumes == 1
    rig.cmd(0.2, -0.3)
    assert rig.take() == [(FORWARD, 0.2, -0.3)]


def test_commands_are_not_forwarded_during_resume():
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    rig.cmd()
    assert rig.s.state == SWITCHING
    rig.cmd()
    rig.cmd()
    assert [a[0] for a in rig.take()] == [MODE]


def test_planned_stop_then_hold_guided_enable_forward():
    rig = Rig()
    rig.start()
    rig.planned_stop()
    # Повторные нули в runtime не идут.
    rig.cmd(0.0, 0.0)
    rig.cmd(0.0, 0.0)
    assert rig.take() == []
    assert rig.s.text == 'STOPPED planned'
    rig.wait(1.5)
    rig.mission('CRUISE')
    rig.cmd()
    # Hold ещё не включился, поэтому Guided просить рано.
    assert rig.s.state == WAIT_HOLD
    assert rig.take() == []
    rig.status(mode=HOLD)
    rig.cmd()
    assert rig.take() == []
    rig.wait(0.25)
    rig.cmd()
    rig.resume_from_switching()
    assert rig.s.resumes == 2
    rig.cmd(0.15, 0.0)
    assert rig.take() == [(FORWARD, 0.15, 0.0)]


def test_hold_seen_long_ago_gives_immediate_guided_request():
    rig = Rig()
    rig.start()
    rig.planned_stop('GATE')
    rig.status(mode=HOLD)
    rig.wait(3.0)
    rig.cmd()
    assert rig.s.state == SWITCHING


def test_protection_stop_waits_for_operator():
    rig = Rig()
    rig.start()
    rig.mission('CRUISE')
    rig.cmd(0.0, 0.0)
    assert rig.take() == [(FORWARD, 0.0, 0.0)]
    rig.reason('obstacle')
    assert rig.s.state == BLOCKED
    assert 'obstacle' in rig.s.text
    rig.status(mode=HOLD)
    rig.reason('ok')
    rig.wait(1.0)
    rig.cmd()
    rig.wait(1.0)
    rig.cmd()
    assert rig.take() == []
    assert rig.s.state == BLOCKED
    # Оператор разрешил, дальше всё как обычно.
    assert rig.s.operator_resume(rig.now)
    rig.cmd()
    rig.resume_from_switching()


def test_protection_reason_seen_before_zero():
    rig = Rig()
    rig.start()
    rig.reason('camera_stale')
    rig.cmd(0.0, 0.0)
    assert rig.take() == [(FORWARD, 0.0, 0.0)]
    assert rig.s.state == BLOCKED


def test_protection_resume_can_be_allowed():
    rig = Rig(resume_after_protection=True)
    rig.start()
    rig.cmd(0.0, 0.0)
    rig.reason('scan_stale')
    assert rig.s.text == 'STOPPED protection'
    rig.take()
    rig.status(mode=HOLD)
    rig.reason('ok')
    rig.wait(0.3)
    rig.cmd()
    rig.resume_from_switching()


def test_protection_while_already_stopped_does_not_block():
    rig = Rig()
    rig.start()
    rig.planned_stop('PARKING')
    rig.status(mode=HOLD)
    rig.reason('camera_stale')
    rig.cmd(0.0, 0.0)
    rig.reason('ok')
    rig.wait(0.5)
    rig.cmd()
    assert rig.s.state == SWITCHING


def test_lane_loss_resumes_by_default():
    rig = Rig()
    rig.start()
    rig.planned_stop('CRUISE')
    assert rig.s.text == 'STOPPED lane_lost'
    rig.status(mode=HOLD)
    rig.wait(0.3)
    rig.cmd()
    assert rig.s.state == SWITCHING
    assert rig.s.cause == session.LANE_LOST


def test_lane_loss_can_wait_for_operator():
    rig = Rig(resume_after_lane_loss=False)
    rig.start()
    rig.planned_stop('RUNUP')
    rig.status(mode=HOLD)
    rig.wait(0.3)
    rig.cmd()
    assert rig.s.state == BLOCKED
    assert rig.take() == []


def test_state_published_after_zero_makes_stop_planned():
    rig = Rig(resume_after_lane_loss=False)
    rig.start()
    rig.mission('RUNUP')
    rig.cmd(0.0, 0.0)
    # Стейт-машина публикует состояние уже после команды.
    rig.mission('BRAKE_STOP')
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.5)
    rig.mission('CRUISE')
    rig.cmd()
    assert rig.s.cause == session.PLANNED
    assert rig.s.state == SWITCHING


def test_enable_refused_retries_through_own_hold():
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    rig.cmd()
    guided, = rig.take()
    rig.mode_result(guided)
    rig.status(mode=GUIDED)
    rig.wait(0.15)
    enable, = rig.take()
    rig.enable_result(enable, ok=False, message='waiting for /ap/status Hold=4 after stop')
    assert rig.s.state == RETRY
    rig.cmd()
    rig.wait(0.35)
    hold, = rig.take()
    assert hold[:2] == (MODE, HOLD)
    assert rig.s.state == WAIT_HOLD
    # Старый Hold не считается, нужен новый статус после запроса.
    rig.cmd()
    rig.wait(0.3)
    assert rig.take() == []
    rig.status(mode=HOLD)
    rig.cmd()
    rig.wait(0.25)
    rig.cmd()
    rig.resume_from_switching()
    assert rig.s.attempt == 2


def test_enable_refused_every_time_blocks_and_returns_to_hold():
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    for attempt in range(3):
        rig.cmd()
        if attempt:
            rig.wait(0.35)
            hold, = rig.take()
            assert hold[:2] == (MODE, HOLD)
            rig.status(mode=HOLD)
            rig.cmd()
            rig.wait(0.25)
        rig.cmd()
        guided, = rig.take()
        rig.mode_result(guided)
        rig.status(mode=GUIDED)
        rig.cmd()
        rig.wait(0.15)
        enable, = rig.take()
        rig.enable_result(enable, ok=False, message='no valid /odom')
    assert rig.s.state == BLOCKED
    assert 'no valid /odom' in rig.s.text
    # Если включить не удалось, Pixhawk возвращается в Hold.
    assert [a[:2] for a in rig.take()] == [(MODE, HOLD)]
    rig.cmd()
    rig.wait(1.0)
    assert rig.take() == []


def test_hold_not_confirmed_requests_hold_then_fails():
    rig = Rig(max_attempts=1)
    rig.start()
    rig.planned_stop()
    rig.status(mode=GUIDED)
    rig.cmd()
    for _ in range(22):
        rig.wait(0.05)
        rig.status(mode=GUIDED)
        rig.cmd()
    # Через hold_timeout сессия просит Hold сама.
    assert [a[:2] for a in rig.take()] == [(MODE, HOLD)]
    assert rig.s.state == WAIT_HOLD
    for _ in range(25):
        rig.wait(0.05)
        rig.status(mode=GUIDED)
        rig.cmd()
    assert rig.s.state == BLOCKED
    assert 'Hold не подтверждён' in rig.s.text


def test_guided_rejected_then_retry():
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    rig.cmd()
    guided, = rig.take()
    rig.mode_result(guided, ok=False, curr_mode=HOLD)
    assert rig.s.state == RETRY


@pytest.mark.parametrize('state', [SWITCHING, ENABLING])
def test_service_timeout_fails_attempt(state):
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    rig.cmd()
    if state == ENABLING:
        guided, = rig.take()
        rig.mode_result(guided)
        rig.status(mode=GUIDED)
        rig.wait(0.15)
    assert rig.s.state == state
    for _ in range(11):
        rig.wait(0.15)
        rig.status(mode=GUIDED if state == ENABLING else HOLD)
        rig.cmd()
    assert rig.s.state in (RETRY, WAIT_HOLD)
    assert rig.s.attempt == 2


def test_guided_not_confirmed_fails_attempt():
    rig = Rig()
    rig.reason()
    rig.status(mode=HOLD)
    rig.wait(1.0)
    rig.cmd()
    guided, = rig.take()
    rig.mode_result(guided)
    for _ in range(7):
        rig.wait(0.15)
        rig.status(mode=HOLD)
        rig.cmd()
    assert rig.take() == []
    assert rig.s.state == RETRY


def test_zero_during_resume_aborts_and_returns_to_hold():
    rig = Rig()
    rig.start()
    rig.planned_stop()
    rig.status(mode=HOLD)
    rig.wait(1.5)
    rig.cmd()
    guided, = rig.take()
    rig.mode_result(guided)
    rig.status(mode=GUIDED)
    rig.wait(0.15)
    enable, = rig.take()
    rig.cmd(0.0, 0.0)
    assert rig.s.state == STOPPED
    assert [a[:2] for a in rig.take()] == [(MODE, HOLD)]
    # Запоздавший ответ enable пересылку не включает.
    rig.enable_result(enable)
    assert rig.s.state == STOPPED
    rig.cmd()
    assert rig.s.state == WAIT_HOLD
    assert rig.take() == []


def test_zero_before_any_request_aborts_silently():
    rig = Rig()
    rig.start()
    rig.planned_stop()
    rig.cmd()
    assert rig.s.state == WAIT_HOLD
    rig.cmd(0.0, 0.0)
    assert rig.s.state == STOPPED
    assert rig.take() == []


def test_motion_commands_ceased_aborts_resume():
    rig = Rig()
    rig.start()
    rig.planned_stop()
    rig.cmd()
    rig.wait(0.6)
    assert rig.s.state == STOPPED


@pytest.mark.parametrize('kwargs, text', [
    ({'mode': HOLD}, 'вышел из Guided'),
    ({'mode': 0}, 'вышел из Guided'),
    ({'mode': GUIDED, 'armed': False, 'flying': False}, 'Disarm'),
    ({'mode': GUIDED, 'flying': False}, 'Safety'),
    ({'mode': GUIDED, 'failsafe': (23,)}, 'failsafe'),
])
def test_session_ended_by_runtime_or_operator_blocks(kwargs, text):
    rig = Rig()
    rig.start()
    rig.status(**kwargs)
    assert rig.s.state == BLOCKED
    assert text in rig.s.text
    assert rig.take() == [(FORWARD, 0.0, 0.0)]
    rig.status(mode=HOLD)
    rig.cmd()
    rig.wait(1.0)
    assert rig.take() == []


def test_stale_status_blocks_active_session():
    rig = Rig()
    rig.start()
    rig.rover = None
    rig.wait(1.6)
    assert rig.s.state == BLOCKED
    assert '/ap/status' in rig.s.text


@pytest.mark.parametrize('kwargs, text', [
    ({'armed': False, 'flying': False}, 'Disarm'),
    ({'flying': False}, 'Safety'),
    ({'mode': 0}, 'режим Rover 0'),
    ({'vehicle_type': 2}, 'Rover'),
])
def test_rover_not_prepared_blocks_first_start(kwargs, text):
    rig = Rig()
    rig.reason()
    rig.status(**kwargs)
    rig.wait(1.0)
    rig.cmd()
    assert rig.s.state == BLOCKED
    assert text in rig.s.text
    assert rig.take() == []


def test_guided_selected_before_start_goes_through_hold():
    rig = Rig()
    rig.reason()
    rig.status(mode=GUIDED)
    rig.cmd()
    for _ in range(11):
        rig.wait(0.15)
        rig.status(mode=GUIDED)
        rig.cmd()
    assert [a[:2] for a in rig.take()] == [(MODE, HOLD)]
    rig.status(mode=HOLD)
    rig.cmd()
    rig.wait(0.25)
    rig.cmd()
    rig.resume_from_switching()


def test_no_status_fails_attempts_and_blocks():
    rig = Rig(max_attempts=2)
    rig.reason()
    for _ in range(40):
        rig.cmd()
        rig.wait(0.15)
    assert rig.s.state == BLOCKED
    assert '/ap/status' in rig.s.text


def test_unknown_stop_reason_blocks():
    rig = Rig()
    rig.start()
    rig.cmd(0.0, 0.0)
    rig.take()
    rig.cmd()
    assert rig.s.state == STOPPED
    rig.wait(1.1)
    assert rig.s.state == BLOCKED
    assert 'stop_reason' in rig.s.text


@pytest.mark.parametrize('values, frame', [
    ((0.2, 0.0, 0.0, 0.0, 0.0, 0.1), 'odom'),
    ((0.2, 0.0, 0.0, 0.0, 0.0, 0.1), ''),
    ((0.2, 0.1, 0.0, 0.0, 0.0, 0.1), 'base_link'),
    ((0.2, 0.0, 0.0, 0.0, 0.3, 0.1), 'base_link'),
    ((math.nan, 0.0, 0.0, 0.0, 0.0, 0.1), 'base_link'),
    ((0.2, 0.0, 0.0, 0.0, 0.0, math.inf), 'base_link'),
])
def test_invalid_command_stops_and_blocks(values, frame):
    rig = Rig()
    rig.start()
    rig.cmd(values=values, frame=frame)
    assert rig.take() == [(FORWARD, 0.0, 0.0)]
    assert rig.s.state == BLOCKED
    rig.cmd()
    assert rig.take() == []


@pytest.mark.parametrize('age', [0.31, 5.0, -0.06])
def test_stale_or_future_command_is_dropped(age):
    rig = Rig()
    rig.start()
    rig.cmd(age=age)
    assert rig.take() == []
    assert rig.s.state == ACTIVE
    rig.cmd(age=0.29)
    assert rig.take() == [(FORWARD, 0.2, 0.1)]


def test_stale_zero_does_not_end_session():
    rig = Rig()
    rig.start()
    rig.cmd(0.0, 0.0, age=1.0)
    assert rig.take() == []
    assert rig.s.state == ACTIVE


def test_turn_in_place_is_motion():
    rig = Rig()
    rig.start()
    rig.cmd(0.0, 0.5)
    rig.cmd(-0.1, 0.0)
    assert rig.take() == [(FORWARD, 0.0, 0.5), (FORWARD, -0.1, 0.0)]


def test_operator_resume_only_when_blocked():
    rig = Rig()
    assert not rig.s.operator_resume(rig.now)
    rig.start()
    assert not rig.s.operator_resume(rig.now)


def test_shutdown_closes_active_session():
    rig = Rig()
    assert rig.s.shutdown() == []
    rig.start()
    assert rig.s.shutdown() == [(FORWARD, 0.0, 0.0)]


def test_command_problem():
    ok = (0.1, 0.0, 0.0, 0.0, 0.0, -0.2)
    assert session.command_problem(ok, 'base_link') == ''
    assert 'base_link' in session.command_problem(ok, 'base_footprint')
    assert session.command_problem((0.1, 0.0, 0.2, 0.0, 0.0, 0.0), 'base_link')


@pytest.mark.parametrize('kwargs', [
    {'max_command_age': 0.5},
    {'max_command_age': 0.0},
    {'hold_timeout': -1.0},
    {'hold_dwell': -0.1},
    {'max_attempts': 0},
    {'status_timeout': math.nan},
])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        session.Session(session.SessionConfig(**kwargs))
