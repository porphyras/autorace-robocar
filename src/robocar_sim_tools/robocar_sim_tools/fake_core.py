"""Имитация robocar_runtime и Pixhawk для симулятора, без ROS."""

# Логика взята из robocar_runtime 0.1.1, классы ControlGuard и Runtime. Условия enable те же,
# остановка такая же: один ноль и запрос Hold.
# Одометрии, сверки часов по /ap/time и флага ap_estimator_verified здесь нет.

from dataclasses import dataclass
import math

from robocar_safety.runtime_session import GUIDED, HOLD, ROVER, Status

# Номера режимов, которые принимает /ap/mode_switch в Rover 4.7.
ROVER_MODES = (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15)


@dataclass(frozen=True)
class Limits:
    # Пределы и разгон, как в пакете курса.
    max_linear: float = 0.1
    max_angular: float = 0.3
    accel_linear: float = 0.25
    accel_angular: float = 0.75
    command_timeout: float = 0.3
    future_tolerance: float = 0.05
    status_timeout: float = 1.5
    sensor_timeout: float = 0.5

    def validate(self):
        values = (self.max_linear, self.max_angular, self.accel_linear, self.accel_angular,
                  self.command_timeout, self.status_timeout, self.sensor_timeout)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('пределы должны быть конечными и положительными')


class YawLag:
    """Робот набирает угловую скорость не сразу, а с постоянной времени tau."""

    def __init__(self, tau):
        self.tau = tau
        self.rate = 0.0
        self.time = None

    def step(self, velocity, now):
        dt = 0.0 if self.time is None else max(0.0, now - self.time)
        self.time = now
        if self.tau <= 0 or velocity == (0.0, 0.0):
            # Останавливается робот сразу.
            self.rate = velocity[1]
            return velocity
        self.rate += (velocity[1] - self.rate) * (1.0 - math.exp(-dt / self.tau))
        return velocity[0], self.rate


class ControlGuard:
    """Проверяет команду и её возраст, ограничивает скорость и разгон."""

    def __init__(self, limits):
        self.limits = limits
        self.enabled = False
        self.command = None
        self.output = (0.0, 0.0)

    def disable(self):
        self.enabled = False
        self.command = None
        self.output = (0.0, 0.0)

    def enable(self, ready):
        self.disable()
        self.enabled = bool(ready)
        return self.enabled

    def fresh(self, age):
        return -self.limits.future_tolerance <= age <= self.limits.command_timeout

    def receive(self, values, source_ns, wall_ns, mono, frame):
        age = (wall_ns - source_ns) * 1e-9
        if (frame != 'base_link' or not all(math.isfinite(v) for v in values) or
                any(abs(values[i]) > 1e-8 for i in (1, 2, 3, 4)) or
                source_ns <= 0 or not self.fresh(age)):
            self.disable()
            return False
        if self.enabled:
            self.command = values[0], values[5], source_ns, mono
        return True

    def step(self, ready, wall_ns, mono, dt):
        lim = self.limits
        if not ready:
            self.disable()
        if not self.enabled or self.command is None:
            return (0.0, 0.0)
        v, w, source_ns, received = self.command
        if mono - received > lim.command_timeout or not self.fresh((wall_ns - source_ns) * 1e-9):
            self.disable()
            return self.output
        targets = (max(-lim.max_linear, min(lim.max_linear, v)),
                   max(-lim.max_angular, min(lim.max_angular, w)))
        dt = max(0.0, min(0.1, dt))
        self.output = tuple(old + max(-rate * dt, min(rate * dt, new - old))
                            for old, new, rate in zip(self.output, targets,
                                                      (lim.accel_linear, lim.accel_angular)))
        return self.output


class Runtime:
    """Управление, как в robocar_runtime: enable, команды, остановка с запросом Hold."""

    def __init__(self, limits, send_command, request_hold, check_sensors=True):
        # send_command(v, w) отправляет скорость в /ap/cmd_vel. request_hold() просит режим
        # Hold, ответ приходит позже через on_hold_result.
        self.limits = limits
        self.guard = ControlGuard(limits)
        self.send_command = send_command
        self.request_hold = request_hold
        self.check_sensors = check_sensors
        self.control_owned = False
        self.stop_pending = False
        self.stop_wait_for_hold = self.hold_observed = False
        self.stop_error = ''
        self.stop_started = None
        self.stop_warned = False
        self.status = None
        self.status_received = None
        self.odom_received = self.scan_received = None
        self.mode_switch_ready = True
        self.last_tick = None
        self.messages = []

    def log(self, level, text):
        self.messages.append((level, text))

    def stop_control(self, reason, mono, explicit=False):
        owned = self.control_owned
        self.guard.disable()
        self.control_owned = False
        if not (owned or explicit) or self.stop_pending or self.stop_wait_for_hold:
            return
        status = self.status
        if status is None or status.vehicle_type != ROVER:
            self.stop_error = 'Unknown Rover state; use Safety/Disarm'
            self.log('error', self.stop_error)
            return
        # Если оператор уже снял взвод или выбрал другой режим, runtime не вмешивается.
        if not status.armed or status.mode != GUIDED:
            return
        self.stop_wait_for_hold = True
        self.hold_observed = False
        self.stop_started = mono
        self.stop_warned = False
        self.stop_error = ''
        # Отправить один ноль, после него команд больше не будет.
        self.send_command(0.0, 0.0)
        if not self.mode_switch_ready:
            self.stop_error = '/ap/mode_switch unavailable; use Safety/Disarm'
            self.log('error', self.stop_error)
            return
        try:
            self.stop_pending = True
            self.request_hold()
        except Exception as exc:  # noqa: B902
            self.stop_pending = False
            self.stop_error = f'Hold request failed: {exc}; use Safety/Disarm'
            self.log('error', self.stop_error)
        self.log('warning', 'Control stopped: ' + reason +
                 '; Hold requested, explicit Guided/enable required.')

    def on_hold_result(self, ok, curr_mode, error=''):
        self.stop_pending = False
        if error or not ok or curr_mode != HOLD:
            self.stop_error = f'Hold not confirmed: {error or "Rover rejected Hold"}; ' \
                'use Safety/Disarm'
            self.log('error', self.stop_error)
        else:
            self.stop_error = ''
            self.stop_wait_for_hold = not self.hold_observed

    def on_status(self, status, mono):
        self.status = status
        self.status_received = mono
        if not status.armed or status.mode != GUIDED or status.failsafe:
            self.guard.disable()
        if status.vehicle_type == ROVER and status.mode == HOLD:
            self.hold_observed = True
            self.stop_wait_for_hold = False
            if not self.stop_pending:
                self.stop_error = ''
        elif status.vehicle_type == ROVER and not status.armed and not self.stop_pending:
            self.stop_wait_for_hold = False
            self.stop_error = ''

    def on_odom(self, mono):
        self.odom_received = mono

    def on_scan(self, mono):
        self.scan_received = mono

    def readiness_problems(self, mono):
        lim = self.limits
        problems = []
        if not self.mode_switch_ready:
            problems.append('/ap/mode_switch unavailable for stopping')
        if self.stop_pending:
            problems.append('Hold request pending; control remains disabled')
        if self.stop_wait_for_hold:
            problems.append('waiting for /ap/status Hold=4 after stop')
        if self.stop_error:
            problems.append(self.stop_error)
        status = self.status
        if status is None or self.status_received is None:
            problems.append('waiting for /ap/status')
        else:
            if status.vehicle_type != ROVER:
                problems.append('vehicle_type is not Rover')
            if not status.armed:
                problems.append('Rover is Disarmed')
            if status.armed and not status.flying:
                problems.append('Rover 4.7.2 Safety not released (armed=true, flying=false)')
            if status.mode != GUIDED:
                problems.append(f'Rover mode={status.mode}, expected Guided=15')
            if status.failsafe:
                problems.append(f'Rover failsafe={list(status.failsafe)}')
            age = mono - self.status_received
            if age > lim.status_timeout:
                problems.append(f'/ap/status receipt age {age:.3f}s '
                                f'(limit {lim.status_timeout:.3f}s)')
        if self.check_sensors:
            for name, received in (('/odom', self.odom_received), ('/scan', self.scan_received)):
                if received is None:
                    problems.append(f'waiting for {name}')
                elif mono - received > lim.sensor_timeout:
                    problems.append(f'{name} stale: {mono - received:.3f}s')
        return problems

    def check_ready(self, mono):
        problems = self.readiness_problems(mono)
        return not problems, ('; '.join(problems) if problems else
                              'Ready; control enable is a separate action')

    def on_command(self, values, source_ns, wall_ns, mono, frame):
        accepted = self.guard.receive(values, source_ns, wall_ns, mono, frame)
        if self.control_owned and not self.guard.enabled:
            self.stop_control('invalid command', mono)
        elif accepted and self.control_owned and values[0] == 0.0 and values[5] == 0.0:
            self.stop_control('explicit zero command', mono)

    def enable(self, data, mono):
        """Ответить на /robocar/enable_control: (success, message)."""
        if not data:
            self.stop_control('explicit disable', mono, explicit=True)
            return not self.stop_error, (self.stop_error or (
                'Disabled; confirm Hold=4 in /ap/status'
                if self.stop_wait_for_hold or self.stop_pending else
                'Disabled; no active Guided control'))
        if self.control_owned:
            self.stop_control('enable repeated during an active session', mono)
            return False, 'Previous session stopped; select Guided and enable again'
        problems = self.readiness_problems(mono)
        success = self.guard.enable(not problems)
        self.control_owned = success
        if not success:
            self.log('warning', 'Control enable refused: ' + '; '.join(problems))
        return success, ('Enabled; send a new stamped command' if success else
                         '; '.join(problems))

    def tick(self, wall_ns, mono):
        problems = self.readiness_problems(mono)
        dt = 0.0 if self.last_tick is None else mono - self.last_tick
        v, w = self.guard.step(not problems, wall_ns, mono, dt)
        self.last_tick = mono
        if self.control_owned and not self.guard.enabled:
            self.stop_control('; '.join(problems) if problems else 'command expired', mono)
        elif self.control_owned and self.guard.command is not None:
            self.send_command(v, w)
        if (self.stop_started is not None and not self.stop_warned and
                (self.stop_pending or self.stop_wait_for_hold) and
                mono - self.stop_started > 1.0):
            self.stop_warned = True
            self.log('error', 'Hold unconfirmed after 1s; use Safety/Disarm. '
                     'No automatic resume.')


class Autopilot:
    """Упрощённый Pixhawk: режим, взвод, Safety, статус и выполнение команды."""

    def __init__(self, mode=HOLD, armed=True, safety_released=True, status_check=0.1,
                 status_keepalive=0.5, command_timeout=3.0):
        self.mode = mode
        self.armed = armed
        self.safety_released = safety_released
        # Статус проверяется раз в 0.1 с. Если он изменился, публикуется сразу, иначе раз
        # в 0.5 с.
        self.status_check = status_check
        self.status_keepalive = status_keepalive
        # Без новых команд Pixhawk в режиме Guided сам останавливает робота через 3 с.
        self.command_timeout = command_timeout
        self.command = None
        self.last_check = None
        self.last_status = None
        self.last_publish = None

    def status(self):
        # У Rover 4.7.2 flying значит, что моторы взведены и Safety снята.
        return Status(ROVER, self.armed, self.mode, self.armed and self.safety_released, ())

    def set_mode(self, mode):
        """Ответить на /ap/mode_switch: (status, curr_mode)."""
        if mode not in ROVER_MODES:
            return False, self.mode
        if mode != self.mode:
            self.command = None
        self.mode = mode
        return True, self.mode

    def arm(self, value):
        self.armed = bool(value)
        if not self.armed:
            self.command = None
        return True

    def on_command(self, v, w, now):
        if self.mode == GUIDED:
            self.command = (v, w, now)

    def velocity(self, now):
        """С какой скоростью робот едет сейчас."""
        if self.mode != GUIDED or not self.armed or not self.safety_released \
                or self.command is None or now - self.command[2] > self.command_timeout:
            return (0.0, 0.0)
        return self.command[:2]

    def poll_status(self, now):
        """Статус, если его пора публиковать, иначе None."""
        if self.last_check is not None and now - self.last_check < self.status_check - 1e-6:
            return None
        self.last_check = now
        status = self.status()
        if status != self.last_status or now - self.last_publish > self.status_keepalive:
            self.last_status = status
            self.last_publish = now
            return status
        return None


class FakeRobot:
    """Runtime и Pixhawk вместе."""

    def __init__(self, limits=Limits(), autopilot=None, hold_delay=0.05, tick_period=0.1,
                 check_sensors=True):
        limits.validate()
        self.ap = autopilot or Autopilot()
        self.runtime = Runtime(limits, self.send_command, self.request_hold, check_sensors)
        # Запрос Hold доходит до Pixhawk не сразу.
        self.hold_delay = hold_delay
        self.tick_period = tick_period
        self.hold_due = None
        self.now = 0.0
        self.last_tick = None
        self.ap_commands = []

    def send_command(self, v, w):
        self.ap.on_command(v, w, self.now)
        self.ap_commands.append((v, w))

    def request_hold(self):
        self.hold_due = self.now + self.hold_delay

    def on_command(self, values, source_ns, wall_ns, frame):
        self.now = wall_ns * 1e-9
        self.runtime.on_command(values, source_ns, wall_ns, self.now, frame)

    def enable(self, data, now):
        self.now = now
        return self.runtime.enable(data, now)

    def step(self, wall_ns):
        """Сделать шаг по времени. Вернуть статус, если его пора публиковать."""
        self.now = now = wall_ns * 1e-9
        if self.hold_due is not None and now >= self.hold_due:
            self.hold_due = None
            self.runtime.on_hold_result(*self.ap.set_mode(HOLD))
        if self.last_tick is None or now - self.last_tick >= self.tick_period - 1e-6:
            self.last_tick = now
            self.runtime.tick(wall_ns, now)
        status = self.ap.poll_status(now)
        if status is not None:
            self.runtime.on_status(status, now)
        return status
