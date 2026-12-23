# AutoRace 2026: код робота

Робот robocar (Orange Pi 5, Pixhawk, камера, лидар RPLIDAR C1) сам проходит круг: светофор, торможение, неровности, зигзаг, стройка, парковка, шлагбаум, финиш.

На трассе робот проезжает круг без помощи примерно за 3 минуты при лимите 4.

## Из чего состоит

| Часть | Пакет | Что делает |
|---|---|---|
| Восприятие | `robocar_perception` | что видно в кадре: ленты, лампы светофора, зона торможения, стоп-линия, клетки, финиш |
| Лидар | `robocar_lidar` | где блоки стройки, опущена ли стрела, какая клетка занята |
| Управление | `robocar_control` | скорость и поворот: по полосе, между блоками, в парковке |
| Стейт-машина | `robocar_mission` | порядок испытаний, когда каждое начать и закончить |
| Безопасность | `robocar_safety` | остановка по препятствию и потере датчиков, включение моторов |

`robocar_bringup` — запуск и параметры, `robocar_sim_tools` — помехи датчиков и имитация Pixhawk для симулятора.

Зависимости идут в одну сторону: стейт-машина использует управление, лидар и восприятие, а они о ней не знают. Безопасность не зависит ни от кого.

## Как связаны узлы

```
камера ── /camera/image_raw ─┬─> lane_controller ── lane/cmd_vel ─> mission ── cmd_vel_raw ─> safety_gate
                             ├─> mission                                                          │
                             └─> safety_gate                                                cmd_vel_safe
лидар ─── /scan ────────────────> mission, safety_gate                                            │
Pixhawk ─ /odom, /imu ──────────> mission                                                         v
Pixhawk <── robocar_runtime <── /cmd_vel ──────────────────────────────────────────────────── platform
```

`lane_controller` всегда ведёт по полосе. `mission` либо пропускает его команду дальше, либо подменяет своей: стоять на красный, объезжать блоки, парковаться. `safety_gate` последним решает, можно ли ехать.

## Запуск на роботе

```bash
tools/robot/deploy.sh             # с ноутбука: поставить код и собрать
ssh -t robocar ./race.sh look     # проверка без движения
ssh -t robocar ./race.sh          # заезд: ждёт зелёного, на финише снимает взвод
```

`./race.sh from_construction` (`from_parking`, `from_gate`) начинает с середины трассы, без светофора.

Параметры читаются по порядку, поздний файл важнее: `src/robocar_bringup/config/robocar.yaml` (значения для симулятора), `tools/robot/track.yaml` (камера и цвета настоящей трассы), `tools/robot/race.yaml` (скорости и стройка).

Предел скорости в пакете курса `robocar_runtime` поднят до 0.35 м/с и 0.7 рад/с, правка лежит в [runtime_limits.patch](tools/robot/runtime_limits.patch).

## Сборка и тесты

```bash
colcon build
source install/setup.bash
colcon test && colcon test-result --verbose
```

Нужны ROS 2, OpenCV и NumPy. На роботе ещё `ardupilot_msgs` и `robocar_runtime` из руководства курса.
