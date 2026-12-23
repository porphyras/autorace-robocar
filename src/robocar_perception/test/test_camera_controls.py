import cv2
import numpy as np
from robocar_perception import camera_controls as controls


class FakeCamera:
    """Поддельная камера: цвет пола зависит от баланса белого, а яркость от выдержки."""

    def __init__(self, scene=5000, light=0.8, locked=()):
        self.scene, self.light, self.locked = scene, light, locked
        self.values = {cv2.CAP_PROP_AUTO_WB: 1,
                       cv2.CAP_PROP_AUTO_EXPOSURE: controls.AUTO_EXPOSURE,
                       cv2.CAP_PROP_WB_TEMPERATURE: 4000, cv2.CAP_PROP_EXPOSURE: 50}

    def set(self, prop, value):  # noqa: A003
        if prop in self.locked:
            return False
        self.values[prop] = value
        return True

    def get(self, prop):
        return self.values[prop]

    def read(self):
        temperature = self.scene if self.values[cv2.CAP_PROP_AUTO_WB] \
            else self.values[cv2.CAP_PROP_WB_TEMPERATURE]
        auto = self.values[cv2.CAP_PROP_AUTO_EXPOSURE] == controls.AUTO_EXPOSURE
        exposure = 120 if auto else self.values[cv2.CAP_PROP_EXPOSURE]
        value = min(255.0, self.light * exposure)
        # Чем выше температура в настройке, тем теплее снимок.
        blue = value * min(1.0, self.scene / temperature)
        red = value * min(1.0, temperature / self.scene)
        return True, np.full((48, 64, 3), (blue, value, red), np.uint8)


def test_zero_does_not_touch_camera():
    cap = FakeCamera()
    before = dict(cap.values)
    assert controls.apply(cap, 0, 0) == ''
    assert cap.values == before


def test_apply_switches_automatics_off():
    cap = FakeCamera()
    assert controls.apply(cap, 4600, 100) == 'баланс белого 4600, выдержка 100'
    assert cap.values[cv2.CAP_PROP_AUTO_WB] == 0
    assert cap.values[cv2.CAP_PROP_AUTO_EXPOSURE] == controls.MANUAL_EXPOSURE
    controls.automatic(cap)
    assert cap.values[cv2.CAP_PROP_AUTO_WB] == 1
    assert cap.values[cv2.CAP_PROP_AUTO_EXPOSURE] == controls.AUTO_EXPOSURE


def test_apply_reports_refused_value():
    cap = FakeCamera(locked=(cv2.CAP_PROP_EXPOSURE,))
    assert controls.apply(cap, 4600, 200) == \
        'баланс белого 4600, выдержка 200 НЕ ПРИНЯТ, у камеры 50'


def test_fit_repeats_automatic_picture():
    cap = FakeCamera(scene=5000)
    log = []
    assert controls.fit(cap, range(2800, 6600, 200), (30, 60, 120, 240), log.append) \
        == (5000, 120)
    assert cap.values[cv2.CAP_PROP_AUTO_WB] == 0
    assert log[0].startswith('автоматика')


def test_fit_without_manual_exposure_keeps_it_automatic():
    cap = FakeCamera(locked=(cv2.CAP_PROP_EXPOSURE,))
    assert controls.fit(cap, (4000, 5000), (100, 200), lambda text: None) == (5000, 0)
