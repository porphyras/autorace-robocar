import numpy as np
import pytest
from robocar_perception.image_codec import covered


@pytest.mark.parametrize('colour', [(3, 3, 3), (20, 25, 60), (70, 80, 130)])
def test_covered_lens(colour):
    # Под ладонью кадр почти одного цвета, тёмный или осветлённый камерой.
    noise = np.random.default_rng(0).normal(0, 8, (480, 640, 1))
    image = np.clip(np.full((480, 640, 3), colour, float) + noise, 0, 255).astype(np.uint8)
    assert covered(image, 60.0)


def test_track_is_not_covered():
    image = np.full((480, 640, 3), (91, 74, 55), np.uint8)
    image[:, :120] = image[:160] = 210
    assert not covered(image, 60.0)
    assert not covered(image // 3, 30.0)
