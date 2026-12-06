import base64
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from browser_controls import decode_photo_payload
from photo_preview import adjusted_preview
from weight_bias import photo_weight_correction


@pytest.mark.parametrize('weight', [None, 0, -1, float('nan'), float('inf')])
def test_bias_requires_a_valid_positive_estimate(weight):
    assert photo_weight_correction(weight) is None


def test_bias_keeps_the_raw_estimate_for_repeated_rendering():
    result = photo_weight_correction(42.5)
    assert result.diagnostics() == {
        'raw_photo_estimated_g': 42.5,
        'weight_bias_correction_g': 20.0,
        'corrected_photo_estimated_g': 62.5,
    }
    assert result.corrected_g == 62.5
    assert photo_weight_correction(result.raw_g).corrected_g == result.corrected_g
    assert result.raw_g == 42.5


def test_native_capture_transport_keeps_original_bytes():
    original = bytes(range(256))
    assert decode_photo_payload(base64.b64encode(original).decode()) == original
    for invalid in ('', 'invalid!', None, 20):
        with pytest.raises(ValueError):
            decode_photo_payload(invalid)


def test_display_crop_and_rotation_leave_analysis_input_intact():
    rgb = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    original = rgb.copy()
    result = adjusted_preview(rgb, 90, (25, 0, 75, 50))
    np.testing.assert_array_equal(result, np.rot90(original[:3, 2:6], -1))
    np.testing.assert_array_equal(rgb, original)
