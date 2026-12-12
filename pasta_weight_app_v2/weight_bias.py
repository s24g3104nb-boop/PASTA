"""一般画面の写真推定値に加える暫定値。検証用に補正前後の重さを両方残す。"""
from dataclasses import dataclass
import math

# 実測より約20 g軽く出たという利用者の報告に基づく暫定値。独立した試料での検証は今後行う。
WEIGHT_BIAS_CORRECTION_G = 20.0


@dataclass(frozen=True)
class PhotoWeightCorrection:
    raw_g: float

    @property
    def corrected_g(self):
        return self.raw_g + WEIGHT_BIAS_CORRECTION_G

    def diagnostics(self):
        return dict(raw_photo_estimated_g=self.raw_g,
                    weight_bias_correction_g=WEIGHT_BIAS_CORRECTION_G,
                    corrected_photo_estimated_g=self.corrected_g)


def photo_weight_correction(weight):
    if weight is None or not math.isfinite(weight) or weight <= 0:
        return None
    return PhotoWeightCorrection(float(weight))
