"""Normalisation statistics for Sentinel-2, used by the UniverSat backbone wrapper.

UniverSat's "s2" registry entry expects the same canonical 10-band order used
by AnySat/DOFA: [B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12] at 10 m/pixel.
We reuse the DOFA-derived fallback stats already validated for the AnySat
wrapper; swap in FLOGA-specific stats via BackboneConfig.s2_mean/s2_std once
computed.
"""

from __future__ import annotations
from typing import List, Tuple

_DOFA_S2_MEAN_9 = [
    114.1099739, 114.81779093, 126.63977424, 84.33539309,
    97.84789168, 103.94461911, 101.435633, 72.32804172,
    56.66528851,
]
_DOFA_S2_STD_9 = [
    77.84352553, 69.96844919, 67.42465279, 64.57022983, 61.72545487,
    61.34187099, 60.29744676, 47.88519516, 42.55886798,
]


def _expand_9_to_10(values_9: List[float]) -> List[float]:
    assert len(values_9) == 9
    out = list(values_9[:7])
    out.append(values_9[6])
    out.extend(values_9[7:])
    return out


FALLBACK_S2_MEAN: List[float] = _expand_9_to_10(_DOFA_S2_MEAN_9)
FALLBACK_S2_STD: List[float] = _expand_9_to_10(_DOFA_S2_STD_9)


def get_s2_norm_stats(
    custom_mean: List[float] | None = None,
    custom_std: List[float] | None = None,
) -> Tuple[List[float], List[float]]:
    if custom_mean is not None and custom_std is not None:
        if len(custom_mean) != 10 or len(custom_std) != 10:
            raise ValueError(
                f"Custom S2 stats must have length 10; got "
                f"mean={len(custom_mean)}, std={len(custom_std)}"
            )
        return list(custom_mean), list(custom_std)
    return list(FALLBACK_S2_MEAN), list(FALLBACK_S2_STD)


__all__ = ["FALLBACK_S2_MEAN", "FALLBACK_S2_STD", "get_s2_norm_stats"]