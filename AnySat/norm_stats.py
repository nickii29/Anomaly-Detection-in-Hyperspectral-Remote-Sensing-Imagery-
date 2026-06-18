"""Normalisation statistics for Sentinel-2 used by the AnySat backbone wrapper.

AnySat expects S2 input normalised as (x - mean) / std with **10 channels** in
the canonical order:
    [B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12]
at 10 m/pixel.

The original AnySat codebase computes per-dataset PASTIS statistics on the fly
and stores them in NORM_*.json files. Because those files are produced from
training data and not shipped with the repo, we keep here a sane fallback that
is *close enough* for SR-style L2A data scaled by 10000 (typical Sentinel-2
representation, also used in DOFA).

Recommended workflow:
    1. First quick run with FALLBACK_S2 stats (lets you check the plumbing).
    2. Compute proper FLOGA-specific statistics with `compute_floga_s2_stats.py`
       and pass them to BackboneConfig.s2_mean / s2_std.

DOFA reference values are for **9 bands** in the order:
    [B2, B3, B4, B5, B6, B7, B8, B11, B12]
(see AnySat src/data/transforms/transform.py, TransformDOFA). We expand them
to **10 bands** by replicating B8 into the B8a slot, which is acceptable as a
first guess because B8 (842nm) and B8a (865nm) are spectrally adjacent.
"""

from __future__ import annotations

from typing import List, Tuple


# --- DOFA S2 stats (9 bands, B2..B7, B8, B11, B12) ---------------------------
_DOFA_S2_MEAN_9 = [
    114.1099739, 114.81779093, 126.63977424,  84.33539309,
     97.84789168, 103.94461911, 101.435633,    72.32804172,
     56.66528851,
]
_DOFA_S2_STD_9 = [
    77.84352553, 69.96844919, 67.42465279, 64.57022983, 61.72545487,
    61.34187099, 60.29744676, 47.88519516, 42.55886798,
]


def _expand_9_to_10(values_9: List[float]) -> List[float]:
    """Expand a 9-band vector to 10 bands by duplicating B8 (idx 6) for B8a.

    Input order (9):  B2, B3, B4, B5, B6, B7, B8,       B11, B12
    Output order (10): B2, B3, B4, B5, B6, B7, B8, B8a, B11, B12
    """
    assert len(values_9) == 9
    out = list(values_9[:7])               # B2..B8
    out.append(values_9[6])                # B8a := copy of B8
    out.extend(values_9[7:])               # B11, B12
    return out


# 10-channel fallback in the order expected by AnySat S2 projector.
FALLBACK_S2_MEAN: List[float] = _expand_9_to_10(_DOFA_S2_MEAN_9)
FALLBACK_S2_STD: List[float] = _expand_9_to_10(_DOFA_S2_STD_9)


def get_s2_norm_stats(
    custom_mean: List[float] | None = None,
    custom_std: List[float] | None = None,
) -> Tuple[List[float], List[float]]:
    """Return (mean, std) tensors for S2 normalisation, 10 channels long.

    If a custom pair is provided it is used as-is. Otherwise the DOFA-derived
    fallback is returned.
    """
    if custom_mean is not None and custom_std is not None:
        if len(custom_mean) != 10 or len(custom_std) != 10:
            raise ValueError(
                f"Custom S2 stats must have length 10; got "
                f"mean={len(custom_mean)}, std={len(custom_std)}"
            )
        return list(custom_mean), list(custom_std)

    return list(FALLBACK_S2_MEAN), list(FALLBACK_S2_STD)


__all__ = ["FALLBACK_S2_MEAN", "FALLBACK_S2_STD", "get_s2_norm_stats"]
