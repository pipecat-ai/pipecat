"""Optional Nytro-accelerated PCM16 audio helpers for Pipecat.

Zero hard dependency: if ``nytro`` is not installed, all helpers report
unavailable and callers fall back transparently to NumPy.
"""

from __future__ import annotations

try:
    from nytro.stdlib.audio import (
        g711_alaw_decode as _nytro_alaw_decode,
        g711_alaw_encode as _nytro_alaw_encode,
        g711_ulaw_decode as _nytro_ulaw_decode,
        g711_ulaw_encode as _nytro_ulaw_encode,
        pcm16_mix_gain_clip_u8 as _nytro_mix_gain_clip,
        pcm16_rms_dbfs_u8 as _nytro_rms_dbfs,
    )

    HAS_NYTRO_AUDIO = True
except Exception:  # pragma: no cover - optional acceleration
    _nytro_mix_gain_clip = None
    _nytro_rms_dbfs = None
    _nytro_ulaw_encode = None
    _nytro_ulaw_decode = None
    _nytro_alaw_encode = None
    _nytro_alaw_decode = None
    HAS_NYTRO_AUDIO = False


def mix_pcm16(audio1: object, audio2: object, gain1: float = 1.0, gain2: float = 1.0) -> bytes | None:
    """Fuse two equal-length LE PCM16 streams with gain and saturating clip.

    Accepts raw bytes/memoryviews or contiguous int16 arrays (zero-copy).
    Returns ``None`` when Nytro is unavailable or inputs are out of range so
    callers fall back to NumPy with zero behavioral change.
    """
    if not HAS_NYTRO_AUDIO or _nytro_mix_gain_clip is None:
        return None
    if not (-16.0 <= gain1 <= 16.0 and -16.0 <= gain2 <= 16.0):
        return None
    try:
        mv1 = memoryview(audio1).cast("B")
        mv2 = memoryview(audio2).cast("B")
    except TypeError:
        return None
    n = mv1.nbytes
    if n == 0 or n != mv2.nbytes or (n & 1) != 0:
        return None
    return bytes(_nytro_mix_gain_clip(mv1, mv2, gain1, gain2))


def scale_pcm16(audio: bytes, factor: float) -> bytes | None:
    """Scale LE PCM16 stream by ``factor`` with saturating clip using Nytro."""
    if not HAS_NYTRO_AUDIO or _nytro_mix_gain_clip is None:
        return None
    n = len(audio)
    if n == 0 or (n & 1) != 0 or not (-16.0 <= factor <= 16.0):
        return None
    # Zero buffer of matching length is avoided for tiny chunks by gating in caller
    return bytes(_nytro_mix_gain_clip(audio, audio, factor, 0.0))


def is_silence_pcm16(pcm_bytes: bytes, threshold_int16: int) -> bool | None:
    """Single-pass verified peak amplitude check directly on LE PCM16 bytes."""
    if not HAS_NYTRO_AUDIO or _nytro_rms_dbfs is None:
        return None
    n = len(pcm_bytes)
    if n == 0 or (n & 1) != 0:
        return None
    _, peak_norm, _ = _nytro_rms_dbfs(pcm_bytes)
    # pcm16_rms_dbfs_u8 normalizes peak by 32768.0
    return (peak_norm * 32768.0) <= float(threshold_int16)


def rms_dbfs_pcm16(pcm_bytes: bytes) -> tuple[float, float, float] | None:
    """Single-pass verified ``(rms, peak, dbfs)`` directly on LE PCM16 bytes."""
    if not HAS_NYTRO_AUDIO or _nytro_rms_dbfs is None:
        return None
    n = len(pcm_bytes)
    if n == 0 or (n & 1) != 0:
        return None
    return _nytro_rms_dbfs(pcm_bytes)
