#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import threading
import wave

import numpy as np
import pytest

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

SAMPLE_RATE = 16_000


@pytest.mark.asyncio
async def test_log_data_writes_a_wav_file_named_for_any_platform(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPECAT_SMART_TURN_LOG_DATA", "true")

    analyzer = LocalSmartTurnAnalyzerV3()
    analyzer.set_sample_rate(SAMPLE_RATE)
    analyzer.append_audio(np.zeros(SAMPLE_RATE, dtype=np.int16).tobytes(), is_speech=True)
    threads = set(threading.enumerate())
    await analyzer.analyze_end_of_turn()
    await analyzer.cleanup()
    # The file is written in a thread of its own.
    for thread in set(threading.enumerate()) - threads:
        thread.join()

    files = list((tmp_path / "smart_turn_audio_log").iterdir())
    assert len(files) == 1
    # Windows doesn't allow a colon in a file name.
    assert ":" not in files[0].name
    with wave.open(str(files[0]), "rb") as wav_file:
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == SAMPLE_RATE
