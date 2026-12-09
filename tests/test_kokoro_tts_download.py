#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Kokoro model file download.

The service module is imported with ``pytest.importorskip`` so the suite is
skipped when the kokoro extra is not installed. ``requests.get`` is replaced
with a stand-in so nothing is downloaded.
"""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("pipecat.services.kokoro.tts", exc_type=ImportError)

from pipecat.services.kokoro.tts import _download_file, _ensure_model_files  # noqa: E402


def _response(chunks):
    resp = MagicMock()
    resp.iter_content.return_value = chunks
    return resp


def _interrupted_chunks():
    yield b"first chunk"
    raise ConnectionError("connection dropped")


def test_a_complete_download_is_written_to_the_destination(tmp_path):
    dest = tmp_path / "kokoro-v1.0.onnx"

    with patch("pipecat.services.kokoro.tts.requests.get", return_value=_response([b"a", b"b"])):
        _download_file("https://example.com/model", dest)

    assert dest.read_bytes() == b"ab"
    assert list(tmp_path.iterdir()) == [dest]


def test_an_interrupted_download_leaves_no_file_behind(tmp_path):
    dest = tmp_path / "kokoro-v1.0.onnx"

    with patch(
        "pipecat.services.kokoro.tts.requests.get",
        return_value=_response(_interrupted_chunks()),
    ):
        with pytest.raises(ConnectionError):
            _download_file("https://example.com/model", dest)

    assert list(tmp_path.iterdir()) == []


def test_the_next_run_downloads_again_after_an_interrupted_download(tmp_path):
    model = tmp_path / "kokoro-v1.0.onnx"
    voices = tmp_path / "voices-v1.0.bin"
    voices.write_bytes(b"voices")

    with patch(
        "pipecat.services.kokoro.tts.requests.get",
        return_value=_response(_interrupted_chunks()),
    ):
        with pytest.raises(ConnectionError):
            _ensure_model_files(model, voices)

    with patch(
        "pipecat.services.kokoro.tts.requests.get", return_value=_response([b"model"])
    ) as get:
        _ensure_model_files(model, voices)

    get.assert_called_once()
    assert model.read_bytes() == b"model"
