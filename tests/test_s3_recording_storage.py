#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import io
import types
import unittest
import wave
from unittest.mock import patch

from loguru import logger

from pipecat.audio.recording.s3 import S3RecordingStorage
from pipecat.utils.asyncio.task_manager import TaskManager

WAIT_TIMEOUT_SECS = 5


class FakeS3Client:
    """An S3 client that keeps objects and multipart uploads in memory.

    Args:
        fail_on: A call, such as ``"upload_part:3"``, that raises instead.
        fail_abort: Whether aborting an upload raises.
        block_on: A call that never returns, so the storage hangs on it.
    """

    def __init__(
        self,
        *,
        fail_on: str | None = None,
        fail_abort: bool = False,
        block_on: str | None = None,
    ):
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.calls: list[str] = []
        self.opened = 0
        self.closed = 0
        self.blocked = asyncio.Event()
        self.fail_on = fail_on
        self.fail_abort = fail_abort
        self.block_on = block_on
        self.called = asyncio.Condition()

    async def __aenter__(self):
        self.opened += 1
        return self

    async def __aexit__(self, *exc_info):
        self.closed += 1

    async def put_object(self, *, Bucket, Key, Body, ContentType):
        await self.call("put_object", Bucket, ContentType)
        self.objects[Key] = Body

    async def create_multipart_upload(self, *, Bucket, Key, ContentType):
        await self.call("create_multipart_upload", Bucket, ContentType)
        upload_id = f"upload-{len(self.uploads)}"
        self.uploads[upload_id] = {}
        return {"UploadId": upload_id}

    async def upload_part(self, *, Bucket, Key, UploadId, PartNumber, Body):
        await self.call(f"upload_part:{PartNumber}", Bucket)
        self.uploads[UploadId][PartNumber] = Body
        return {"ETag": f"etag-{PartNumber}"}

    async def complete_multipart_upload(self, *, Bucket, Key, UploadId, MultipartUpload):
        await self.call("complete_multipart_upload", Bucket)
        parts = MultipartUpload["Parts"]
        numbers = [part["PartNumber"] for part in parts]
        assert numbers == sorted(numbers), "parts must be listed in order"
        for part in parts:
            assert part["ETag"] == f"etag-{part['PartNumber']}"
        stored = self.uploads.pop(UploadId)
        assert sorted(stored) == numbers, "every uploaded part must be listed"
        self.objects[Key] = b"".join(stored[n] for n in numbers)

    async def abort_multipart_upload(self, *, Bucket, Key, UploadId):
        await self.call("abort_multipart_upload", Bucket)
        if self.fail_abort:
            raise RuntimeError("network down")
        self.uploads.pop(UploadId)

    async def wait_for_calls(self, count: int):
        """Wait until the client has received ``count`` calls."""
        async with self.called:
            await asyncio.wait_for(
                self.called.wait_for(lambda: len(self.calls) >= count), WAIT_TIMEOUT_SECS
            )

    async def call(self, name: str, bucket: str, content_type: str = "audio/wav"):
        """Record a call, then fail or block on it if asked to."""
        assert bucket == "recordings"
        assert content_type == "audio/wav"
        async with self.called:
            self.calls.append(name)
            self.called.notify_all()
        if name == self.fail_on:
            raise RuntimeError(f"{name} failed")
        if name == self.block_on:
            self.blocked.set()
            await asyncio.Event().wait()


class FakeS3Session:
    """An aiobotocore session whose clients are one FakeS3Client."""

    def __init__(self, client: FakeS3Client):
        self.client = client
        self.created: list[tuple[str, dict]] = []

    def create_client(self, service_name: str, **kwargs):
        self.created.append((service_name, kwargs))
        return self.client


class StorageRun:
    """An S3RecordingStorage on a FakeS3Client, recording its events."""

    def __init__(self, client: FakeS3Client, part_size: int | None = None, **kwargs):
        self.client = client
        self.session = FakeS3Session(client)
        aiobotocore = types.SimpleNamespace(
            session=types.SimpleNamespace(get_session=lambda: self.session)
        )
        with patch("pipecat.audio.recording.s3.aiobotocore", aiobotocore):
            self.storage = S3RecordingStorage(
                bucket="recordings",
                aws_access_key_id="id",
                aws_secret_access_key="secret",
                aws_session_token="token",
                region="eu-west-1",
                endpoint_url="https://s3.example.test",
                **kwargs,
            )
        if part_size is not None:
            self.storage.PART_SIZE = part_size  # type: ignore[misc]
        self.stored: list[str] = []
        self.errors: list[Exception] = []

        @self.storage.event_handler("on_recording_stored")
        async def on_recording_stored(storage, location):
            self.stored.append(location)

        @self.storage.event_handler("on_recording_error")
        async def on_recording_error(storage, error):
            self.errors.append(error)

    async def setup(self):
        await self.storage.setup(TaskManager())

    async def record(self, *chunks: bytes, stop: bool = True):
        """Queue a recording of ``chunks`` at 16 kHz stereo."""
        await self.storage.start_recording(16000, 2)
        for chunk in chunks:
            await self.storage.write_audio(chunk)
        if stop:
            await self.storage.stop_recording()

    async def cleanup(self):
        """Wait for the queued recordings to be stored, and their events to run."""
        await asyncio.wait_for(self.storage.cleanup(), WAIT_TIMEOUT_SECS)


def _read_wav(data: bytes) -> tuple[int, int, bytes]:
    with wave.open(io.BytesIO(data)) as wav:
        return wav.getframerate(), wav.getnchannels(), wav.readframes(wav.getnframes())


def _key(location: str) -> str:
    prefix = "s3://recordings/"
    assert location.startswith(prefix), location
    return location.removeprefix(prefix)


def _audio(size: int) -> bytes:
    return bytes(i % 251 for i in range(size))


class TestS3RecordingStorage(unittest.IsolatedAsyncioTestCase):
    async def test_short_recording_is_one_put(self):
        run = StorageRun(FakeS3Client())
        audio = _audio(4000)

        await run.setup()
        await run.record(audio[:1000], audio[1000:])
        await run.cleanup()

        self.assertEqual(run.client.calls, ["put_object"])
        [location] = run.stored
        self.assertEqual(_read_wav(run.client.objects[_key(location)]), (16000, 2, audio))
        self.assertEqual(run.errors, [])
        self.assertEqual((run.client.opened, run.client.closed), (1, 1))

    async def test_client_is_created_with_the_given_credentials_and_endpoint(self):
        run = StorageRun(FakeS3Client())

        await run.setup()
        await run.record(_audio(100))
        await run.cleanup()

        [(service_name, kwargs)] = run.session.created
        self.assertEqual(service_name, "s3")
        config = kwargs.pop("config")
        self.assertEqual(config.request_checksum_calculation, "when_required")
        self.assertEqual(config.response_checksum_validation, "when_required")
        self.assertEqual(
            kwargs,
            {
                "endpoint_url": "https://s3.example.test",
                "aws_access_key_id": "id",
                "aws_secret_access_key": "secret",
                "aws_session_token": "token",
                "region_name": "eu-west-1",
            },
        )

    async def test_long_recording_uploads_parts_as_it_goes(self):
        part_size = 1000
        run = StorageRun(FakeS3Client(), part_size=part_size)
        audio = _audio(4500)
        chunks = [audio[offset : offset + 300] for offset in range(0, len(audio), 300)]

        await run.setup()
        await run.record(*chunks, stop=False)
        await run.client.wait_for_calls(4)

        # Part 1 is held back for the header; full parts after it are already up.
        self.assertEqual(
            run.client.calls,
            ["create_multipart_upload", "upload_part:2", "upload_part:3", "upload_part:4"],
        )
        [upload] = run.client.uploads.values()
        self.assertEqual([len(body) for body in upload.values()], [part_size] * 3)
        self.assertEqual(run.stored, [])

        await run.storage.stop_recording()
        await run.cleanup()

        self.assertEqual(
            run.client.calls,
            [
                "create_multipart_upload",
                "upload_part:2",
                "upload_part:3",
                "upload_part:4",
                "upload_part:5",
                "upload_part:1",
                "complete_multipart_upload",
            ],
        )
        [location] = run.stored
        self.assertEqual(_read_wav(run.client.objects[_key(location)]), (16000, 2, audio))
        self.assertEqual(run.client.uploads, {})
        self.assertEqual((run.client.opened, run.client.closed), (1, 1))

    async def test_failure_aborts_the_upload_and_removes_its_parts(self):
        run = StorageRun(FakeS3Client(fail_on="upload_part:3"), part_size=1000)

        await run.setup()
        await run.record(_audio(3000))
        await run.cleanup()

        self.assertEqual(
            run.client.calls,
            [
                "create_multipart_upload",
                "upload_part:2",
                "upload_part:3",
                "abort_multipart_upload",
            ],
        )
        self.assertEqual(run.client.uploads, {})
        self.assertEqual(run.client.objects, {})
        self.assertEqual(run.stored, [])
        self.assertEqual([str(error) for error in run.errors], ["upload_part:3 failed"])
        self.assertEqual((run.client.opened, run.client.closed), (1, 1))

    async def test_failure_before_any_part_is_uploaded_has_nothing_to_abort(self):
        run = StorageRun(FakeS3Client(fail_on="put_object"))

        await run.setup()
        await run.record(_audio(100))
        await run.cleanup()

        self.assertEqual(run.client.calls, ["put_object"])
        self.assertEqual(run.client.objects, {})
        self.assertEqual(run.stored, [])
        self.assertEqual([str(error) for error in run.errors], ["put_object failed"])
        self.assertEqual((run.client.opened, run.client.closed), (1, 1))

    async def test_failed_abort_is_logged_and_the_next_recording_is_stored(self):
        run = StorageRun(FakeS3Client(fail_on="upload_part:3", fail_abort=True), part_size=1000)
        warnings: list[str] = []
        sink = logger.add(warnings.append, level="WARNING", format="{message}")
        self.addCleanup(logger.remove, sink)

        await run.setup()
        await run.record(_audio(3000))
        await run.record(_audio(100))
        await run.cleanup()

        self.assertEqual(
            run.client.calls,
            [
                "create_multipart_upload",
                "upload_part:2",
                "upload_part:3",
                "abort_multipart_upload",
                "put_object",
            ],
        )
        self.assertEqual([str(error) for error in run.errors], ["upload_part:3 failed"])
        [warning] = warnings
        self.assertIn("unable to abort upload of s3://recordings/", warning)
        self.assertIn("network down", warning)
        [location] = run.stored
        self.assertEqual(_read_wav(run.client.objects[_key(location)]), (16000, 2, _audio(100)))
        self.assertEqual((run.client.opened, run.client.closed), (2, 2))

    async def test_each_recording_gets_its_own_key(self):
        run = StorageRun(FakeS3Client(), key="calls/session-1/{recording_id}.wav")

        await run.setup()
        await run.record(_audio(100))
        await run.record(_audio(100))
        await run.cleanup()

        keys = [_key(location) for location in run.stored]
        self.assertEqual(len(keys), 2)
        self.assertNotEqual(keys[0], keys[1])
        for key in keys:
            self.assertTrue(key.startswith("calls/session-1/"))
        self.assertEqual(sorted(run.client.objects), sorted(keys))

    async def test_recording_after_a_failed_one_is_stored(self):
        run = StorageRun(FakeS3Client(fail_on="upload_part:3"), part_size=1000)

        await run.setup()
        await run.record(_audio(3000))
        await run.record(_audio(100))
        await run.cleanup()

        self.assertEqual(run.client.calls[-2:], ["abort_multipart_upload", "put_object"])
        [location] = run.stored
        self.assertEqual(list(run.client.objects), [_key(location)])
        self.assertEqual(len(run.errors), 1)

    async def test_cleanup_timeout_aborts_the_upload(self):
        run = StorageRun(
            FakeS3Client(block_on="upload_part:1"), part_size=1000, cleanup_timeout_secs=0.01
        )

        await run.setup()
        await run.record(_audio(3000))
        await asyncio.wait_for(run.client.blocked.wait(), WAIT_TIMEOUT_SECS)
        await run.cleanup()

        self.assertEqual(
            run.client.calls,
            [
                "create_multipart_upload",
                "upload_part:2",
                "upload_part:3",
                "upload_part:4",
                "upload_part:1",
                "abort_multipart_upload",
            ],
        )
        self.assertEqual(run.client.uploads, {})
        self.assertEqual(run.client.objects, {})
        self.assertEqual(run.stored, [])
        self.assertEqual((run.client.opened, run.client.closed), (1, 1))


if __name__ == "__main__":
    unittest.main()
