#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import io
import unittest
import wave
from contextlib import asynccontextmanager

from pipecat.audio.recording.s3 import S3RecordingStorage


class FakeS3Client:
    def __init__(self, fail_abort: bool = False):
        self.objects: dict[str, bytes] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.calls: list[str] = []
        self._fail_abort = fail_abort

    async def put_object(self, *, Bucket, Key, Body, ContentType):
        self.calls.append("put_object")
        self.objects[Key] = Body

    async def create_multipart_upload(self, *, Bucket, Key, ContentType):
        self.calls.append("create_multipart_upload")
        upload_id = f"upload-{len(self.uploads)}"
        self.uploads[upload_id] = {}
        return {"UploadId": upload_id}

    async def upload_part(self, *, Bucket, Key, UploadId, PartNumber, Body):
        self.calls.append(f"upload_part:{PartNumber}")
        self.uploads[UploadId][PartNumber] = Body
        return {"ETag": f"etag-{PartNumber}"}

    async def complete_multipart_upload(self, *, Bucket, Key, UploadId, MultipartUpload):
        self.calls.append("complete_multipart_upload")
        parts = MultipartUpload["Parts"]
        numbers = [part["PartNumber"] for part in parts]
        assert numbers == sorted(numbers), "parts must be listed in order"
        for part in parts:
            assert part["ETag"] == f"etag-{part['PartNumber']}"
        stored = self.uploads.pop(UploadId)
        self.objects[Key] = b"".join(stored[n] for n in numbers)

    async def abort_multipart_upload(self, *, Bucket, Key, UploadId):
        self.calls.append("abort_multipart_upload")
        if self._fail_abort:
            raise RuntimeError("network down")
        self.uploads.pop(UploadId)


def _make_storage(
    client: FakeS3Client, part_size: int | None = None, **kwargs
) -> S3RecordingStorage:
    storage = S3RecordingStorage(bucket="recordings", aws_access_key_id="id", **kwargs)

    @asynccontextmanager
    async def fake_client():
        yield client

    storage._create_client = fake_client  # type: ignore[method-assign]
    if part_size is not None:
        storage.PART_SIZE = part_size  # type: ignore[misc]
    return storage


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
        client = FakeS3Client()
        storage = _make_storage(client)
        audio = _audio(4000)

        await storage.start(16000, 2)
        await storage.write(audio[:1000])
        await storage.write(audio[1000:])
        location = await storage.finish()

        self.assertEqual(client.calls, ["put_object"])
        self.assertEqual(_read_wav(client.objects[_key(location)]), (16000, 2, audio))

    async def test_long_recording_uploads_parts_as_it_goes(self):
        client = FakeS3Client()
        part_size = 1000
        storage = _make_storage(client, part_size=part_size)
        audio = _audio(4500)

        await storage.start(16000, 2)
        for offset in range(0, len(audio), 300):
            await storage.write(audio[offset : offset + 300])

        # Part 1 is held back for the header; full parts after it are already up.
        self.assertIn("upload_part:2", client.calls)
        self.assertNotIn("upload_part:1", client.calls)
        upload = next(iter(client.uploads.values()))
        self.assertTrue(all(len(body) == part_size for body in upload.values()))

        location = await storage.finish()

        self.assertEqual(client.calls[-2:], ["upload_part:1", "complete_multipart_upload"])
        self.assertEqual(_read_wav(client.objects[_key(location)]), (16000, 2, audio))

    async def test_abort_removes_uploaded_parts(self):
        client = FakeS3Client()
        storage = _make_storage(client, part_size=1000)

        await storage.start(16000, 2)
        await storage.write(_audio(3000))
        await storage.abort()

        self.assertEqual(client.calls[-1], "abort_multipart_upload")
        self.assertEqual(client.uploads, {})
        self.assertEqual(client.objects, {})

    async def test_abort_does_not_raise(self):
        client = FakeS3Client(fail_abort=True)
        storage = _make_storage(client, part_size=1000)

        await storage.start(16000, 2)
        await storage.write(_audio(3000))
        await storage.abort()

        self.assertEqual(client.calls[-1], "abort_multipart_upload")

    async def test_each_recording_gets_its_own_key(self):
        client = FakeS3Client()
        storage = _make_storage(client, key="calls/session-1/{recording_id}.wav")

        keys = []
        for _ in range(2):
            await storage.start(16000, 2)
            await storage.write(_audio(100))
            keys.append(_key(await storage.finish()))

        self.assertNotEqual(keys[0], keys[1])
        for key in keys:
            self.assertTrue(key.startswith("calls/session-1/"))
            self.assertIn(key, client.objects)

    async def test_start_during_a_recording_raises(self):
        client = FakeS3Client()
        storage = _make_storage(client)

        await storage.start(16000, 2)
        await storage.write(_audio(100))
        with self.assertRaises(RuntimeError):
            await storage.start(16000, 2)

        location = await storage.finish()
        self.assertIn(_key(location), client.objects)

    async def test_start_after_abort_is_allowed(self):
        client = FakeS3Client()
        storage = _make_storage(client, part_size=1000)

        await storage.start(16000, 2)
        await storage.write(_audio(3000))
        await storage.abort()
        await storage.start(16000, 2)
        await storage.write(_audio(100))
        location = await storage.finish()

        self.assertIn(_key(location), client.objects)


if __name__ == "__main__":
    unittest.main()
