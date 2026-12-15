#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Store recordings as WAV files in an S3 bucket."""

import uuid
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from pipecat.audio.recording.base_recording_storage import BaseRecordingStorage, wav_header
from pipecat.services.aws.utils import resolve_credentials

try:
    import aiobotocore.session
    from botocore.config import Config
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use S3 recording, you need to `uv add "pipecat-ai[aws]"`.')
    raise ImportError(f"Missing module: {e}") from e

_WAV_HEADER_SIZE = 44


class S3RecordingStorage(BaseRecordingStorage):
    """Stores each recording as a WAV file in an S3 bucket, uploaded in parts.

    Audio is uploaded in 5 MiB parts as the call runs, using an S3 multipart
    upload, so the process holds at most about 10 MiB of a recording. The
    first part, which starts with the WAV header, is uploaded last, once the
    recording's size is known. A recording smaller than that is uploaded in a
    single request when it finishes.

    Works with S3-compatible storage through ``endpoint_url``.

    Credentials come from the arguments, then the ``AWS_*`` environment
    variables, then the AWS default credential chain (instance profiles, IRSA,
    credential files and so on). They need ``s3:PutObject`` and
    ``s3:AbortMultipartUpload`` on the bucket.

    If the process stops before a recording finishes, its uploaded parts stay
    in the bucket without forming a file. Add a lifecycle rule to the bucket
    that aborts incomplete multipart uploads to remove them.

    A WAV file holds at most 4 GiB of audio, about 9 hours at 16 kHz stereo;
    a longer recording fails when it finishes.

    Stores one recording at a time, so give each AudioBufferProcessor its own
    instance.
    """

    PART_SIZE = 5 * 1024 * 1024
    """Size of each uploaded part. S3's minimum for every part but the last."""

    def __init__(
        self,
        *,
        bucket: str,
        key: str = "recordings/{start_time}-{recording_id}.wav",
        region: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        endpoint_url: str | None = None,
    ):
        """Initialize the S3 recording storage.

        Args:
            bucket: Name of the bucket to store recordings in.
            key: Object key of each recording. ``{recording_id}`` is replaced
                with an ID unique to the recording and ``{start_time}`` with
                the UTC time it started, as ``YYYYMMDDTHHMMSSZ``.
            region: AWS region of the bucket. Defaults to ``AWS_REGION``, then
                ``us-east-1``.
            aws_access_key_id: AWS access key ID.
            aws_secret_access_key: AWS secret access key.
            aws_session_token: AWS session token for temporary credentials.
            endpoint_url: Endpoint of an S3-compatible service.
        """
        self._bucket = bucket
        self._key_template = key
        self._endpoint_url = endpoint_url
        self._credentials = resolve_credentials(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            region=region,
        )
        self._session = aiobotocore.session.get_session()

        self._key: str | None = None
        self._in_progress = False
        self._sample_rate = 0
        self._num_channels = 0
        self._exit_stack: AsyncExitStack | None = None
        self._client: Any = None
        self._reset()

    async def start(self, sample_rate: int, num_channels: int):
        """Begin a new recording.

        Args:
            sample_rate: Sample rate in Hz of the audio :meth:`write` will receive.
            num_channels: Number of channels in that audio, interleaved.

        Raises:
            RuntimeError: If another recording is still in progress, which
                happens when processors share this instance.
        """
        if self._in_progress:
            raise RuntimeError(
                f"{self} is already storing a recording; "
                "give each AudioBufferProcessor its own instance"
            )
        self._reset()
        self._in_progress = True
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._key = self._key_template.format(
            recording_id=uuid.uuid4().hex,
            start_time=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        )

    async def write(self, audio: bytes):
        """Add audio to the recording, uploading each part as it fills.

        Args:
            audio: PCM audio in the recording's format.
        """
        self._data_size += len(audio)

        room = self.PART_SIZE - _WAV_HEADER_SIZE - len(self._first_part)
        if room > 0:
            self._first_part += audio[:room]
            audio = audio[room:]
        self._pending += audio

        while len(self._pending) >= self.PART_SIZE:
            await self._upload_part(bytes(self._pending[: self.PART_SIZE]))
            del self._pending[: self.PART_SIZE]

    async def finish(self) -> str:
        """Upload what remains and complete the recording's file.

        Returns:
            The recording's location, as ``s3://<bucket>/<key>``.
        """
        header = wav_header(self._sample_rate, self._num_channels, self._data_size)
        client = await self._get_client()

        if self._upload_id is None:
            await client.put_object(
                Bucket=self._bucket,
                Key=self._key,
                Body=header + bytes(self._first_part) + bytes(self._pending),
                ContentType="audio/wav",
            )
        else:
            if self._pending:
                await self._upload_part(bytes(self._pending))
            response = await client.upload_part(
                Bucket=self._bucket,
                Key=self._key,
                UploadId=self._upload_id,
                PartNumber=1,
                Body=header + bytes(self._first_part),
            )
            parts = [{"PartNumber": 1, "ETag": response["ETag"]}, *self._parts]
            await client.complete_multipart_upload(
                Bucket=self._bucket,
                Key=self._key,
                UploadId=self._upload_id,
                MultipartUpload={"Parts": parts},
            )

        location = f"s3://{self._bucket}/{self._key}"
        logger.debug(f"{self}: recording stored at {location}")
        await self._close_client()
        self._reset()
        self._in_progress = False
        return location

    async def abort(self):
        """Abort the recording's upload, removing any parts already uploaded."""
        if self._upload_id is not None and self._client is not None:
            try:
                await self._client.abort_multipart_upload(
                    Bucket=self._bucket, Key=self._key, UploadId=self._upload_id
                )
            except Exception as e:
                logger.warning(
                    f"{self}: unable to abort upload of s3://{self._bucket}/{self._key}: {e}"
                )
        await self._close_client()
        self._reset()
        self._in_progress = False

    def _reset(self):
        self._first_part = bytearray()
        self._pending = bytearray()
        self._data_size = 0
        self._upload_id: str | None = None
        self._parts: list[dict] = []

    async def _upload_part(self, body: bytes):
        client = await self._get_client()
        if self._upload_id is None:
            response = await client.create_multipart_upload(
                Bucket=self._bucket, Key=self._key, ContentType="audio/wav"
            )
            self._upload_id = response["UploadId"]

        # Part 1 is uploaded by finish(), so these start at 2.
        part_number = len(self._parts) + 2
        response = await client.upload_part(
            Bucket=self._bucket,
            Key=self._key,
            UploadId=self._upload_id,
            PartNumber=part_number,
            Body=body,
        )
        self._parts.append({"PartNumber": part_number, "ETag": response["ETag"]})

    async def _get_client(self) -> Any:
        if self._client is None:
            self._exit_stack = AsyncExitStack()
            self._client = await self._exit_stack.enter_async_context(
                self._create_client()  # pyright: ignore[reportArgumentType]
            )
        return self._client

    def _create_client(self):
        return self._session.create_client(  # pyright: ignore[reportGeneralTypeIssues]
            "s3",
            endpoint_url=self._endpoint_url,
            # Checksums only where an operation requires one, so the parts
            # match an upload created without a checksum algorithm.
            config=Config(
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
            **self._credentials.to_boto_kwargs(),  # pyright: ignore[reportArgumentType]
        )

    async def _close_client(self):
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as e:
                logger.warning(f"{self}: error closing S3 client: {e}")
        self._exit_stack = None
        self._client = None
