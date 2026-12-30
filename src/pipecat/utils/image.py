#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Image encoding and decoding helpers."""

import asyncio
import io

from PIL import Image


async def encode_image(
    image: bytes, size: tuple[int, int], format: str | None
) -> tuple[bytes, str]:
    """Encode an image for a model to look at.

    An image whose format is a MIME type is already encoded and keeps its
    bytes. Raw pixels are encoded as a JPEG in a thread.

    Args:
        image: The image bytes, raw pixels or already encoded.
        size: The image's width and height.
        format: The pixel format, such as ``"RGB"`` or ``"RGBA"``, or the MIME
            type of an encoded image. Raw pixels are taken as RGB when not given.

    Returns:
        The encoded bytes and their MIME type.
    """
    if format and format.startswith("image/"):
        return image, format

    def encode() -> bytes:
        buffer = io.BytesIO()
        Image.frombytes(format or "RGB", size, image).convert("RGB").save(buffer, format="JPEG")
        return buffer.getvalue()

    return await asyncio.to_thread(encode), "image/jpeg"


async def decode_image(
    data: bytes, format: str | None = None
) -> tuple[bytes, tuple[int, int], str]:
    """Decode an encoded image, such as a PNG or a JPEG, into raw pixels.

    Decoding runs in a thread, since a large image takes long enough to stall
    audio on the event loop.

    Args:
        data: The encoded image.
        format: The pixel format to convert to, such as ``"RGB"``. The image
            keeps its own format when not given.

    Returns:
        The pixels, the image's width and height, and their pixel format.
    """

    def decode() -> tuple[bytes, tuple[int, int], str]:
        with Image.open(io.BytesIO(data)) as image:
            converted = image.convert(format) if format else image
            return converted.tobytes(), converted.size, converted.mode

    return await asyncio.to_thread(decode)
