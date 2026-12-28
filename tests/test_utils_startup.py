#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import pytest

from pipecat.utils import startup


@pytest.mark.asyncio
async def test_setup_files_are_split_by_the_platform_path_separator(monkeypatch, tmp_path):
    paths = []
    for name in ("first", "second"):
        path = tmp_path / f"{name}.py"
        path.write_text(f"async def hook(target):\n    target.append({name!r})\n")
        paths.append(str(path))
    monkeypatch.setattr(startup.os, "pathsep", ";")
    monkeypatch.setenv("PIPECAT_SETUP_FILES", ";".join(paths))

    ran = []
    await startup.run_setup_hook(target=ran, function_name="hook")

    assert ran == ["first", "second"]
