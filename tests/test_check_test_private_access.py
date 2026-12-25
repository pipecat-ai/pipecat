#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for scripts/check-test-private-access.py, which keeps tests on the public API."""

import ast
import importlib.util
import textwrap
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "check-test-private-access.py"
spec = importlib.util.spec_from_file_location("check_test_private_access", SCRIPT)
assert spec and spec.loader
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def flagged(source: str) -> list[str]:
    return [name for _, name in check.private_accesses(ast.parse(textwrap.dedent(source)))]


class TestPrivateAccesses(unittest.TestCase):
    def test_a_private_attribute_of_another_object_is_flagged(self):
        self.assertEqual(flagged("service._client\nservice._client = None"), ["_client"] * 2)

    def test_a_private_name_given_as_a_string_is_flagged(self):
        source = """
            setattr(service, "_ws", None)
            getattr(service, "_ws")
            patch.object(service, "_connect")
        """
        self.assertEqual(flagged(source), ["_ws", "_ws", "_connect"])

    def test_a_private_patch_target_under_pipecat_is_flagged(self):
        source = """
            patch("pipecat.services.foo.FooService._connect")
            patch("pipecat.services._sdk.client")
            patch("pipecat.services.foo.websocket_connect")
            patch("other._module.thing")
        """
        self.assertEqual(flagged(source), ["_connect", "_sdk"])

    def test_a_private_monkeypatch_target_under_pipecat_is_flagged(self):
        source = """
            monkeypatch.setattr("pipecat.cli.commands.init._is_interactive", lambda: True)
            monkeypatch.delattr("pipecat.services._sdk.client")
            monkeypatch.setattr("pipecat.services.foo.websocket_connect", connect)
            monkeypatch.setattr("pipecat.services.foo.MODEL", "_default")
        """
        self.assertEqual(flagged(source), ["_is_interactive", "_sdk"])

    def test_a_private_import_from_pipecat_is_flagged(self):
        source = """
            from pipecat.services.foo import _helper, FooService
            from pipecat.services._sdk import client
            from other import _thing
        """
        self.assertEqual(flagged(source), ["_helper", "_sdk"])

    def test_a_private_pipecat_module_imported_whole_is_flagged(self):
        source = """
            import pipecat.services._sdk as sdk
            import pipecat.services.foo
            import other._module
        """
        self.assertEqual(flagged(source), ["_sdk"])

    def test_members_reached_through_self_cls_or_super_are_not_flagged(self):
        source = """
            class _Fake(Base):
                def __init__(self):
                    self._own = 1
                    super()._setup()

                @classmethod
                def make(cls):
                    return cls._default

            obj.__class__
        """
        self.assertEqual(flagged(source), [])

    def test_a_fake_member_read_from_outside_is_flagged(self):
        source = """
            class _Fake:
                def __init__(self):
                    self._own = 1

            fake = _Fake()
            fake._own
            setattr(fake, "_own", 2)
        """
        self.assertEqual(flagged(source), ["_own", "_own"])


if __name__ == "__main__":
    unittest.main()
