"""Integration tests for project generation with different configurations."""

import ast
import re
import shutil
import subprocess
import tomllib

import pytest

from pipecat.cli.generators.project import ProjectGenerator
from pipecat.cli.prompts.questions import ProjectConfig
from pipecat.cli.registry import ServiceLoader, ServiceRegistry


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create a temporary directory for test projects."""
    output_dir = tmp_path / "test_projects"
    output_dir.mkdir()
    yield output_dir
    # Cleanup happens automatically with tmp_path

    # For debugging: Uncomment these lines to preserve test files
    # from pathlib import Path
    # output_dir = Path("/tmp/pipecat-cli-test-projects")
    # output_dir.mkdir(parents=True, exist_ok=True)
    # print(f"\n✅ Test files preserved at: {output_dir}")
    # return  # Skip cleanup


def validate_python_syntax(file_path):
    """Validate that a Python file has valid syntax."""
    with open(file_path) as f:
        code = f.read()
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, str(e)


def validate_pyproject_toml(file_path):
    """Validate that pyproject.toml is valid TOML and has required fields."""
    with open(file_path, "rb") as f:
        data = tomllib.load(f)

    # Check required fields
    assert "project" in data, "pyproject.toml must have [project] section"
    assert "name" in data["project"], "project.name is required"
    assert "dependencies" in data["project"], "project.dependencies is required"
    assert len(data["project"]["dependencies"]) > 0, "Must have at least one dependency"

    # Check for pipecat-ai dependency
    has_pipecat = any("pipecat-ai" in dep for dep in data["project"]["dependencies"])
    assert has_pipecat, "Must include pipecat-ai dependency"

    return True


def validate_imports_resolvable(bot_file_path):
    """Check that all imports in bot.py could theoretically resolve."""
    with open(bot_file_path) as f:
        tree = ast.parse(f.read())

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)

    # Check that we have the expected Pipecat imports
    has_pipecat = any("pipecat" in imp for imp in imports)
    assert has_pipecat, "bot.py should import from pipecat"

    return True, imports


def assert_server_ruff_clean(server_path):
    """Assert generated Python under server_path is already Ruff-formatted.

    Uses the Ruff binary bundled with the CLI's dependencies (the same one
    ``ProjectGenerator._format_python_files`` resolves), so the check does not
    depend on ``ruff`` being on PATH.
    """
    from ruff.__main__ import find_ruff_bin

    result = subprocess.run(
        [find_ruff_bin(), "format", "--check", str(server_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"Generated Python under {server_path} is not Ruff-formatted:\n"
        f"{result.stdout}{result.stderr}"
    )


def assert_server_ruff_lint_clean(server_path):
    """Assert generated Python under server_path is free of Pyflakes lint errors.

    Runs ``ruff check --select F`` (the same bundled binary used for formatting):
    no unused imports, no f-strings without placeholders, no undefined/redefined
    names, etc. The generator only runs ``ruff check --select I`` (import sorting),
    so this is the guard that the templates produce genuinely clean code.
    """
    from ruff.__main__ import find_ruff_bin

    result = subprocess.run(
        [find_ruff_bin(), "check", "--select", "F", str(server_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"Generated Python under {server_path} has lint errors:\n{result.stdout}{result.stderr}"
    )


# Test configurations for different transport types
TEST_CONFIGS = [
    {
        "name": "rime-stt",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "rime_stt",
        "llm_service": "openai_llm",
        "tts_service": "rime_tts",
    },
    # WebRTC Transports - Cascade
    {
        "name": "daily-cascade",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    {
        "name": "smallwebrtc-cascade",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "assemblyai_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    # Telephony Transports - Cascade
    {
        "name": "twilio-cascade",
        "bot_type": "telephony",
        "transports": ["twilio"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    {
        "name": "telnyx-cascade",
        "bot_type": "telephony",
        "transports": ["telnyx"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    # Realtime Pipelines
    {
        "name": "daily-realtime",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "realtime",
        "realtime_service": "openai_realtime",
    },
    {
        "name": "smallwebrtc-realtime",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "realtime",
        "realtime_service": "gemini_live_realtime",
    },
    # Mixed Transports (Telephony + WebRTC)
    {
        "name": "twilio-webrtc-mixed",
        "bot_type": "telephony",
        "transports": ["twilio", "smallwebrtc"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    # With features
    {
        "name": "daily-with-features",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "video_input": True,
        "video_output": True,
        "recording": True,
        "transcription": True,
        "deploy_to_cloud": True,
        "enable_krisp": True,
    },
    # With observability
    {
        "name": "daily-with-observability",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "enable_observability": True,
    },
    # More telephony providers
    {
        "name": "plivo-cascade",
        "bot_type": "telephony",
        "transports": ["plivo"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "anthropic_llm",
        "tts_service": "elevenlabs_tts",
    },
    {
        "name": "exotel-cascade",
        "bot_type": "telephony",
        "transports": ["exotel"],
        "mode": "cascade",
        "stt_service": "assemblyai_stt",
        "llm_service": "groq_llm",
        "tts_service": "rime_tts",
    },
    # More realtime services
    {
        "name": "azure-realtime",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "realtime",
        "realtime_service": "azure_realtime",
    },
    {
        "name": "aws-nova-realtime",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "realtime",
        "realtime_service": "aws_nova_realtime",
    },
    # Different service combinations for cascade
    {
        "name": "google-vertex-stack",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "google_stt",
        "llm_service": "google_vertex_llm",
        "tts_service": "google_tts",
    },
    {
        "name": "azure-stack",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "azure_stt",
        "llm_service": "azure_llm",
        "tts_service": "azure_tts",
    },
    {
        "name": "aws-stack",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "aws_transcribe_stt",
        "llm_service": "aws_bedrock_llm",
        "tts_service": "aws_polly_tts",
    },
    # Recording and transcription features
    {
        "name": "daily-recording",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "recording": True,
    },
    {
        "name": "daily-transcription",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "elevenlabs_tts",
        "transcription": True,
    },
    # Cloud deployment variations
    {
        "name": "twilio-cloud-no-krisp",
        "bot_type": "telephony",
        "transports": ["twilio"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "deploy_to_cloud": True,
        "enable_krisp": False,
    },
    {
        "name": "smallwebrtc-cloud-with-video",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "video_input": True,
        "video_output": True,
        "deploy_to_cloud": True,
    },
    # Video combinations
    {
        "name": "daily-video-input-only",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "anthropic_llm",
        "tts_service": "cartesia_tts",
        "video_input": True,
        "video_output": False,
    },
    {
        "name": "smallwebrtc-video-output-only",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "elevenlabs_tts",
        "video_input": False,
        "video_output": True,
    },
    # Multiple transports with different features
    {
        "name": "daily-smallwebrtc-multi",
        "bot_type": "web",
        "transports": ["daily", "smallwebrtc"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    },
    {
        "name": "telnyx-daily-mixed-cloud",
        "bot_type": "telephony",
        "transports": ["telnyx", "daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "deploy_to_cloud": True,
        "enable_krisp": True,
    },
    # Video avatar services
    {
        "name": "daily-tavus-video",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "video_service": "tavus_video",
        "video_output": True,
    },
    {
        "name": "smallwebrtc-heygen-video",
        "bot_type": "web",
        "transports": ["smallwebrtc"],
        "mode": "cascade",
        "stt_service": "assemblyai_stt",
        "llm_service": "anthropic_llm",
        "tts_service": "elevenlabs_tts",
        "video_service": "heygen_video",
        "video_output": True,
    },
    {
        "name": "daily-simli-video",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "video_service": "simli_video",
        "video_output": True,
    },
    {
        "name": "daily-tavus-video-cloud",
        "bot_type": "web",
        "transports": ["daily"],
        "mode": "cascade",
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
        "video_service": "tavus_video",
        "video_output": True,
        "deploy_to_cloud": True,
        "enable_krisp": True,
    },
]


@pytest.mark.parametrize("config_data", TEST_CONFIGS, ids=lambda c: c["name"])
def test_project_generation(config_data, temp_output_dir):
    """Test that projects generate successfully with different configurations."""
    # Create config with defaults for optional fields
    config = ProjectConfig(
        project_name=config_data["name"],
        bot_type=config_data["bot_type"],
        transports=config_data["transports"],
        mode=config_data["mode"],
        stt_service=config_data.get("stt_service"),
        llm_service=config_data.get("llm_service"),
        tts_service=config_data.get("tts_service"),
        realtime_service=config_data.get("realtime_service"),
        video_service=config_data.get("video_service"),
        video_input=config_data.get("video_input", False),
        video_output=config_data.get("video_output", False),
        recording=config_data.get("recording", False),
        transcription=config_data.get("transcription", False),
        deploy_to_cloud=config_data.get("deploy_to_cloud", False),
        enable_krisp=config_data.get("enable_krisp", False),
        enable_observability=config_data.get("enable_observability", False),
    )

    # Generate project
    generator = ProjectGenerator(config)

    # Ensure clean output directory
    project_path = temp_output_dir / config.project_name
    if project_path.exists():
        shutil.rmtree(project_path)

    # Generate into temp directory
    generator.generate(output_dir=temp_output_dir)

    # Verify core files exist (in monorepo structure)
    assert (project_path / "server" / "bot.py").exists(), "server/bot.py should exist"
    assert (project_path / "server" / "pyproject.toml").exists(), (
        "server/pyproject.toml should exist"
    )
    assert (project_path / "server" / ".env.example").exists(), "server/.env.example should exist"
    assert (project_path / ".gitignore").exists(), ".gitignore should exist"
    assert (project_path / "README.md").exists(), "README.md should exist"

    # Verify cloud deployment files
    if config.deploy_to_cloud:
        assert (project_path / "server" / "Dockerfile").exists(), (
            "server/Dockerfile should exist for cloud deployment"
        )
        assert (project_path / "server" / "pcc-deploy.toml").exists(), (
            "server/pcc-deploy.toml should exist for cloud deployment"
        )

    # Validate Python syntax
    bot_file = project_path / "server" / "bot.py"
    is_valid, error = validate_python_syntax(bot_file)
    assert is_valid, f"bot.py has syntax errors: {error}"

    # Validate imports are resolvable
    is_valid, imports = validate_imports_resolvable(bot_file)
    assert is_valid, "bot.py should have valid Pipecat imports"

    # Generated Python must be Ruff-formatted. Regression guard: the formatting
    # step used to silently no-op when `ruff` was not on PATH, shipping the raw
    # (mis-indented, unsorted-imports) template output.
    assert_server_ruff_clean(project_path / "server")

    # Generated Python must also be Pyflakes-clean (no unused imports, no
    # placeholder-less f-strings, etc.) — the generator only sorts imports.
    assert_server_ruff_lint_clean(project_path / "server")

    # Verify bot.py structure
    bot_content = bot_file.read_text()
    assert "async def run_bot" in bot_content, "bot.py should have run_bot function"
    assert "async def bot" in bot_content, "bot.py should have bot function"

    # Verify the selected services' actual classes appear in the generated bot,
    # rather than a weak substring like "stt". The expected class names come from
    # the registry, so this stays correct as services are added or renamed.
    from pipecat.cli.registry import ServiceLoader, ServiceRegistry

    def assert_service_class_referenced(value, service_lists):
        for service_list in service_lists:
            svc = ServiceLoader.get_service_by_value(service_list, value)
            if svc:
                primary_class = svc.class_name[0]
                assert primary_class in bot_content, (
                    f"{value} should reference {primary_class} in bot.py"
                )
                return
        pytest.fail(f"Service {value} not found in registry")

    if config.mode == "cascade":
        if config.stt_service:
            assert_service_class_referenced(config.stt_service, [ServiceRegistry.STT_SERVICES])
        if config.llm_service:
            assert_service_class_referenced(config.llm_service, [ServiceRegistry.LLM_SERVICES])
        if config.tts_service:
            assert_service_class_referenced(config.tts_service, [ServiceRegistry.TTS_SERVICES])
    elif config.mode == "realtime":
        if config.realtime_service:
            assert_service_class_referenced(
                config.realtime_service, [ServiceRegistry.REALTIME_SERVICES]
            )

    # Every transport is built by create_transport; the bot imports no transport params.
    assert "await create_transport(" in bot_content
    assert "transport_params" not in bot_content

    # Validate pyproject.toml syntax and structure
    pyproject_file = project_path / "server" / "pyproject.toml"
    validate_pyproject_toml(pyproject_file)

    # Verify pyproject.toml has correct dependencies
    pyproject_content = pyproject_file.read_text()
    assert "pipecat-ai[" in pyproject_content, "pyproject.toml should have pipecat-ai dependencies"
    assert tomllib.loads(pyproject_content)["project"]["requires-python"] == ">=3.11,<3.15", (
        "pyproject.toml should exclude Python versions onnxruntime has no wheels for"
    )

    if config.stt_service == "rime_stt":
        dependencies = tomllib.loads(pyproject_content)["project"]["dependencies"]
        requirement = next(item for item in dependencies if item.startswith("pipecat-ai["))
        extras = set(requirement.split("[", 1)[1].split("]", 1)[0].split(","))
        assert "rime" in extras

    # Verify transport extras
    for transport in config.transports:
        if transport == "daily":
            assert "daily" in pyproject_content
        elif transport == "smallwebrtc":
            assert "webrtc" in pyproject_content

    # Verify cloud deployment extras
    if config.deploy_to_cloud:
        assert "pipecatcloud" in pyproject_content

    # Verify observability dependencies
    if config.enable_observability:
        assert "pipecat-ai-whisker" in pyproject_content
        # Verify observability imports in bot.py
        assert "WhiskerObserver" in bot_content
        assert "from pipecat_whisker import WhiskerObserver" in bot_content

    # Verify video service dependencies and imports
    if config.video_service:
        with open(pyproject_file, "rb") as f:
            dependencies = tomllib.load(f)["project"]["dependencies"]
        pipecat_dependency = next(
            dependency for dependency in dependencies if dependency.startswith("pipecat-ai[")
        )
        pipecat_extras = set(pipecat_dependency.split("[", 1)[1].split("]", 1)[0].split(","))
        video_extras = {
            "tavus_video": "tavus",
            "heygen_video": "heygen",
            "simli_video": "simli",
        }

        # Video services should be in bot.py
        if config.video_service == "tavus_video":
            assert "TavusVideoService" in bot_content, "TavusVideoService should be imported"
        elif config.video_service == "heygen_video":
            assert "HeyGenVideoService" in bot_content, "HeyGenVideoService should be imported"
            assert "LiveAvatarNewSessionRequest" in bot_content, (
                "LiveAvatarNewSessionRequest should be imported for HeyGen"
            )
            assert "ServiceType" in bot_content, "ServiceType should be imported for HeyGen"
        elif config.video_service == "simli_video":
            assert "SimliVideoService" in bot_content, "SimliVideoService should be imported"

        assert video_extras[config.video_service] in pipecat_extras

        # Video service should be initialized in bot.py
        assert "video" in bot_content.lower(), "video service variable should be present"


def test_project_name_conflict(temp_output_dir):
    """Test that project generation handles name conflicts."""
    config = ProjectConfig(
        project_name="test-project",
        bot_type="web",
        transports=["daily"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
    )

    generator = ProjectGenerator(config)
    project_path = temp_output_dir / config.project_name

    # Generate first project
    generator.generate(output_dir=temp_output_dir)
    assert project_path.exists()
    assert (project_path / "server" / "bot.py").exists()

    # Note: The CLI prompts for a new name on conflict, but we can't test
    # that interactively here. This test just verifies the first generation works.


def _inplace_config():
    return ProjectConfig(
        project_name="my-inplace-bot",
        bot_type="web",
        transports=["daily"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
    )


def test_generate_in_place_no_subfolder(temp_output_dir):
    """in_place=True writes contents directly into output_dir (no <name> subfolder)."""
    generator = ProjectGenerator(_inplace_config())
    project_path = generator.generate(output_dir=temp_output_dir, in_place=True)

    assert project_path == temp_output_dir
    assert (temp_output_dir / "server" / "bot.py").exists()
    assert (temp_output_dir / "README.md").exists()
    # The contents are NOT nested under the project name.
    assert not (temp_output_dir / "my-inplace-bot").exists()


def test_generate_in_place_preserves_existing_neutral_files(temp_output_dir):
    """A pre-existing CLAUDE.md (the agent-loop case) is left untouched."""
    (temp_output_dir / "CLAUDE.md").write_text("# guidance", encoding="utf-8")
    generator = ProjectGenerator(_inplace_config())
    generator.generate(output_dir=temp_output_dir, in_place=True)

    assert (temp_output_dir / "CLAUDE.md").read_text(encoding="utf-8") == "# guidance"
    assert (temp_output_dir / "server" / "bot.py").exists()


def test_generate_in_place_aborts_if_project_exists(temp_output_dir):
    """in_place refuses to clobber an existing project (server/ present)."""
    (temp_output_dir / "server").mkdir()
    generator = ProjectGenerator(_inplace_config())
    with pytest.raises(FileExistsError):
        generator.generate(output_dir=temp_output_dir, in_place=True, non_interactive=True)


def test_generation_uses_utf8_on_windows_locale(monkeypatch, temp_output_dir):
    """Regression test for pipecat-ai/pipecat#4523.

    On Windows, ``Path.write_text(data)`` without an explicit ``encoding``
    falls back to the locale codec (cp1252), which cannot encode the ``→``
    characters in cascade-mode templates such as ``bot_cascade.py.jinja2``
    and ``README.md.jinja2``. This test simulates that environment by
    patching ``Path.write_text`` / ``Path.read_text`` to fail when
    ``encoding`` is omitted, then runs the quickstart configuration end to
    end and verifies the arrow-bearing files were written intact.
    """
    from pathlib import Path

    original_write = Path.write_text
    original_read = Path.read_text

    def patched_write(self, data, *args, **kwargs):
        if kwargs.get("encoding") is None and (len(args) == 0 or args[0] is None):
            # Simulate Windows cp1252 fallback — fails on '→' (U+2192).
            data.encode("cp1252")
        return original_write(self, data, *args, **kwargs)

    def patched_read(self, *args, **kwargs):
        if kwargs.get("encoding") is None and (len(args) == 0 or args[0] is None):
            # Reading a UTF-8 template containing '→' as cp1252 raises
            # UnicodeDecodeError on Windows. Force the same failure mode.
            return original_read(self, *args, encoding="cp1252", **kwargs)
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", patched_write)
    monkeypatch.setattr(Path, "read_text", patched_read)

    # Mirror the scaffold_quickstart config from cli/scaffold.py.
    config = ProjectConfig(
        project_name="pipecat-quickstart",
        bot_type="web",
        transports=["smallwebrtc", "daily"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_responses_llm",
        tts_service="cartesia_tts",
        deploy_to_cloud=True,
    )
    ProjectGenerator(config).generate(output_dir=temp_output_dir, non_interactive=True)

    project = temp_output_dir / "pipecat-quickstart"
    bot = project / "server" / "bot.py"
    readme = project / "README.md"

    assert bot.exists(), "bot.py was not written"
    assert readme.exists(), "README.md was not written"
    # The cascade-mode template carries '→' in a code comment; confirm it
    # survived the cp1252-simulating environment.
    assert "→" in bot.read_text(encoding="utf-8")
    assert "→" in readme.read_text(encoding="utf-8")


def test_generated_python_formatted_without_ruff_on_path(monkeypatch, tmp_path, temp_output_dir):
    """Regression test: generated Python is formatted even when `ruff` is off PATH.

    When the CLI is installed as an isolated tool (``uv tool install`` /
    ``pipx``), only the ``pipecat``/``pc`` scripts land on PATH — Ruff's console
    script does not. ``_format_python_files`` must still run by resolving the
    bundled Ruff binary directly. Previously it shelled out to a bare ``ruff``
    and silently skipped formatting via ``FileNotFoundError``, shipping raw
    template output.
    """
    import shutil as _shutil

    # Point PATH at an empty directory so a bare `ruff` lookup fails on any
    # platform — mirroring an isolated tool install where ruff isn't exposed.
    empty_dir = tmp_path / "empty_path"
    empty_dir.mkdir()
    monkeypatch.setenv("PATH", str(empty_dir))
    assert _shutil.which("ruff") is None, "test setup: ruff should not be on PATH"

    config = ProjectConfig(
        project_name="fmt-no-path",
        bot_type="web",
        transports=["daily"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
    )
    ProjectGenerator(config).generate(output_dir=temp_output_dir, non_interactive=True)

    assert_server_ruff_clean(temp_output_dir / "fmt-no-path" / "server")


def test_format_warns_when_ruff_cannot_run(monkeypatch, temp_output_dir, capsys):
    """Regression test: a formatting failure warns instead of being silently swallowed.

    The old code caught ``FileNotFoundError`` and ``pass``ed, so a missing or
    broken Ruff produced unformatted output with no signal to the user.
    """
    config = ProjectConfig(
        project_name="warn-test",
        bot_type="web",
        transports=["daily"],
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
    )
    generator = ProjectGenerator(config)
    # Ruff can't be started: the subprocess raises FileNotFoundError.
    real_run = subprocess.run

    def _run(args, *a, **kwargs):
        if "format" in args or "check" in args:
            raise FileNotFoundError(args[0])
        return real_run(args, *a, **kwargs)

    monkeypatch.setattr(subprocess, "run", _run)
    generator.generate(output_dir=temp_output_dir, non_interactive=True)

    captured = capsys.readouterr()
    assert "Could not run Ruff" in captured.out, (
        f"expected a Ruff warning on stdout, got:\n{captured.out}"
    )


def test_collapsed_transport_construction(temp_output_dir):
    """Standard cascade bots build transports via create_transport (no match/case)."""
    path = temp_output_dir / "collapsed"
    if path.exists():
        shutil.rmtree(path)
    ProjectGenerator(
        ProjectConfig(
            project_name="collapsed",
            bot_type="web",
            transports=["smallwebrtc"],
            mode="cascade",
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
        )
    ).generate(output_dir=temp_output_dir)
    bot = (path / "server" / "bot.py").read_text()

    # Unified path: create_transport with its defaults, no per-transport match/case.
    assert "transport = await create_transport(runner_args)" in bot
    assert "transport_params" not in bot
    assert "match runner_args" not in bot
    assert "parse_telephony_websocket" not in bot

    # create_transport is imported.
    assert "from pipecat.runner.utils import create_transport" in bot

    ast.parse(bot)  # raises if the generated bot has a syntax error


@pytest.mark.parametrize(
    "video_input,video_output,profile",
    [
        (False, False, "agent-1x"),
        (True, False, "agent-1x"),
        (False, True, "agent-2x"),
        (True, True, "agent-3x"),
    ],
)
def test_cloud_agent_profile_follows_video(temp_output_dir, video_input, video_output, profile):
    """The Pipecat Cloud agent profile scales with the video the bot sends and receives."""
    name = f"profile-{int(video_input)}{int(video_output)}"
    ProjectGenerator(
        ProjectConfig(
            project_name=name,
            bot_type="web",
            transports=["daily"],
            mode="cascade",
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
            deploy_to_cloud=True,
            video_input=video_input,
            video_output=video_output,
        )
    ).generate(output_dir=temp_output_dir)
    toml = (temp_output_dir / name / "server" / "pcc-deploy.toml").read_text()
    assert f'agent_profile = "{profile}"' in toml


def test_eval_transport_needs_no_code(temp_output_dir):
    """create_transport builds the eval transport by default, so ``enable_eval`` adds
    nothing to the bot's transport code."""

    def gen(name, *, enable_eval):
        path = temp_output_dir / name
        if path.exists():
            shutil.rmtree(path)
        ProjectGenerator(
            ProjectConfig(
                project_name=name,
                bot_type="web",
                transports=["smallwebrtc"],
                mode="cascade",
                stt_service="deepgram_stt",
                llm_service="openai_llm",
                tts_service="cartesia_tts",
                enable_eval=enable_eval,
            )
        ).generate(output_dir=temp_output_dir)
        return (path / "server" / "bot.py").read_text()

    without = gen("eval-off", enable_eval=False)
    with_eval = gen("eval-on", enable_eval=True)
    for bot in (without, with_eval):
        assert "transport = await create_transport(runner_args)" in bot
        assert "EvalTransportParams" not in bot
        ast.parse(bot)  # raises if the generated bot has a syntax error


def test_eval_starter_scenarios(temp_output_dir):
    """``enable_eval`` scaffolds runnable starter scenarios plus the deps to run them."""
    from pipecat.evals.scenario import EvalScenarioFile

    def gen(name, *, enable_eval, mode="cascade", **kwargs):
        path = temp_output_dir / name
        if path.exists():
            shutil.rmtree(path)
        ProjectGenerator(
            ProjectConfig(
                project_name=name,
                bot_type="web",
                transports=["smallwebrtc"],
                mode=mode,
                enable_eval=enable_eval,
                **kwargs,
            )
        ).generate(output_dir=temp_output_dir)
        return path / "server"

    cascade_services = {
        "stt_service": "deepgram_stt",
        "llm_service": "openai_llm",
        "tts_service": "cartesia_tts",
    }

    # Off: no evals directory, no eval extra.
    server = gen("starters-off", enable_eval=False, **cascade_services)
    assert not (server / "evals").exists()
    pyproject = (server / "pyproject.toml").read_text()
    assert "evals" not in pyproject

    # Cascade: both starters are generated and parse against the real scenario
    # schema (EvalScenarioFile.load is the loader the harness itself uses).
    server = gen("starters-cascade", enable_eval=True, **cascade_services)
    text_path = server / "evals" / "starter_text.yaml"
    audio_path = server / "evals" / "starter_audio.yaml"
    (text,) = EvalScenarioFile.load(text_path)
    assert text.name == "starter_text/starter_text"
    assert text.turns[0].user is None  # the web bot greets, so turn 0 waits for it
    (audio,) = EvalScenarioFile.load(audio_path)
    assert audio.name == "starter_audio/starter_audio"
    assert audio.turns[0].user is None
    assert audio.user_audio is not None  # audio starter drives real speech in

    # The harness comes from the `evals` extra in the dev group, so the deployed
    # image (uv sync --no-dev) doesn't carry it.
    project = tomllib.loads((server / "pyproject.toml").read_text())
    assert any(d.startswith("pipecat-ai[evals]") for d in project["dependency-groups"]["dev"])
    assert not any("evals" in d for d in project["project"]["dependencies"])

    # The README documents the eval loop.
    readme = (server.parent / "README.md").read_text()
    assert "evals/starter_text.yaml" in readme

    # Realtime: no separate text LLM step, so only the audio starter is generated.
    server = gen(
        "starters-realtime",
        enable_eval=True,
        mode="realtime",
        realtime_service="openai_realtime",
    )
    assert not (server / "evals" / "starter_text.yaml").exists()
    (audio,) = EvalScenarioFile.load(server / "evals" / "starter_audio.yaml")
    assert audio.name == "starter_audio/starter_audio"


def test_eval_starter_first_turn_matches_the_bot(temp_output_dir):
    """A starter waits for a greeting only when the bot greets the eval connection."""
    from pipecat.evals.scenario import EvalScenarioFile

    cases = [
        ("tw", {"transports": ["twilio"]}, True),
        ("sipin", {"transports": ["sip_dialin"], "sip_mode": "dial-in"}, True),
        ("din", {"transports": ["daily_pstn_dialin"], "daily_pstn_mode": "dial-in"}, False),
        ("dout", {"transports": ["daily_pstn_dialout"], "daily_pstn_mode": "dial-out"}, False),
        ("sipout", {"transports": ["sip_dialout"], "sip_mode": "dial-out"}, False),
        (
            "webdin",
            {"transports": ["smallwebrtc", "daily_pstn_dialin"], "daily_pstn_mode": "dial-in"},
            False,
        ),
    ]
    for name, kwargs, bot_speaks_first in cases:
        for mode in ("cascade", "realtime"):
            project = f"{name}-{mode}"
            _gen_bot(temp_output_dir, project, mode=mode, enable_eval=True, **kwargs)
            starters = sorted((temp_output_dir / project / "server" / "evals").glob("*.yaml"))
            assert starters, project
            for path in starters:
                (scenario,) = EvalScenarioFile.load(path)
                assert (scenario.turns[0].user is None) == bot_speaks_first, path


def _gen_bot(temp_output_dir, name, *, mode="cascade", **kwargs):
    """Generate a telephony bot (cascade by default) and return its bot.py text.

    Also asserts the generated server is formatting- and Pyflakes-clean, so the
    dial-in/dial-out/SIP bots (not covered by TEST_CONFIGS) are lint-guarded too.
    """
    path = temp_output_dir / name
    if path.exists():
        shutil.rmtree(path)
    if mode == "cascade":
        services = dict(
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
        )
    else:
        services = dict(realtime_service="openai_realtime")
    ProjectGenerator(
        ProjectConfig(
            project_name=name,
            bot_type="telephony",
            mode=mode,
            **services,
            **kwargs,
        )
    ).generate(output_dir=temp_output_dir)
    assert_server_ruff_clean(path / "server")
    assert_server_ruff_lint_clean(path / "server")
    return (path / "server" / "bot.py").read_text()


def test_daily_pstn_dialin_uses_create_transport(temp_output_dir):
    """Daily PSTN dial-in is collapsed onto the unified create_transport path.

    Dial-in arrives as a typed DailyRunnerArguments and create_transport applies the
    dial-in settings from the request body, so the bot should NOT build a DailyTransport
    by hand. It still parses DailyDialinRequest for the optional personalization block."""
    bot = _gen_bot(
        temp_output_dir, "din", transports=["daily_pstn_dialin"], daily_pstn_mode="dial-in"
    )

    # Collapsed path
    assert "transport = await create_transport(runner_args)" in bot
    assert "DailyParams" not in bot
    assert "await run_bot(transport, runner_args)" in bot

    # create_transport builds the transport — no hand-built DailyTransport / settings.
    assert "DailyTransport(" not in bot
    assert "DailyDialinSettings" not in bot

    # Active, guarded personalization using the typed DailyDialinRequest.
    assert "from pipecat.runner.types import DailyDialinRequest" in bot
    assert 'isinstance(runner_args.body, dict) and "dialin_settings" in runner_args.body' in bot
    assert "DailyDialinRequest.model_validate(runner_args.body)" in bot
    assert "request.dialin_settings.From" in bot

    ast.parse(bot)


def test_twilio_active_personalization_uses_call_info(temp_output_dir):
    """Twilio bots ship active personalization matching the examples: a typed CallInfo
    + get_call_info, read via attribute access (not commented, not dict .get)."""
    bot = _gen_bot(temp_output_dir, "tw", transports=["twilio"])

    # Typed helper (CallInfo model, not a dict)
    assert "class CallInfo(BaseModel):" in bot
    assert "async def get_call_info(call_sid: str | None) -> CallInfo | None:" in bot
    assert "from pydantic import BaseModel" in bot

    # Active (uncommented) personalization with attribute access
    assert "call_data = runner_args.call_data" in bot
    assert "call_info = await get_call_info(call_data.call_id) if call_data else None" in bot
    assert "call_info.from_number" in bot
    assert "call_info.get(" not in bot  # no dict-style access

    ast.parse(bot)


_BODY_DISCRIMINATOR = 'isinstance(runner_args.body, dict) and "room_url" in runner_args.body'


def test_dialout_keeps_bespoke_but_standard_run_bot(temp_output_dir):
    """Daily PSTN dial-out is bespoke (room/token from the body, transport built by
    hand) but calls the standardized run_bot(transport, runner_args)."""
    bot = _gen_bot(
        temp_output_dir,
        "dout",
        transports=["daily_pstn_dialout"],
        daily_pstn_mode="dial-out",
        enable_eval=False,
    )

    assert "async def run_bot(transport: BaseTransport, runner_args: RunnerArguments)" in bot
    assert "await run_bot(transport, runner_args)" in bot

    # Bespoke: transport built by hand from the request body
    assert "DailyTransport(" in bot
    assert "AgentRequest.model_validate(runner_args.body)" in bot

    # Every bot can run locally, so requests without a room URL fall back to
    # create_transport.
    assert _BODY_DISCRIMINATOR in bot
    assert "transport = await create_transport(runner_args)" in bot

    ast.parse(bot)


def test_dialout_local_fallback(temp_output_dir):
    """The dial-out bot falls back to create_transport for local runs.

    The discriminator is the request-body shape (production requests carry a
    room_url), NOT the runner-args type: the dev runner's /start endpoint passes
    plain RunnerArguments for these flows."""
    bot = _gen_bot(
        temp_output_dir,
        "doutlf",
        transports=["daily_pstn_dialout", "smallwebrtc"],
        daily_pstn_mode="dial-out",
        enable_eval=True,
    )

    assert "DailyTransport(" in bot
    assert "AgentRequest.model_validate(runner_args.body)" in bot
    assert _BODY_DISCRIMINATOR in bot
    assert "transport = await create_transport(runner_args)" in bot
    assert "from pipecat.runner.utils import create_transport" in bot

    ast.parse(bot)


def test_dialout_local_run_skips_dialout_machinery(temp_output_dir):
    """In a local run there are no dial-out settings: run_bot only creates the
    DialoutManager and registers the dial-out handlers when the body carried
    them, and the bot stays silent otherwise (no greeting — the user or eval
    harness initiates)."""
    bot = _gen_bot(
        temp_output_dir,
        "doutsk",
        transports=["daily_pstn_dialout", "smallwebrtc"],
        daily_pstn_mode="dial-out",
    )

    assert "dialout_settings = None" in bot
    assert "if dialout_settings:" in bot
    assert "dialout_manager = DialoutManager(transport, dialout_settings)" in bot
    # Dial-out bots wait for the callee to speak; local runs stay silent too.
    assert "LLMRunFrame" not in bot

    ast.parse(bot)


def _gen_sip_project(temp_output_dir, name, mode):
    _gen_bot(temp_output_dir, name, transports=[f"sip_{mode.replace('-', '')}"], sip_mode=mode)
    return temp_output_dir / name / "server"


def test_sip_dialin_uses_create_transport(temp_output_dir):
    """A SIP dial-in bot is a standard create_transport bot over the SIP transport:
    no server.py, no hand-built Daily transport, and it greets the caller."""
    server = _gen_sip_project(temp_output_dir, "sipin", "dial-in")
    bot = (server / "bot.py").read_text()

    assert "transport = await create_transport(runner_args)" in bot
    assert "DailyTransport" not in bot
    assert "start_dialout" not in bot
    assert "LLMRunFrame()" in bot
    assert not (server / "server.py").exists()
    readme = (server.parent / "README.md").read_text()
    assert "Daily SIP trunk creates a SIP account for each incoming call" in readme
    # SIP calls reach the bot through its SIP account, not the runner's /ws.
    assert "a telephony provider connects to" not in readme
    assert "Daily PSTN" not in bot
    assert "dial-out" not in bot

    project = tomllib.loads((server / "pyproject.toml").read_text())
    assert "sip" in project["project"]["dependencies"][0]
    assert not any(d.startswith("twilio") for d in project["project"]["dependencies"])

    ast.parse(bot)


def test_sip_dialout_places_the_call(temp_output_dir):
    """A SIP dial-out bot dials the destination from the request body or
    SIP_DIALOUT_URI once registered, and waits for the callee to speak."""
    server = _gen_sip_project(temp_output_dir, "sipout", "dial-out")
    bot = (server / "bot.py").read_text()

    assert "transport = await create_transport(runner_args)" in bot
    assert 'dialout_settings = runner_args.body["dialout_settings"]' in bot
    assert 'dialout_settings = {"sipUri": os.getenv("SIP_DIALOUT_URI")}' in bot
    assert "if dialout_settings:" in bot
    assert "await transport.start_dialout(dialout_settings)" in bot
    assert "DialoutManager" not in bot
    assert "LLMRunFrame" not in bot
    assert not (server / "server.py").exists()
    assert "SIP_DIALOUT_URI" in (server / ".env.example").read_text()
    # On Pipecat Cloud, a dial-out request carries no SIP account: the bot needs its own.
    readme = (server.parent / "README.md").read_text()
    assert "set `SIP_USER`, `SIP_PASS` and `SIP_DOMAIN`" in readme
    assert "for each incoming call" not in readme
    assert "required on Pipecat Cloud" in (server / ".env.example").read_text()

    ast.parse(bot)


def test_bespoke_eval_only_fallback(temp_output_dir):
    """A dial-out bot with evals and no other transport has the fallback."""
    bot = _gen_bot(
        temp_output_dir,
        "douteval",
        transports=["daily_pstn_dialout"],
        daily_pstn_mode="dial-out",
        enable_eval=True,
    )

    assert _BODY_DISCRIMINATOR in bot
    assert "transport = await create_transport(runner_args)" in bot

    ast.parse(bot)


def test_bespoke_daily_local_transport(temp_output_dir):
    """A dial-out bot that also serves Daily has the fallback (used by the dev
    runner's /daily route)."""
    bot = _gen_bot(
        temp_output_dir,
        "doutdaily",
        transports=["daily_pstn_dialout", "daily"],
        daily_pstn_mode="dial-out",
    )

    assert _BODY_DISCRIMINATOR in bot
    assert "transport = await create_transport(runner_args)" in bot

    ast.parse(bot)


def test_bespoke_local_fallback_realtime(temp_output_dir):
    """The local fallback also applies to realtime bots (shared template blocks)."""
    bot = _gen_bot(
        temp_output_dir,
        "doutrt",
        mode="realtime",
        transports=["daily_pstn_dialout", "smallwebrtc"],
        daily_pstn_mode="dial-out",
        enable_eval=True,
    )

    assert _BODY_DISCRIMINATOR in bot
    assert "transport = await create_transport(runner_args)" in bot
    assert "dialout_settings = None" in bot
    assert "if dialout_settings:" in bot

    ast.parse(bot)


def test_run_bot_signature_uniform_across_modes(temp_output_dir):
    """Every generated bot — web, telephony, dial-out — shares one run_bot signature."""
    path = temp_output_dir / "webrb"
    if path.exists():
        shutil.rmtree(path)
    ProjectGenerator(
        ProjectConfig(
            project_name="webrb",
            bot_type="web",
            transports=["smallwebrtc"],
            mode="cascade",
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
        )
    ).generate(output_dir=temp_output_dir)
    web = (path / "server" / "bot.py").read_text()
    dout = _gen_bot(
        temp_output_dir, "doutrb", transports=["daily_pstn_dialout"], daily_pstn_mode="dial-out"
    )
    sig = "async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:"
    assert sig in web
    assert sig in dout


def _gen_websocket_bot(temp_output_dir, name="ws"):
    """Generate a web cascade bot over the websocket transport and return its path."""
    path = temp_output_dir / name
    if path.exists():
        shutil.rmtree(path)
    ProjectGenerator(
        ProjectConfig(
            project_name=name,
            bot_type="web",
            transports=["websocket"],
            mode="cascade",
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
        )
    ).generate(output_dir=temp_output_dir)
    return path


def test_websocket_transport_generation(temp_output_dir):
    """The websocket transport builds via create_transport, whose default params carry
    the Protobuf serializer, on the unified collapsed path."""
    path = _gen_websocket_bot(temp_output_dir)
    assert_server_ruff_clean(path / "server")
    assert_server_ruff_lint_clean(path / "server")
    bot = (path / "server" / "bot.py").read_text()

    assert "from pipecat.runner.utils import create_transport" in bot
    assert "FastAPIWebsocketParams" not in bot
    assert "ProtobufFrameSerializer" not in bot
    assert "transport = await create_transport(runner_args)" in bot
    assert "match runner_args" not in bot

    ast.parse(bot)


def _gen_video_input_bot(temp_output_dir, name, transports):
    config = ProjectConfig(
        project_name=name,
        bot_type="web",
        transports=transports,
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
        video_input=True,
    )
    ProjectGenerator(config).generate(output_dir=temp_output_dir)
    return temp_output_dir / name


def test_video_input_captures_sources(temp_output_dir):
    """Video input lists the camera in video_in_sources, so each transport that carries
    video captures it when the client connects. The screen share is listed commented
    out, for the developer to enable."""
    for transport in ("daily", "livekit", "smallwebrtc"):
        path = _gen_video_input_bot(temp_output_dir, f"video-in-{transport}", [transport])
        assert_server_ruff_clean(path / "server")
        assert_server_ruff_lint_clean(path / "server")
        bot = (path / "server" / "bot.py").read_text()

        assert "VideoInSourceParams" in bot.split("create_transport(")[0]
        assert _create_transport_overrides(bot)["video_in_enabled"] is True
        assert bot.count("video_in_sources={") == 1
        assert bot.count('"camera": VideoInSourceParams(framerate=1)') == 1
        assert bot.count('# "screenVideo": VideoInSourceParams(framerate=1)') == 1


def _create_transport_overrides(bot):
    """Return the keyword arguments of the bot's create_transport() call, evaluated."""
    call = next(
        node
        for node in ast.walk(ast.parse(bot))
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "create_transport"
    )
    return {
        kw.arg: (ast.literal_eval(kw.value) if isinstance(kw.value, ast.Constant) else kw.value)
        for kw in call.keywords
    }


def _video_out_overrides(temp_output_dir, name, transports, video_output):
    config = ProjectConfig(
        project_name=name,
        bot_type="web",
        transports=transports,
        mode="cascade",
        stt_service="deepgram_stt",
        llm_service="openai_llm",
        tts_service="cartesia_tts",
        video_output=video_output,
        enable_eval=False,
    )
    ProjectGenerator(config).generate(output_dir=temp_output_dir)
    bot = (temp_output_dir / name / "server" / "bot.py").read_text()
    return {k: v for k, v in _create_transport_overrides(bot).items() if k.startswith("video_out")}


def test_video_output_enables_video_out(temp_output_dir):
    """Video output sets video_out_enabled, so the output transport sends the bot's
    video instead of dropping it."""
    video_out = {
        "video_out_enabled": True,
        "video_out_is_live": True,
        "video_out_width": 1024,
        "video_out_height": 768,
    }
    for transport in ("daily", "livekit", "smallwebrtc"):
        assert (
            _video_out_overrides(temp_output_dir, f"vo-{transport}", [transport], True) == video_out
        )
    assert _video_out_overrides(temp_output_dir, "no-vo", ["daily", "smallwebrtc"], False) == {}


def test_krisp_filter_is_an_override(temp_output_dir):
    """Krisp reaches every transport as the audio_in_filter override."""
    bot = _gen_bot(temp_output_dir, "krisp-tw", transports=["twilio"], enable_krisp=True)
    assert "krisp_filter = krisp_viva_filter_if_available()" in bot
    assert ast.unparse(_create_transport_overrides(bot)["audio_in_filter"]) == "krisp_filter"


def _pyproject(temp_output_dir, name, **kwargs):
    ProjectGenerator(
        ProjectConfig(
            project_name=name,
            mode="cascade",
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
            **kwargs,
        )
    ).generate(output_dir=temp_output_dir)
    return tomllib.loads((temp_output_dir / name / "server" / "pyproject.toml").read_text())


def test_smallwebrtc_is_a_dev_dependency(temp_output_dir):
    """Every bot can be tested locally over SmallWebRTC: it goes in the dev group,
    so the deployed image (uv sync --no-dev) leaves it out."""
    for name, bot_type, transports in (
        ("dev-webrtc-daily", "web", ["daily"]),
        ("dev-webrtc-twilio", "telephony", ["twilio"]),
    ):
        project = _pyproject(temp_output_dir, name, bot_type=bot_type, transports=transports)
        assert "pipecat-ai[webrtc]>=1.19.0" in project["dependency-groups"]["dev"]
        assert "webrtc" not in project["project"]["dependencies"][0]

    # As a production transport it is a runtime dependency, not a dev one too.
    project = _pyproject(
        temp_output_dir, "runtime-webrtc", bot_type="web", transports=["smallwebrtc"]
    )
    assert "webrtc" in project["project"]["dependencies"][0]
    assert not any("webrtc" in d for d in project["dependency-groups"]["dev"])


def test_env_example_lists_selected_service_keys(temp_output_dir):
    """server/.env.example documents the env vars for exactly the selected services."""
    path = _gen_websocket_bot(temp_output_dir, "wsenv")
    env_example = (path / "server" / ".env.example").read_text()

    # Header + the API keys for the chosen STT/LLM/TTS providers.
    assert "Environment Variables" in env_example
    assert "DEEPGRAM_API_KEY=" in env_example
    assert "OPENAI_API_KEY=" in env_example
    assert "CARTESIA_API_KEY=" in env_example

    # No env vars for providers we didn't pick.
    assert "ELEVENLABS_API_KEY" not in env_example
    assert "ANTHROPIC_API_KEY" not in env_example


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _service_configs():
    """One cascade or realtime config per STT, LLM, TTS and realtime service."""
    base = dict(stt_service="deepgram_stt", llm_service="openai_llm", tts_service="cartesia_tts")
    for key, services in (
        ("stt_service", ServiceRegistry.STT_SERVICES),
        ("llm_service", ServiceRegistry.LLM_SERVICES),
        ("tts_service", ServiceRegistry.TTS_SERVICES),
    ):
        for service in services:
            yield service.value, dict(base, **{key: service.value}, mode="cascade")
    for service in ServiceRegistry.REALTIME_SERVICES:
        yield service.value, dict(realtime_service=service.value, mode="realtime")


@pytest.mark.parametrize(("service", "services"), list(_service_configs()))
def test_env_example_shows_each_setting_default(tmp_path, service, services):
    """Every model and voice a service reads appears in .env.example: commented out with
    the default the bot falls back to, or to be set when the service has none."""
    generator = ProjectGenerator(
        ProjectConfig(project_name="env", bot_type="web", transports=["daily"], **services)
    )
    project = generator.generate(output_dir=tmp_path, non_interactive=True)
    env = (project / "server" / ".env.example").read_text().splitlines()

    for env_var, default in ServiceRegistry.SETTING_DEFAULTS.get(service, {}).items():
        if default is None:
            assert env_var + "=" in env
            assert env[env.index(env_var + "=") - 1] == "# Required: the service has no default."
        else:
            assert f"# {env_var}={default}" in env

    # A value the bot requires has its line, ready to fill in.
    for service_value in filter(None, services.values()):
        config = ServiceLoader.get_service_config(service_value) or ""
        for env_var in re.findall(r'os\.environ\["(\w+)"\]', config):
            assert env_var + "=" in env, f"{service_value} requires {env_var}"


def test_bot_falls_back_to_the_service_default():
    """A model or voice read from the environment falls back to the service's default,
    also when .env leaves the variable empty."""
    config = ServiceLoader.get_service_config("anthropic_llm")
    assert 'model=os.getenv("ANTHROPIC_MODEL") or "claude-sonnet-4-6"' in config
    assert 'voice=int(os.getenv("CAMB_VOICE_ID") or 147320)' in ServiceLoader.get_service_config(
        "camb_tts"
    )


def test_required_values_read_with_os_environ():
    """A value with no fallback is read with os.environ[...], so a missing variable
    raises a KeyError naming it: a required constructor parameter or model field, or a
    model or voice the service has no default for. One the service can get elsewhere,
    such as an SDK reading its own variable, keeps os.getenv()."""

    def config(service):
        return ServiceLoader.get_service_config(service) or ""

    assert 'api_key=os.environ["ANTHROPIC_API_KEY"]' in config("anthropic_llm")
    assert 'voice=os.environ["ELEVENLABS_VOICE_ID"]' in config("elevenlabs_tts")
    # Required fields of the model the value is passed to, not the service's own.
    assert 'api_key=os.environ["ULTRAVOX_API_KEY"]' in config("ultravox")
    assert 'avatar_id=os.environ["HEYGEN_AVATAR_ID"]' in config("heygen_video")

    assert 'api_key=os.getenv("OPENAI_API_KEY")' in config("openai_llm")
    assert 'system_prompt=os.getenv("ULTRAVOX_SYSTEM_PROMPT")' in config("ultravox")


@pytest.mark.parametrize("min_agents", [0, 1])
def test_pcc_deploy_min_agents(temp_output_dir, min_agents):
    """pcc-deploy.toml carries the chosen warm-agent count."""
    name = f"warm-{min_agents}"
    ProjectGenerator(
        ProjectConfig(
            project_name=name,
            bot_type="web",
            transports=["daily"],
            stt_service="deepgram_stt",
            llm_service="openai_llm",
            tts_service="cartesia_tts",
            deploy_to_cloud=True,
            min_agents=min_agents,
        )
    ).generate(output_dir=temp_output_dir)
    deploy = tomllib.loads((temp_output_dir / name / "server" / "pcc-deploy.toml").read_text())
    assert deploy["scaling"]["min_agents"] == min_agents
