"""Tests for service registry integrity and completeness."""

import pytest

from pipecat.cli.registry import ServiceLoader, ServiceRegistry
from pipecat.cli.registry.service_metadata import ServiceDefinition


class TestServiceRegistryIntegrity:
    """Test that the service registry is complete and consistent."""

    def test_no_duplicate_service_values(self):
        """Verify no duplicate service values exist."""
        all_services = []
        all_services.extend(ServiceRegistry.WEBRTC_TRANSPORTS)
        all_services.extend(ServiceRegistry.TELEPHONY_TRANSPORTS)
        all_services.extend(ServiceRegistry.STT_SERVICES)
        all_services.extend(ServiceRegistry.LLM_SERVICES)
        all_services.extend(ServiceRegistry.TTS_SERVICES)
        all_services.extend(ServiceRegistry.REALTIME_SERVICES)
        all_services.extend(ServiceRegistry.VIDEO_SERVICES)

        values = [s.value for s in all_services]
        duplicates = [v for v in values if values.count(v) > 1]

        if duplicates:
            pytest.fail(f"Duplicate service values found: {', '.join(set(duplicates))}")

    def test_package_extras_are_extractable(self):
        """Verify all service packages can have their extras extracted."""
        from pipecat.cli.registry import extract_package_extra

        all_services = []
        all_services.extend(ServiceRegistry.STT_SERVICES)
        all_services.extend(ServiceRegistry.LLM_SERVICES)
        all_services.extend(ServiceRegistry.TTS_SERVICES)
        all_services.extend(ServiceRegistry.REALTIME_SERVICES)
        all_services.extend(ServiceRegistry.VIDEO_SERVICES)

        for service in all_services:
            package = service.package
            # Should not raise an exception
            extras = extract_package_extra(package)
            # If package has brackets, extras should be extracted
            if "[" in package:
                assert len(extras) > 0, f"Failed to extract extras from {package}"


class TestServiceLoader:
    """Test ServiceLoader functionality."""

    def test_client_package_requires_a_version(self):
        """A client package and its version range must be declared together."""
        with pytest.raises(ValueError, match="go together"):
            ServiceDefinition(
                value="x",
                label="X",
                package="pipecat-ai[x]",
                client_package="@pipecat-ai/x-transport",
            )
        with pytest.raises(ValueError, match="go together"):
            ServiceDefinition(
                value="x", label="X", package="pipecat-ai[x]", client_package_version="^1.0.0"
            )

    def test_get_service_by_value(self):
        """Test finding a service by value."""
        service = ServiceLoader.get_service_by_value(ServiceRegistry.STT_SERVICES, "deepgram_stt")
        assert service is not None
        assert service.value == "deepgram_stt"
        assert service.label == "Deepgram"

    def test_get_service_by_value_not_found(self):
        """Test finding a non-existent service."""
        service = ServiceLoader.get_service_by_value(
            ServiceRegistry.STT_SERVICES, "nonexistent_service"
        )
        assert service is None

    def test_get_service_config(self):
        """Test retrieving service configuration."""
        config = ServiceLoader.get_service_config("deepgram_stt")
        assert config is not None
        assert "DeepgramSTTService" in config
        assert "DEEPGRAM_API_KEY" in config

    def test_nvidia_sagemaker_configs_use_aws_region(self):
        """Test NVIDIA SageMaker services use shared AWS_REGION."""
        stt_config = ServiceLoader.get_service_config("nvidia_sagemaker_stt")
        tts_config = ServiceLoader.get_service_config("nvidia_sagemaker_tts")

        assert stt_config is not None
        assert tts_config is not None
        assert 'endpoint_name=os.environ["NVIDIA_SAGEMAKER_STT_ENDPOINT_NAME"]' in stt_config
        assert 'endpoint_name=os.environ["NVIDIA_SAGEMAKER_TTS_ENDPOINT_NAME"]' in tts_config
        assert 'region=os.getenv("AWS_REGION")' in stt_config
        assert 'region=os.getenv("AWS_REGION")' in tts_config
        assert "NVIDIA_SAGEMAKER_STT_REGION" not in stt_config
        assert "NVIDIA_SAGEMAKER_TTS_REGION" not in tts_config
        assert (
            'voice=os.getenv("NVIDIA_SAGEMAKER_TTS_VOICE_ID") or "Magpie-Multilingual.EN-US.Aria"'
            in tts_config
        )

    def test_get_service_import(self):
        """Test retrieving service imports."""
        imports = ServiceLoader.get_service_import("deepgram_stt")
        assert imports is not None
        assert len(imports) > 0
        assert any("DeepgramSTTService" in imp for imp in imports)

    def test_websocket_is_web_transport(self):
        """WebSocket is a web (WebRTC list) transport, not telephony."""
        web_options = ServiceLoader.get_transport_options("web")
        assert any(t.value == "websocket" for t in web_options)
        telephony_options = ServiceLoader.get_transport_options("telephony")
        assert all(t.value != "websocket" for t in telephony_options)

        transport = ServiceLoader.get_service_by_value(
            ServiceRegistry.WEBRTC_TRANSPORTS, "websocket"
        )
        assert transport is not None
        assert transport.package == "pipecat-ai[websocket]"

    def test_create_transport_transports_import_nothing(self):
        """Transports built by create_transport() need no imports in the bot."""
        for value in ("daily", "livekit", "smallwebrtc", "websocket", "telnyx", "plivo"):
            assert not ServiceLoader.get_service_import(value)

    @pytest.mark.parametrize(
        "service",
        ServiceRegistry.STT_SERVICES
        + ServiceRegistry.LLM_SERVICES
        + ServiceRegistry.TTS_SERVICES
        + ServiceRegistry.REALTIME_SERVICES
        + ServiceRegistry.VIDEO_SERVICES,
        ids=lambda s: s.value,
    )
    def test_every_service_package_is_extractable(self, service):
        """Test that every service's package extra can be extracted."""
        from pipecat.cli.registry import extract_package_extra

        service_value = service.value
        package = service.package

        # Should not raise an exception
        extras = extract_package_extra(package)

        # Package should have correct format
        assert package.startswith("pipecat-ai"), (
            f"Service {service_value} package should start with 'pipecat-ai', got: {package}"
        )

        # If package has brackets, extras should be extracted
        if "[" in package:
            assert len(extras) > 0, (
                f"Failed to extract extras from {service_value} package: {package}"
            )

    def test_extract_extras_for_cascade(self):
        """Test extracting extras for a cascade pipeline."""
        services = {
            "transports": ["daily"],
            "stt": "deepgram_stt",
            "llm": "openai_llm",
            "tts": "cartesia_tts",
        }

        extras = ServiceLoader.extract_extras_for_services(services)

        # Should always include these
        assert "runner" in extras
        assert "silero" in extras

        # Should include service-specific extras
        assert "daily" in extras
        assert "deepgram" in extras
        assert "openai" in extras
        assert "cartesia" in extras

    def test_extract_extras_for_realtime(self):
        """Test extracting extras for a realtime pipeline."""
        services = {
            "transports": ["daily"],
            "realtime": "openai_realtime",
        }

        extras = ServiceLoader.extract_extras_for_services(services)

        assert "runner" in extras
        assert "silero" in extras
        assert "daily" in extras
        assert "openai" in extras

    def test_extract_extras_with_video_service(self):
        """Test extracting extras when a video service is included."""
        services = {
            "transports": ["daily"],
            "stt": "deepgram_stt",
            "llm": "openai_llm",
            "tts": "cartesia_tts",
            "video": "tavus_video",
        }

        extras = ServiceLoader.extract_extras_for_services(services)

        # Should include video service extra
        assert "tavus" in extras

        # Should still include other service extras
        assert "runner" in extras
        assert "silero" in extras
        assert "daily" in extras
        assert "deepgram" in extras
        assert "openai" in extras
        assert "cartesia" in extras

    def test_extract_multi_extra_package(self):
        """Test extracting multiple extras from a multi-extra package string."""
        from pipecat.cli.registry import extract_package_extra

        extras = extract_package_extra("pipecat-ai[deepgram,sagemaker]")
        assert extras == ["deepgram", "sagemaker"]

    def test_extract_single_extra_package(self):
        """Test extracting a single extra returns a one-element list."""
        from pipecat.cli.registry import extract_package_extra

        extras = extract_package_extra("pipecat-ai[deepgram]")
        assert extras == ["deepgram"]

    def test_extract_no_extra_package(self):
        """Test extracting extras from a package with no extras returns empty list."""
        from pipecat.cli.registry import extract_package_extra

        extras = extract_package_extra("pipecat-ai")
        assert extras == []

    def test_extract_extras_for_sagemaker_service(self):
        """Test that SageMaker services produce separate extras, not a combined string."""
        # Find a SageMaker STT service if it exists
        sagemaker_stt = ServiceLoader.get_service_by_value(
            ServiceRegistry.STT_SERVICES, "deepgram_sagemaker_stt"
        )
        if sagemaker_stt is None:
            pytest.skip("deepgram_sagemaker_stt service not in registry")

        services = {
            "transports": ["daily"],
            "stt": "deepgram_sagemaker_stt",
            "llm": "openai_llm",
            "tts": "cartesia_tts",
        }

        extras = ServiceLoader.extract_extras_for_services(services)

        # Should contain separate "deepgram" and "sagemaker" extras, not "deepgram,sagemaker"
        assert "deepgram" in extras
        assert "sagemaker" in extras
        assert "deepgram,sagemaker" not in extras

    def test_validate_service_exists(self):
        """Test service existence validation."""
        assert ServiceLoader.validate_service_exists("deepgram_stt") is True
        assert ServiceLoader.validate_service_exists("daily") is True
        assert ServiceLoader.validate_service_exists("nonexistent") is False

    def test_observability_feature_imports_exist(self):
        """Test that observability feature imports are defined."""
        assert "observability" in ServiceRegistry.FEATURE_IMPORTS
        observability_imports = ServiceRegistry.FEATURE_IMPORTS["observability"]
        assert any("WhiskerObserver" in imp for imp in observability_imports)

    def test_get_imports_with_observability(self):
        """Test that observability imports are included when enabled."""
        services = {
            "transports": ["daily"],
            "stt": "deepgram_stt",
            "llm": "openai_llm",
            "tts": "cartesia_tts",
        }
        features = {
            "observability": True,
        }

        imports = ServiceLoader.get_imports_for_services(services, features, "web")

        # Check that observability imports are included
        import_str = "\n".join(imports)
        assert "WhiskerObserver" in import_str
        assert "pipecat_whisker" in import_str

    def test_get_imports_with_video_service(self):
        """Test that video service imports are included when a video service is selected."""
        services = {
            "transports": ["daily"],
            "stt": "deepgram_stt",
            "llm": "openai_llm",
            "tts": "cartesia_tts",
            "video": "tavus_video",
        }
        features = {
            "observability": False,
        }

        imports = ServiceLoader.get_imports_for_services(services, features, "web")

        # Check that video service imports are included
        import_str = "\n".join(imports)
        assert "TavusVideoService" in import_str
        assert "pipecat.services.tavus" in import_str

    def test_video_services_have_correct_metadata(self):
        """Test that all video services have the expected metadata."""
        for video_service in ServiceRegistry.VIDEO_SERVICES:
            # All video services should have env_prefix
            assert video_service.env_prefix is not None, f"{video_service.value} missing env_prefix"

            # All video services should have class_name
            assert video_service.class_name is not None, f"{video_service.value} missing class_name"
            assert len(video_service.class_name) > 0, f"{video_service.value} has empty class_name"

            # All video services should have include_params
            assert video_service.include_params is not None, (
                f"{video_service.value} missing include_params"
            )
            assert "api_key" in video_service.include_params, (
                f"{video_service.value} should include api_key param"
            )


class TestTransportImportBranching:
    """Test the dial-out / SIP branching in get_imports_for_services.

    Every bot imports create_transport(): Daily PSTN dial-out builds its production
    transport by hand but uses it for local runs. Dial-out bots also wait for the
    callee instead of kicking off the LLM.
    """

    BASE = {"stt": "deepgram_stt", "llm": "openai_llm", "tts": "cartesia_tts"}

    def _imports(self, transport):
        services = {"transports": [transport], **self.BASE}
        return "\n".join(ServiceLoader.get_imports_for_services(services, {}, "web"))

    @pytest.mark.parametrize(
        "transport",
        [
            "daily",
            "daily_pstn_dialin",
            "daily_pstn_dialout",
            "sip_dialin",
            "sip_dialout",
        ],
    )
    def test_create_transport_imported(self, transport):
        assert "from pipecat.runner.utils import create_transport" in self._imports(transport)

    @pytest.mark.parametrize(
        "transport,expects_llm_run_frame",
        [
            ("daily", True),
            ("daily_pstn_dialin", True),
            ("sip_dialin", True),  # dial-in still kicks off the LLM
            ("daily_pstn_dialout", False),  # dial-out waits for the callee
            ("sip_dialout", False),
        ],
    )
    def test_llm_run_frame_import_branch(self, transport, expects_llm_run_frame):
        imports = self._imports(transport)
        assert ("LLMRunFrame" in imports) is expects_llm_run_frame


class TestEnvExampleCoverage:
    """Every env var a generated service config reads must appear in .env.example."""

    _SLOTS = [
        ("stt_service", ServiceRegistry.STT_SERVICES),
        ("llm_service", ServiceRegistry.LLM_SERVICES),
        ("tts_service", ServiceRegistry.TTS_SERVICES),
        ("realtime_service", ServiceRegistry.REALTIME_SERVICES),
        ("video_service", ServiceRegistry.VIDEO_SERVICES),
    ]

    @pytest.mark.parametrize(
        "slot,service",
        [(slot, service) for slot, services in _SLOTS for service in services],
        ids=lambda x: x if isinstance(x, str) else x.value,
    )
    def test_config_env_vars_are_in_env_example(self, slot, service, tmp_path):
        import re

        from pipecat.cli.generators.project import ProjectGenerator
        from pipecat.cli.prompts.questions import ProjectConfig

        config_code = ServiceLoader.get_service_config(service.value)
        env_vars = set(re.findall(r'os\.getenv\("([A-Z0-9_]+)"', config_code))

        config = ProjectConfig(project_name="test", bot_type="web", **{slot: service.value})
        project = ProjectGenerator(config).generate(output_dir=tmp_path, non_interactive=True)
        env_example = (project / "server" / ".env.example").read_text()

        # A variable counts as present whether it is written as a line to fill in
        # or as a commented-out optional line.
        present = set(re.findall(r"^#?\s*([A-Z0-9_]+)=", env_example, re.MULTILINE))

        missing = env_vars - present
        assert not missing, f"{service.value} reads {sorted(missing)} but .env.example lacks them"


class TestGeneratedServiceCode:
    """Every offered service's generated bot.py must assign a call to the service's class."""

    _SLOTS = [
        ("stt_service", "stt", ServiceRegistry.STT_SERVICES),
        ("llm_service", "llm", ServiceRegistry.LLM_SERVICES),
        ("tts_service", "tts", ServiceRegistry.TTS_SERVICES),
        ("realtime_service", "llm", ServiceRegistry.REALTIME_SERVICES),
        ("video_service", "video", ServiceRegistry.VIDEO_SERVICES),
    ]

    @pytest.mark.parametrize(
        "slot,var,service",
        [(slot, var, service) for slot, var, services in _SLOTS for service in services],
        ids=lambda x: x if isinstance(x, str) else x.value,
    )
    def test_bot_assigns_service_instance(self, slot, var, service, tmp_path):
        import ast

        from pipecat.cli.generators.project import ProjectGenerator
        from pipecat.cli.prompts.questions import ProjectConfig

        mode = "realtime" if slot == "realtime_service" else "cascade"
        config = ProjectConfig(
            project_name="test", bot_type="web", mode=mode, **{slot: service.value}
        )
        project = ProjectGenerator(config).generate(output_dir=tmp_path, non_interactive=True)
        tree = ast.parse((project / "server" / "bot.py").read_text())

        values = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == [var]
        ]
        assert len(values) == 1, f"expected one `{var} = ...`, found {len(values)}"
        call = values[0]
        assert isinstance(call, ast.Call) and ast.unparse(call.func) in service.class_name, (
            f"`{var}` is not assigned a call to {service.class_name}"
        )

    @pytest.mark.parametrize(
        "service",
        [
            service
            for service in ServiceRegistry.REALTIME_SERVICES
            if "SessionProperties(" in ServiceLoader.get_service_config(service.value)
        ],
        ids=lambda service: service.value,
    )
    def test_session_properties_use_known_fields(self, service):
        """The event models ignore unknown keywords, so a misplaced setting is lost silently."""
        import ast

        from pydantic import BaseModel

        namespace = {}
        for statement in ServiceLoader.get_service_import(service.value):
            if ".events import" in statement:
                exec(statement, namespace)

        models = {
            name: value
            for name, value in namespace.items()
            if isinstance(value, type) and issubclass(value, BaseModel)
        }
        assert "SessionProperties" in models

        for node in ast.walk(ast.parse(ServiceLoader.get_service_config(service.value))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in models:
                name = ast.unparse(node.func)
                fields = models[name].model_fields
                unknown = [kw.arg for kw in node.keywords if kw.arg not in fields]
                assert not unknown, f"{name} has no field {unknown}"
