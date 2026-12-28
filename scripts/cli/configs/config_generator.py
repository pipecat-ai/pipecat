#!/usr/bin/env python3
"""
Auto-generate service initialization configurations.

This script inspects Pipecat service classes and generates SERVICE_CONFIGS
by analyzing constructor signatures and mapping parameters to environment variables.

Usage:
    uv run scripts/cli/configs/config_generator.py [--preview]

Options:
    --preview    Show generated configs without writing to file
"""

import ast
import inspect
import json
import re
import sys
import textwrap
from enum import Enum
from functools import cache
from pathlib import Path

# Add src and imports directories to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "scripts" / "cli" / "imports"))

from import_generator import find_class_in_directory  # type: ignore

from pipecat.cli.registry import ServiceRegistry
from pipecat.cli.registry.service_metadata import (
    DEFAULT_SYSTEM_INSTRUCTION,
    MANUAL_SERVICE_CONFIGS,
    ServiceDefinition,
)

# Parameter name -> environment variable suffix mapping
# Handles special cases where parameter names don't match env var conventions
PARAM_TO_ENV_SUFFIX = {
    "api_key": "API_KEY",
    "credentials": "APPLICATION_CREDENTIALS",
    "credentials_path": "TEST_CREDENTIALS",
    "region": "REGION",
    "region_name": "REGION",
    "voice_id": "VOICE_ID",
    "voice": "VOICE_ID",
    "replica_id": "REPLICA_ID",
    "face_id": "FACE_ID",
    "model": "MODEL",
    "base_url": "BASE_URL",
    "endpoint": "ENDPOINT",
    "hf_token": "HF_TOKEN",
    "aws_access_key_id": "ACCESS_KEY_ID",
    "aws_session_token": "SESSION_TOKEN",
    "aws_secret_access_key": "SECRET_ACCESS_KEY",
    "access_key_id": "ACCESS_KEY_ID",
    "secret_access_key": "SECRET_ACCESS_KEY",
    "session_token": "SESSION_TOKEN",
    "project_id": "PROJECT_ID",
    "location": "LOCATION",
    "system_instruction": "SYSTEM_INSTRUCTION",
    "instructions": "INSTRUCTIONS",
    "group_id": "GROUP_ID",
    "model_name": "MODEL_NAME",
}

# Parameters that should be hardcoded to specific values (not env vars)
HARDCODED_PARAMS = {
    "aiohttp_session": "session",
    "session": "session",
}

# Settings-only params that use a hardcoded literal value instead of an env var
HARDCODED_SETTINGS = {
    "system_instruction": f'"{DEFAULT_SYSTEM_INSTRUCTION}"',
}

# Settings a generated bot reads from the environment with the service's own default
# as the fallback, so the developer sees the value and an unset or empty variable
# still gets one. A setting whose service has no default is required.
DEFAULTED_SETTINGS = ("model", "voice", "llm_model")

# `<setting>=os.getenv("<ENV>")` in a generated config.
_ENV_READ = re.compile(r'\b(?P<field>\w+)=os\.getenv\("(?P<env>\w+)"\)')

_MISSING = object()


def _literal_or_module_value(node: ast.expr, module_globals: dict, init_params: dict):
    """Evaluate a default expression from a service's source, or return _MISSING.

    Handles literals, module-level names and attributes (e.g. ``Model.SMALL.value``),
    and a constructor parameter passed through (its own default).
    """
    try:
        return ast.literal_eval(node)
    except ValueError:
        pass
    if isinstance(node, ast.Name) and node.id in init_params:
        default = init_params[node.id].default
        return _MISSING if default is inspect.Parameter.empty else default
    try:
        return eval(compile(ast.Expression(node), "<default>", "eval"), dict(module_globals))
    except Exception:
        return _MISSING


def _init_trees(service_class):
    """Yield each ``__init__`` in the MRO as a parsed tree, with its module and parameters."""
    for klass in service_class.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        except (OSError, TypeError, SyntaxError):
            continue
        yield tree, vars(sys.modules[klass.__module__]), dict(inspect.signature(init).parameters)


def _default_from_source(service_class, field: str):
    """The default a service's ``__init__`` gives ``field``, read from its source.

    Reads the first ``Settings(...)`` call in the MRO that sets ``field``. When that
    value is a parameter that defaults to None, or there is no such call, reads the
    ``field or <default>`` idiom (e.g. ``voice = voice or "aura-2-helena-en"``).
    Nothing is built, so no credentials or network are needed. Returns _MISSING when
    neither is found.
    """
    value = _MISSING
    for tree, module_globals, init_params in _init_trees(service_class):
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "Settings"
            ):
                for kw in node.keywords:
                    if kw.arg == field:
                        value = _literal_or_module_value(kw.value, module_globals, init_params)
                        break
            if value is not _MISSING:
                break
        if value is not _MISSING:
            break
    if value is not _MISSING and value is not None:
        return value

    for tree, module_globals, init_params in _init_trees(service_class):
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.BoolOp)
                and isinstance(node.op, ast.Or)
                and isinstance(node.values[0], ast.Name)
                and node.values[0].id == field
            ):
                fallback = _literal_or_module_value(node.values[1], module_globals, init_params)
                if fallback is not _MISSING and fallback is not None:
                    return fallback

    # Some services build their defaults outside __init__, e.g. in a module-level
    # `_default_settings()` that calls their settings class by name.
    settings_class = getattr(service_class, "Settings", None)
    if settings_class is not None:
        module = sys.modules[service_class.__module__]
        try:
            tree = ast.parse(inspect.getsource(module))
        except (OSError, TypeError, SyntaxError):
            return value
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == settings_class.__name__
            ):
                for kw in node.keywords:
                    if kw.arg == field:
                        found = _literal_or_module_value(kw.value, vars(module), {})
                        if found is not _MISSING and found is not None:
                            return found
    return value


def _class_default(klass, field: str):
    """The default of ``field`` as a constructor parameter or a Pydantic model field."""
    model_fields = getattr(klass, "model_fields", None)
    if isinstance(model_fields, dict) and field in model_fields:
        return model_fields[field].default
    param = inspect.signature(klass.__init__).parameters.get(field)
    if param is not None and param.default is not inspect.Parameter.empty:
        return param.default
    return _MISSING


def resolve_setting_default(service_value: str, field: str) -> str | int | None:
    """The default for a service setting that a generated bot reads from the environment.

    In order: the registry's ``param_defaults`` (for a service whose default its source
    doesn't state, e.g. one picked from a table), then, for each class the service
    lists, the default its ``__init__`` source gives the setting, and the setting's
    default as a constructor parameter or model field. None when there is no default.
    """
    service_meta = get_service_metadata(service_value)
    if service_meta and service_meta.param_defaults and field in service_meta.param_defaults:
        return service_meta.param_defaults[field]

    for klass in get_service_classes(service_value):
        for value in (_default_from_source(klass, field), _class_default(klass, field)):
            if isinstance(value, Enum):
                value = value.value
            if isinstance(value, (str, int)) and not isinstance(value, bool) and value != "":
                return value
    return None


def apply_setting_defaults(
    service_value: str, config: str
) -> tuple[str, dict[str, str | int | None]]:
    """Give each model and voice read in ``config`` the service's default as its fallback.

    Rewrites ``model=os.getenv("X")`` to ``model=os.getenv("X") or "<default>"``. The
    ``or`` also covers a variable set to an empty string, which a copied
    ``.env.example`` leaves behind. A setting with no default is required and reads
    ``os.environ["X"]``.

    Returns:
        The rewritten config, and each setting's environment variable mapped to its
        default, or to None when the service has no default.
    """
    settings: dict[str, str | int | None] = {}

    def rewrite(match: re.Match) -> str:
        field, env = match["field"], match["env"]
        if field not in DEFAULTED_SETTINGS:
            return match[0]
        default = resolve_setting_default(service_value, field)
        settings[env] = default
        if default is None:
            # Required: the service has no default to fall back to.
            return f'{field}=os.environ["{env}"]'
        if isinstance(default, int):
            # The environment holds a string; the setting takes a number.
            return f'{field}=int(os.getenv("{env}") or {default})'
        return f'{field}=os.getenv("{env}") or "{default}"'

    return _ENV_READ.sub(rewrite, config), settings


@cache
def _find_class(service_value: str, class_name: str):
    """The class a config calls by ``class_name``: one of the service's own, or by search."""
    for klass in get_service_classes(service_value):
        if klass.__name__ == class_name:
            return klass
    import pipecat

    result = find_class_in_directory(Path(pipecat.__file__).parent / "services", class_name)
    if not result:
        return None
    try:
        return getattr(__import__(result[1], fromlist=[class_name]), class_name)
    except Exception:
        return None


def _is_required(klass, name: str) -> bool | None:
    """Whether ``klass`` requires ``name``, as a Pydantic field or constructor parameter.

    None when ``klass`` doesn't take ``name`` by that name (e.g. it passes ``**kwargs``
    through).
    """
    model_fields = getattr(klass, "model_fields", None)
    if isinstance(model_fields, dict) and name in model_fields:
        return model_fields[name].is_required()
    param = inspect.signature(klass.__init__).parameters.get(name)
    if param is None:
        return None
    return param.default is inspect.Parameter.empty


def _required_reads(service_value: str, config: str) -> set[tuple[str, str]]:
    """The ``(argument, ENV)`` pairs in ``config`` whose callee requires the argument.

    Each ``os.getenv("ENV")`` read is checked against the class it is passed to in
    the config, e.g. ``OneShotInputParams(api_key=...)``, not only the service class.
    """
    try:
        tree = ast.parse(config)
    except SyntaxError:
        return set()
    required = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        class_name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        # Classes only: skip calls such as os.getenv() and the Settings(...) blocks.
        if not class_name or not class_name[0].isupper() or class_name == "Settings":
            continue
        klass = _find_class(service_value, class_name)
        if klass is None:
            continue
        for kw in node.keywords:
            value = kw.value
            if (
                kw.arg
                and isinstance(value, ast.Call)
                and ast.unparse(value.func) == "os.getenv"
                and len(value.args) == 1
                and isinstance(value.args[0], ast.Constant)
                and _is_required(klass, kw.arg)
            ):
                required.add((kw.arg, value.args[0].value))
    return required


def apply_required_reads(service_value: str, config: str) -> str:
    """Read each value the service requires with ``os.environ[...]``.

    A required constructor parameter or model field has no other source, such as an
    SDK that reads its own variable or a cloud credential chain, so a missing variable
    raises a KeyError that names it. An optional one keeps ``os.getenv()``, which
    leaves those other sources free to supply the value.
    """
    required = _required_reads(service_value, config)

    def rewrite(match: re.Match) -> str:
        field, env = match["field"], match["env"]
        if (field, env) not in required:
            return match[0]
        return f'{field}=os.environ["{env}"]'

    return _ENV_READ.sub(rewrite, config)


@cache
def get_service_classes(service_value: str) -> tuple:
    """Import and return each class a service's metadata lists, primary class first."""
    service_def = get_service_metadata(service_value)
    if not service_def or not service_def.class_name:
        return ()
    class_names = service_def.class_name
    if not isinstance(class_names, list):
        class_names = [class_names]

    import pipecat

    pipecat_path = Path(pipecat.__file__).parent
    classes = []
    for class_name in class_names:
        try:
            result = find_class_in_directory(pipecat_path / "services", class_name)
            if not result:
                continue
            _, module_path = result
            module = __import__(module_path, fromlist=[class_name])
            classes.append(getattr(module, class_name))
        except Exception as e:
            print(f"  # Warning: Could not import {service_value}: {e}", file=sys.stderr)
    return tuple(classes)


def get_service_class(service_value: str):
    """Import and return the service's primary class for inspection."""
    classes = get_service_classes(service_value)
    return classes[0] if classes else None


def get_service_metadata(service_value: str) -> ServiceDefinition | None:
    """Get metadata for a service from the registry."""
    all_services = (
        ServiceRegistry.STT_SERVICES
        + ServiceRegistry.LLM_SERVICES
        + ServiceRegistry.TTS_SERVICES
        + ServiceRegistry.REALTIME_SERVICES
        + ServiceRegistry.VIDEO_SERVICES
    )

    service_def = next((s for s in all_services if s.value == service_value), None)
    return service_def


def get_env_var_name(service_value: str, param_name: str) -> str:
    """Generate environment variable name for a service parameter."""
    # Get prefix from service metadata
    service_meta = get_service_metadata(service_value)
    if service_meta and service_meta.env_prefix:
        prefix = service_meta.env_prefix
    else:
        # Fallback if metadata is missing
        prefix = service_value.upper()

    # Use mapped suffix if available, otherwise convert param name
    suffix = PARAM_TO_ENV_SUFFIX.get(param_name, param_name.upper())

    return f"{prefix}_{suffix}"


def should_skip_parameter(param_name: str, param: inspect.Parameter) -> bool:
    """Determine if a parameter should be skipped in generation."""
    # Skip self, *args, **kwargs
    if param_name in ("self", "args", "kwargs"):
        return True
    if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        return True

    # Skip the settings parameter (generated separately for Settings pattern services)
    if param_name == "settings":
        return True

    # Skip params that are hardcoded
    if param_name in HARDCODED_PARAMS:
        return False  # Don't skip, but will be handled specially

    return False


def generate_param_code(
    service_value: str, param_name: str, param: inspect.Parameter, is_multiline: bool = False
) -> str | None:
    """Generate the initialization code for a single parameter.

    Returns None if the parameter should be skipped.
    Includes:
    - Required parameters (no default)
    - Parameters listed in service metadata's include_params
    - Hardcoded parameters (like aiohttp_session)
    """
    # Handle hardcoded parameters (special cases like aiohttp_session)
    if param_name in HARDCODED_PARAMS:
        return f"{param_name}={HARDCODED_PARAMS[param_name]}"

    # Check if parameter has a default value
    has_default = param.default != inspect.Parameter.empty

    # Get the include list from service metadata
    # settings_params entries are implicitly included (they need to be generated
    # even if the constructor param has a default value)
    service_meta = get_service_metadata(service_value)
    include_list = list(service_meta.include_params or []) if service_meta else []
    if service_meta and service_meta.settings_params:
        for sp in service_meta.settings_params:
            if sp not in include_list:
                include_list.append(sp)

    # Skip parameters with defaults UNLESS they're in this service's include list
    if has_default and param_name not in include_list:
        return None

    # Include this parameter - generate env var code
    env_var = get_env_var_name(service_value, param_name)

    # A string default stays the fallback, so an unset variable keeps the service's
    # default instead of passing None, e.g. gladia_stt's url, asyncai_tts's ""
    if has_default and isinstance(param.default, str):
        return f"{param_name}=os.getenv({json.dumps(env_var)}, {json.dumps(param.default)})"

    return f'{param_name}=os.getenv("{env_var}")'


def get_init_parameters(service_class) -> dict[str, inspect.Parameter]:
    """Get __init__ parameters for the service class.

    Uses inspect.signature which resolves inheritance automatically —
    if the class defines its own __init__, those params are returned;
    otherwise, the nearest parent's __init__ params are used.
    """
    sig = inspect.signature(service_class.__init__)
    return dict(sig.parameters)


def _format_direct(class_name: str, param_codes: list[str]) -> str:
    """Format initialization code without Settings pattern."""
    if not param_codes:
        return f"{class_name}()"
    elif len(param_codes) == 1:
        return f"{class_name}({param_codes[0]})"
    else:
        lines = [f"{class_name}("]
        for i, code in enumerate(param_codes):
            comma = "," if i < len(param_codes) - 1 else ""
            lines.append(f"        {code}{comma}")
        lines.append("    )")
        return "\n".join(lines)


def _format_with_settings(
    class_name: str, direct_codes: list[str], settings_codes: list[str]
) -> str:
    """Format initialization code with nested Settings(...) block."""
    lines = [f"{class_name}("]
    for code in direct_codes:
        lines.append(f"        {code},")
    lines.append(f"        settings={class_name}.Settings(")
    for code in settings_codes:
        lines.append(f"            {code},")
    lines.append("        ),")
    lines.append("    )")
    return "\n".join(lines)


def generate_service_config(service_value: str) -> str | None:
    """Generate initialization code for a service by inspecting its class."""
    # Check if this service has manual_config flag in metadata
    service_meta = get_service_metadata(service_value)
    has_manual_flag = service_meta and getattr(service_meta, "manual_config", False)

    # Check if this is a special case that needs manual handling
    if has_manual_flag:
        print(
            f"  # Skipping {service_value} (special case - manual config required)", file=sys.stderr
        )
        return None

    service_class = get_service_class(service_value)
    if not service_class:
        print(f"  # Could not load class for {service_value}", file=sys.stderr)
        return None

    # Get class name
    class_name = service_class.__name__

    # Get all parameters including from parent classes
    try:
        all_params = get_init_parameters(service_class)
    except Exception as e:
        print(f"  # Could not inspect {class_name}: {e}", file=sys.stderr)
        return None

    # Check if this service uses the Settings pattern
    settings_param_names = service_meta.settings_params if service_meta else None

    # Generate parameter code, splitting into direct and settings buckets
    direct_codes = []
    settings_codes = []

    for param_name, param in all_params.items():
        if should_skip_parameter(param_name, param):
            continue

        param_code = generate_param_code(service_value, param_name, param)
        if param_code:
            if settings_param_names is not None and param_name in settings_param_names:
                # Use hardcoded value if defined, otherwise use the generated env var code
                if param_name in HARDCODED_SETTINGS:
                    settings_codes.append(f"{param_name}={HARDCODED_SETTINGS[param_name]}")
                else:
                    settings_codes.append(param_code)
            else:
                direct_codes.append(param_code)

    # Generate entries for include_params not found in the constructor
    # (e.g. api_key lives on a parent class but the child's __init__ doesn't expose it)
    found_params = {code.split("=")[0] for code in direct_codes + settings_codes}
    include_params = service_meta.include_params or [] if service_meta else []
    for ip in include_params:
        if ip not in found_params and ip not in (settings_param_names or []):
            env_var = get_env_var_name(service_value, ip)
            direct_codes.append(f'{ip}=os.getenv("{env_var}")')

    if settings_param_names is not None:
        # Generate entries for settings_params that weren't found in the constructor
        # (they are Settings-only fields, e.g. "voice" exists on Settings but the
        # constructor uses "voice_id" which is an alias)
        found_settings = {code.split("=")[0] for code in settings_codes}
        for sp in settings_param_names:
            if sp not in found_settings:
                if sp in HARDCODED_SETTINGS:
                    settings_codes.append(f"{sp}={HARDCODED_SETTINGS[sp]}")
                else:
                    env_var = get_env_var_name(service_value, sp)
                    settings_codes.append(f'{sp}=os.getenv("{env_var}")')

        return _format_with_settings(class_name, direct_codes, settings_codes)
    else:
        return _format_direct(class_name, direct_codes)


def generate_all_configs() -> tuple[
    dict[str, str], dict[str, dict[str, str | int | None]], list[str]
]:
    """Generate configurations for all services.

    Returns:
        The configs keyed by service value; each service's model and voice settings,
        their environment variables mapped to their defaults (None when the service has
        none); and the values of services whose config couldn't be generated (e.g.
        because the service module failed to import).
    """
    configs = {}
    setting_defaults: dict[str, dict[str, str | int | None]] = {}
    failed = []

    all_services = [
        ("STT", ServiceRegistry.STT_SERVICES),
        ("LLM", ServiceRegistry.LLM_SERVICES),
        ("TTS", ServiceRegistry.TTS_SERVICES),
        ("Realtime", ServiceRegistry.REALTIME_SERVICES),
        ("Video", ServiceRegistry.VIDEO_SERVICES),
    ]

    for service_type, services in all_services:
        print(f"\n# Generating {service_type} services...", file=sys.stderr)
        for service in services:
            service_value = service.value

            # Check if this service has a manual config
            if service_value in MANUAL_SERVICE_CONFIGS:
                config = MANUAL_SERVICE_CONFIGS[service_value]
                label = " (manual config)"
            else:
                config = generate_service_config(service_value)
                label = ""
            if not config:
                failed.append(service_value)
                print(f"  ✗ {service_value} (failed)", file=sys.stderr)
                continue

            config, settings = apply_setting_defaults(service_value, config)
            config = apply_required_reads(service_value, config)
            configs[service_value] = config
            if settings:
                setting_defaults[service_value] = settings
            no_default = [env for env, default in settings.items() if default is None]
            if no_default:
                label += f" (no default: {', '.join(no_default)})"
            print(f"  ✓ {service_value}{label}", file=sys.stderr)

    return configs, setting_defaults, failed


def format_config_dict(configs: dict[str, str]) -> str:
    """Format the configs dictionary as Python code."""
    lines = []
    lines.append("SERVICE_CONFIGS = {")

    # Group by service type
    categories = [
        ("# STT Services", ServiceRegistry.STT_SERVICES),
        ("# LLM Services", ServiceRegistry.LLM_SERVICES),
        ("# TTS Services", ServiceRegistry.TTS_SERVICES),
        ("# Realtime Services", ServiceRegistry.REALTIME_SERVICES),
        ("# Video Services", ServiceRegistry.VIDEO_SERVICES),
    ]

    for comment, services in categories:
        lines.append(f"    {comment}")
        for service in services:
            service_value = service.value
            if service_value in configs:
                config_code = configs[service_value]

                # Check if multi-line
                if "\n" in config_code:
                    # Multi-line config with implicit string concatenation
                    lines.append(f"    '{service_value}': (")
                    for line in config_code.split("\n"):
                        if line:
                            escaped_line = line.replace("'", "\\'")
                            lines.append(f"        '{escaped_line}\\n'")
                    lines.append("    ),")
                else:
                    # Single-line config - use single quotes throughout
                    lines.append(f"    '{service_value}': '{config_code}',")

    lines.append("}")
    return "\n".join(lines)


def format_setting_defaults(setting_defaults: dict[str, dict[str, str | int | None]]) -> str:
    """Format each service's model and voice defaults, keyed by environment variable."""
    lines = [
        "",
        "# Each service's model and voice settings: the environment variable a generated",
        "# bot reads, mapped to the service's default (None when the service has none).",
        "SETTING_DEFAULTS: dict[str, dict[str, str | int | None]] = {",
    ]
    for service_value, settings in setting_defaults.items():
        lines.append(f"    {service_value!r}: {{")
        for env, default in settings.items():
            lines.append(f"        {env!r}: {default!r},")
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate service configurations")
    parser.add_argument("--preview", action="store_true", help="Preview without writing")
    args = parser.parse_args()

    print("=" * 80, file=sys.stderr)
    print("SERVICE CONFIG GENERATOR", file=sys.stderr)
    print("=" * 80, file=sys.stderr)

    # Generate configs
    configs, setting_defaults, failed = generate_all_configs()
    if failed:
        # Writing the file now would silently drop these services from the CLI.
        sys.exit(
            f"\n❌ Could not generate configs for: {', '.join(failed)}\n"
            "   See the warnings above. A service module that fails to import usually\n"
            "   means its extra isn't installed: run\n"
            "   `uv sync --group dev --all-extras --no-extra gstreamer --no-extra local`."
        )

    print(f"\n\n# Generated {len(configs)} service configurations", file=sys.stderr)

    # Format as Python code
    formatted = format_config_dict(configs) + "\n" + format_setting_defaults(setting_defaults)

    if args.preview:
        print("\n" + "=" * 80)
        print("PREVIEW OF GENERATED CONFIGS:")
        print("=" * 80)
        print(formatted)
    else:
        # Write to file
        output_file = project_root / "src" / "pipecat" / "cli" / "registry" / "_configs.py"

        header = '''"""AUTO-GENERATED SERVICE CONFIGURATIONS.

⚠️  DO NOT EDIT THIS FILE DIRECTLY ⚠️

This file is automatically generated from service_metadata.py.
To make changes, edit service_metadata.py and run:
  uv run scripts/cli/update_registry.py

Source: scripts/cli/configs/config_generator.py
"""

'''

        output_file.write_text(header + formatted + "\n")
        print(f"\n✅ Wrote configurations to {output_file}", file=sys.stderr)

        # Format with ruff
        print("🔍 Formatting with ruff...", file=sys.stderr)
        import subprocess

        result = subprocess.run(
            ["ruff", "format", str(output_file)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print("✅ File formatted successfully", file=sys.stderr)
        else:
            print(f"⚠️  Formatting warning: {result.stderr}", file=sys.stderr)


if __name__ == "__main__":
    main()
