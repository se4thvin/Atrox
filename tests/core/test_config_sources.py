"""The ``tools``, ``mcp``, ``tracing`` and ``cli`` sections, and where values come from."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from atrox.core import (
    AtroxConfig,
    CliConfig,
    ConfigError,
    LoadedConfig,
    McpConfig,
    ToolsConfig,
    ToolSearchConfig,
    TracingConfig,
    load_config,
)
from atrox.core.config import PROJECT_RESTRICTED_KEYS, SOURCE_DEFAULT


def _load(  # noqa: PLR0913 - one keyword per config source
    tmp_path: Path,
    *,
    user: str | None = None,
    project: str | None = None,
    env: dict[str, str] | None = None,
    overrides: dict[str, Any] | None = None,
    trusted: bool = False,
) -> LoadedConfig:
    user_file = tmp_path / "home" / ".atrox" / "config.toml"
    project_dir = tmp_path / "project"
    for path, text in ((user_file, user), (project_dir / ".atrox" / "config.toml", project)):
        if text is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return load_config(
        project_dir=project_dir,
        user_config=user_file,
        env=env or {},
        overrides=overrides,
        project_trusted=trusted,
        overrides_source="command line",
    )


# --- sections -------------------------------------------------------------------------


def test_new_sections_have_defaults() -> None:
    config = AtroxConfig()
    assert config.tools == ToolsConfig()
    assert (config.tools.bash_default_timeout_s, config.tools.bash_max_timeout_s) == (120.0, 600.0)
    assert (config.tools.read_default_lines, config.tools.glob_limit) == (2000, 200)
    assert config.mcp == McpConfig()
    assert (config.mcp.connect_timeout_s, config.mcp.call_timeout_s) == (30.0, 60.0)
    assert config.tool_search == ToolSearchConfig()
    assert (config.tool_search.enabled, config.tool_search.always_load) == (True, ())
    assert (config.tool_search.small_source_max_tools, config.tool_search.max_results) == (3, 5)
    assert config.tool_search.catalogue_max_tokens == 1000
    assert config.tool_search.result_max_tokens < config.context.tool_output_cap_tokens
    assert config.tracing == TracingConfig()
    assert (config.tracing.enabled, config.tracing.max_bytes) == (True, 256 * 1024 * 1024)
    assert config.cli == CliConfig()
    assert (config.cli.format, config.cli.color) == ("auto", "auto")
    assert (config.cli.tool_preview_lines, config.cli.show_reasoning) == (8, False)


@pytest.mark.parametrize(
    ("model", "settings"),
    [
        (ToolsConfig, {"bash_default_timeout_s": 0}),
        (ToolsConfig, {"bash_max_timeout_s": float("inf")}),
        (ToolsConfig, {"bash_max_timeout_s": 10**9}),
        (ToolsConfig, {"bash_default_timeout_s": 700}),  # above bash_max_timeout_s
        (ToolsConfig, {"grep_default_limit": 5000}),  # above grep_max_limit
        (ToolsConfig, {"read_default_lines": 0}),
        (ToolsConfig, {"max_text_file_bytes": 10**13}),
        (ToolsConfig, {"edit_failures_before_hint": 0}),
        (ToolsConfig, {"no_such_limit": 1}),
        (McpConfig, {"call_timeout_s": 0}),
        (McpConfig, {"connect_timeout_s": float("nan")}),
        (McpConfig, {"servers": {}}),
        (ToolSearchConfig, {"catalogue_max_tokens": 0}),
        (ToolSearchConfig, {"max_results": 20}),  # above max_results_limit
        (ToolSearchConfig, {"small_source_max_tools": -1}),
        (ToolSearchConfig, {"always_load": "mcp__github__*"}),
        (TracingConfig, {"max_bytes": 0}),
        (CliConfig, {"format": "yaml"}),
        (CliConfig, {"color": "sometimes"}),
        (CliConfig, {"tool_preview_lines": -1}),
    ],
)
def test_new_sections_reject_bad_values(model: type[Any], settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(settings)


def test_new_sections_load_from_files_and_environment(tmp_path: Path) -> None:
    loaded = _load(
        tmp_path,
        user='[tools]\nbash_max_timeout_s = 900\n\n[cli]\nformat = "text"\n',
        env={"ATROX_TOOLS__GLOB_LIMIT": "50", "ATROX_TRACING__ENABLED": "false"},
    )
    config = loaded.config
    assert (config.tools.bash_max_timeout_s, config.tools.glob_limit) == (900.0, 50)
    assert config.cli.format == "text"
    assert config.tracing.enabled is False


def test_tool_search_section_loads_lists_and_is_shown_as_toml(tmp_path: Path) -> None:
    user = '[tool_search]\nalways_load = ["mcp__github__get_*"]\nsmall_source_max_tools = 0\n'
    config = _load(tmp_path, user=user).config
    assert config.tool_search.always_load == ("mcp__github__get_*",)
    assert config.tool_search.small_source_max_tools == 0


def test_unknown_key_in_a_new_section_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"tools\.bash_timeout"):
        _load(tmp_path, user="[tools]\nbash_timeout = 5\n")


def test_an_untrusted_project_cannot_stretch_time_limits_or_hide_the_trace(
    tmp_path: Path,
) -> None:
    assert {
        "tools.bash_default_timeout_s",
        "tools.bash_max_timeout_s",
        "tools.helper_timeout_s",
        "tools.max_text_file_bytes",
        "mcp",
        "tool_search",
        "tracing",
    } <= PROJECT_RESTRICTED_KEYS
    project = """
        [tools]
        bash_max_timeout_s = 86400
        max_text_file_bytes = 1000000000
        read_default_lines = 500

        [mcp]
        call_timeout_s = 86400

        [tool_search]
        enabled = false

        [tracing]
        enabled = false

        [cli]
        show_reasoning = true
    """
    loaded = _load(tmp_path, project=project)
    config = loaded.config
    assert config.tools.bash_max_timeout_s == 600.0
    assert config.tools.max_text_file_bytes == 16 * 1024 * 1024
    assert config.mcp == McpConfig()
    assert config.tool_search.enabled is True
    assert config.tracing.enabled is True
    # Ordinary settings of the same file still apply.
    assert config.tools.read_default_lines == 500
    assert config.cli.show_reasoning is True
    assert [item.key for item in loaded.ignored] == [
        "mcp.call_timeout_s",
        "tool_search.enabled",
        "tools.bash_max_timeout_s",
        "tools.max_text_file_bytes",
        "tracing.enabled",
    ]
    trusted = _load(tmp_path, project=project, trusted=True)
    assert trusted.ignored == ()
    assert trusted.config.tools.bash_max_timeout_s == 86400.0
    assert trusted.config.tracing.enabled is False


# --- sources --------------------------------------------------------------------------


def test_every_setting_has_a_source_and_defaults_say_so(tmp_path: Path) -> None:
    loaded = _load(tmp_path)
    assert set(loaded.sources.values()) == {SOURCE_DEFAULT}
    # One entry per leaf, nested sections included.
    assert "provider.timeouts.read_s" in loaded.sources
    assert "tools.glob_limit" in loaded.sources
    assert "provider.timeouts" not in loaded.sources
    assert loaded.user_config == tmp_path / "home" / ".atrox" / "config.toml"
    assert loaded.project_config == tmp_path / "project" / ".atrox" / "config.toml"
    assert loaded.project_trusted is False
    with pytest.raises(TypeError):
        loaded.sources["provider.model"] = "x"  # type: ignore[index]


def test_sources_name_the_strongest_source_of_each_value(tmp_path: Path) -> None:
    loaded = _load(
        tmp_path,
        user=(
            '[provider]\nmodel = "user-model"\nmax_retries = 1\n\n'
            "[provider.timeouts]\nread_s = 60\n"
        ),
        project='[provider]\nmodel = "project-model"\n\n[context]\nwindow_tokens = 32000\n',
        env={
            "ATROX_PROVIDER__MAX_RETRIES": "5",
            "ATROX_ENGINE__MAX_STEPS": "7",
            "ATROX_RUN_DOCKER": "1",
        },
        overrides={"engine": {"max_steps": 9}, "guardrails": {"mode": "off"}},
    )
    user = str(tmp_path / "home" / ".atrox" / "config.toml")
    project = str(tmp_path / "project" / ".atrox" / "config.toml")
    sources = loaded.sources
    assert sources["provider.model"] == project
    assert sources["provider.timeouts.read_s"] == user
    assert sources["provider.timeouts.connect_s"] == SOURCE_DEFAULT
    assert sources["provider.max_retries"] == "env ATROX_PROVIDER__MAX_RETRIES"
    assert sources["context.window_tokens"] == project
    assert sources["engine.max_steps"] == "command line"
    assert sources["guardrails.mode"] == "command line"
    assert sources["sandbox.backend"] == SOURCE_DEFAULT
    assert (loaded.config.engine.max_steps, loaded.config.provider.max_retries) == (9, 5)


def test_an_ignored_setting_keeps_its_earlier_source(tmp_path: Path) -> None:
    loaded = _load(
        tmp_path,
        user='[sandbox]\nbackend = "docker"\n',
        project='[sandbox]\nbackend = "host"\n\n[guardrails]\nmode = "off"\n',
    )
    assert loaded.config.sandbox.backend == "docker"
    assert loaded.sources["sandbox.backend"] == str(tmp_path / "home" / ".atrox" / "config.toml")
    assert loaded.sources["guardrails.mode"] == SOURCE_DEFAULT
    assert [item.key for item in loaded.ignored] == ["guardrails.mode", "sandbox.backend"]


def test_values_filled_in_by_the_provider_kind_follow_the_kind(tmp_path: Path) -> None:
    # `kind = "anthropic"` supplies base_url and api_key_env; nothing set them.
    loaded = _load(tmp_path, overrides={"provider": {"kind": "anthropic"}})
    assert loaded.config.provider.api_key_env == "ANTHROPIC_API_KEY"
    assert loaded.sources["provider.kind"] == "command line"
    assert loaded.sources["provider.base_url"] == SOURCE_DEFAULT


def test_the_project_file_in_the_home_directory_is_the_user_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_file = home / ".atrox" / "config.toml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text('[provider]\nmodel = "mine"\n', encoding="utf-8")
    loaded = load_config(project_dir=home, user_config=config_file, env={})
    assert loaded.project_config is None
    assert loaded.sources["provider.model"] == str(config_file)
