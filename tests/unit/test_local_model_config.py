"""Local defaults reuse the model pool without changing explicit model selection."""
import json

import pytest

from agents.llm_agent import config


@pytest.fixture
def pool_file(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "_MODEL_CONFIG_PATH", path)
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return path


def model_pool():
    return {
        "default_model_key": "local",
        "llm_agents_pool": {
            "local": {
                "api_key": "test-key",
                "api_url": "https://local.example/v1",
                "model_name": "test-model",
                "temperature": 0.5,
            },
        },
    }


def settings():
    return config.llm_api_key(), config.llm_base_url(), config.llm_model()


def test_missing_local_file_keeps_public_defaults(pool_file):
    assert settings() == (
        config.DEFAULT_API_KEY, config.DEFAULT_API_BASE_URL, config.DEFAULT_MODEL,
    )


def test_pool_without_default_does_not_choose_a_model_implicitly(pool_file):
    data = model_pool()
    del data["default_model_key"]
    pool_file.write_text(json.dumps(data), encoding="utf-8")
    assert settings() == (
        config.DEFAULT_API_KEY, config.DEFAULT_API_BASE_URL, config.DEFAULT_MODEL,
    )


def test_selected_local_model_and_individual_environment_overrides(pool_file, monkeypatch):
    pool_file.write_text(json.dumps(model_pool()), encoding="utf-8-sig")
    assert settings() == ("test-key", "https://local.example/v1", "test-model")
    monkeypatch.setenv("LLM_API_KEY", "  test-env-key  ")
    assert settings() == ("test-env-key", "https://local.example/v1", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://env.example/v1")
    monkeypatch.setenv("LLM_MODEL", "test-env-model")
    assert settings() == (
        "test-env-key", "https://env.example/v1", "test-env-model",
    )


@pytest.mark.parametrize("contents,message", [
    ("not json", "valid JSON"),
    ("[]", "JSON object"),
    ('{"default_model_key": null}', "nonempty string"),
    ('{"default_model_key": ""}', "nonempty string"),
    ('{"default_model_key": "local", "llm_agents_pool": []}', "requires llm_agents_pool"),
    ('{"default_model_key": "missing", "llm_agents_pool": {}}', "existing model entry"),
])
def test_invalid_local_default_is_an_explicit_error(pool_file, contents, message):
    pool_file.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        config.llm_model()


@pytest.mark.parametrize("field", ["api_key", "api_url", "model_name"])
def test_selected_model_requires_the_existing_pool_fields(pool_file, field):
    data = model_pool()
    del data["llm_agents_pool"]["local"][field]
    pool_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty " + field):
        config.llm_model()


def test_shared_provider_rotates_for_explicit_and_default_models(pool_file):
    from agents.run_suite import load_model

    data = model_pool()
    data["providers"] = {"gateway": {"api_url": "https://gateway.example/v1", "api_key": "first"}}
    pool = data["llm_agents_pool"]
    pool["a"] = {"model_name": "model-a", "provider": "gateway", "reasoning_effort": "low"}
    pool["b"] = {"model_name": "model-b", "provider": "gateway", "is_reasoning": False}
    data["default_model_key"] = "a"
    for key in ("first", "rotated"):
        data["providers"]["gateway"]["api_key"] = key
        pool_file.write_text(json.dumps(data), encoding="utf-8")
        assert settings() == (key, "https://gateway.example/v1", "model-a")
        assert load_model(pool_file, "a")["reasoning_effort"] == "low"
        other = load_model(pool_file, "b")
        assert (other["api_key"], other["api_url"], other["model_name"]) == (
            key, "https://gateway.example/v1", "model-b")
        assert load_model(pool_file, "local") == pool["local"]


@pytest.mark.parametrize("override", [{"api_key": "inline"}, {"api_url": "https://other.example"}])
def test_provider_credentials_cannot_be_mixed_with_inline_settings(override):
    with pytest.raises(ValueError, match="either provider or inline"):
        config.resolve_model_api(model_pool(), {"provider": "gateway", **override})


def test_invalid_provider_does_not_use_a_different_endpoint():
    row = {"provider": "gateway"}
    with pytest.raises(ValueError, match="Unknown model provider"):
        config.resolve_model_api({}, row)
    with pytest.raises(ValueError, match="nonempty api_key"):
        config.resolve_model_api({"providers": {"gateway": {"api_url": "https://gateway.example"}}}, row)


@pytest.mark.parametrize("key,effort,temperature", [
    ("gpt-6.2-sol", "low", 0.0),
    ("gpt-6.3-astra", "low", 0.0),
    ("gpt-6-luna", "none", 0.0),
    ("claude-haiku-5-5", "none", None),
    ("gemini-3.8-flash", "low", None),
])
def test_shared_gateway_payloads(pool_file, key, effort, temperature):
    from pathlib import Path
    from agents.run_suite import load_model
    from agents.react_agent.benchmark_runtime import API_ROLE, _request_handlers, reasoning_options

    example = Path(__file__).resolve().parents[2] / "agents" / "config.example.json"
    data = json.loads(example.read_text(encoding="utf-8"))
    data["providers"]["gateway"]["api_key"] = "test-only"
    pool_file.write_text(json.dumps(data), encoding="utf-8")
    model = load_model(pool_file, key)
    options = reasoning_options(model)
    assert options == {"reasoning_effort": effort, "thinking_requested": effort != "none"}
    build, _ = _request_handlers({**options, "summary_max_tokens": 1600})
    for role in ("main", "compaction"):
        token = API_ROLE.set(role)
        try:
            request = build(model=model["model_name"], messages=[], thinking=options["thinking_requested"],
                            temperature=0.0 if model.get("send_temperature", True) else None)
        finally:
            API_ROLE.reset(token)
        assert request["reasoning_effort"] == effort
        assert "thinking" not in request and "chat_template_kwargs" not in request
        assert ("temperature" in request) == (temperature is not None)
        assert request.get("temperature") == temperature
        assert request.get("max_completion_tokens") == (1600 if role == "compaction" else None)


def test_conflicting_thinking_options_rejected():
    from agents.react_agent.benchmark_runtime import reasoning_options
    with pytest.raises(ValueError, match="conflicts"):
        reasoning_options({"is_reasoning": True, "reasoning_effort": "none"})
