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
