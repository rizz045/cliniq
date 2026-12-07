"""Reading a (possibly remote) Ollama server's status from its native API,
and the smoke test's verdict on it. No network: the HTTP layer is faked."""

from __future__ import annotations

import urllib.error
from types import SimpleNamespace

import pytest

from cliniq.llm import ollama
from evals import smoke_llm

TAGS = {
    "models": [
        {"name": "llama3:8b", "digest": "aaa", "details": {"parameter_size": "8.0B", "quantization_level": "Q4_0"}},
        {"name": "qwen3:14b", "digest": "bdbd", "details": {"parameter_size": "14.8B", "quantization_level": "Q4_K_M"}},
    ]
}


def _server(ps_models: list[dict], version: str = "0.30.11"):
    routes = {"/api/version": {"version": version}, "/api/tags": TAGS, "/api/ps": {"models": ps_models}}

    def get(url: str, timeout: float):
        assert url.startswith("http://box:11434/api/"), url
        return routes[url.removeprefix("http://box:11434")]

    return get


def _loaded(ctx: int = 8192, vram: int = 10_321_636_883, size: int = 10_321_636_883):
    return [{"name": "qwen3:14b", "context_length": ctx, "size": size, "size_vram": vram}]


def test_server_root_strips_the_openai_path():
    assert ollama.server_root("http://box:11434/v1/") == "http://box:11434"
    assert ollama.server_root("http://box:11434") == "http://box:11434"


def test_status_reports_build_context_and_vram(monkeypatch):
    monkeypatch.setattr(ollama, "_get", _server(_loaded()))
    info = ollama.status("http://box:11434/v1", "qwen3:14b")
    assert info["pulled"] and info["loaded"] and info["version"] == "0.30.11"
    assert (info["digest"], info["quantization"], info["parameter_size"]) == ("bdbd", "Q4_K_M", "14.8B")
    assert info["context_length"] == 8192 and info["vram_fraction"] == 1.0 and info["size_gb"] == 10.3


def test_status_of_a_model_that_is_pulled_but_not_loaded(monkeypatch):
    monkeypatch.setattr(ollama, "_get", _server([]))
    info = ollama.status("http://box:11434/v1", "qwen3:14b")
    assert info["pulled"] and not info["loaded"] and "context_length" not in info


def test_untagged_names_mean_latest(monkeypatch):
    monkeypatch.setattr(ollama, "_get", _server([]))
    assert not ollama.status("http://box:11434", "qwen3")["pulled"]  # qwen3 == qwen3:latest, not qwen3:14b
    assert ollama._same_model("mistral", "mistral:latest")


def test_provenance_keeps_no_address(monkeypatch):
    monkeypatch.setattr(ollama, "_get", _server(_loaded()))
    saved = ollama.provenance(ollama.status("http://box:11434/v1", "qwen3:14b"))
    assert saved["digest"] == "bdbd" and "box" not in str(saved)


def test_provenance_for_skips_hosted_models_and_survives_an_unreachable_server(monkeypatch):
    def down(url, timeout):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(ollama, "_get", down)
    spec = SimpleNamespace(name="qwen3:14b")
    providers = [
        SimpleNamespace(provider="groq", spec=SimpleNamespace(name="openai/gpt-oss-20b"), base_url="x"),
        SimpleNamespace(provider="ollama", spec=spec, base_url="http://box:11434/v1"),
        SimpleNamespace(provider="ollama", spec=spec, base_url="http://box:11434/v1"),
    ]
    out = ollama.provenance_for(providers)
    assert list(out) == ["qwen3:14b"] and "error" in out["qwen3:14b"]


@pytest.mark.parametrize(
    ("ctx", "vram", "failures", "expect"),
    [
        (8192, 10_321_636_883, 0, "context 8192, 100% of 10.3 GB"),
        (4096, 10_321_636_883, 1, "OLLAMA_CONTEXT_LENGTH=8192"),
        (8192, 9_000_000_000, 0, "WARN"),
    ],
)
def test_smoke_check_fails_a_window_that_would_truncate(monkeypatch, capsys, ctx, vram, failures, expect):
    monkeypatch.setattr(ollama, "_get", _server(_loaded(ctx=ctx, vram=vram)))
    assert smoke_llm.check_ollama("http://box:11434/v1", "qwen3:14b") == failures
    assert expect in capsys.readouterr().out
