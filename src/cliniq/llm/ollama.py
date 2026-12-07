"""Status of a (possibly remote) Ollama server, from its native API.

The evals talk to Ollama through its OpenAI-compatible endpoint (``/v1``),
which reports neither the context window the model was loaded with nor how
much of it sits in GPU memory. This module reads both from the native API,
plus the server version and the model's exact digest and quantization, so a
run can (a) refuse to grade prompts the server would silently truncate and
(b) record which build of the model produced its numbers.

Standard library only; every call has a short timeout.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable
from typing import Any


def server_root(base_url: str) -> str:
    """``http://host:11434/v1`` -> ``http://host:11434``."""
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def _get(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - URL from local config
        return json.load(resp)


def _same_model(a: str, b: str) -> bool:
    """Ollama names default to the ``latest`` tag: ``qwen3`` == ``qwen3:latest``."""

    def norm(name: str) -> str:
        return name if ":" in name else f"{name}:latest"

    return norm(a) == norm(b)


def status(base_url: str, model: str, timeout: float = 10.0) -> dict[str, Any]:
    """Server version, whether ``model`` is pulled (with digest, size,
    quantization), and, if it is loaded, its context window and the share of
    it in VRAM. Raises ``OSError`` (``URLError``) if the server is unreachable."""
    root = server_root(base_url)
    out: dict[str, Any] = {"model": model, "version": _get(f"{root}/api/version", timeout).get("version")}
    tags = _get(f"{root}/api/tags", timeout).get("models", [])
    pulled = next((m for m in tags if _same_model(m.get("name", ""), model)), None)
    out["pulled"] = pulled is not None
    if pulled:
        details = pulled.get("details", {})
        out.update(
            digest=pulled.get("digest"),
            parameter_size=details.get("parameter_size"),
            quantization=details.get("quantization_level"),
        )
    loaded = next((m for m in _get(f"{root}/api/ps", timeout).get("models", []) if _same_model(m["name"], model)), None)
    out["loaded"] = loaded is not None
    if loaded:
        size = loaded.get("size") or 0
        out["context_length"] = loaded.get("context_length")
        out["vram_fraction"] = round(loaded.get("size_vram", 0) / size, 3) if size else None
        out["size_gb"] = round(size / 1e9, 1)
    return out


def provenance(info: dict[str, Any]) -> dict[str, Any]:
    """The fields worth saving in a report (no address or hostname)."""
    keys = ("model", "version", "digest", "parameter_size", "quantization", "context_length")
    return {k: info.get(k) for k in keys}


def provenance_for(providers: Iterable[Any]) -> dict[str, dict[str, Any]]:
    """Provenance of every Ollama-served model among ``providers``, read from
    the server at the end of a run (so the context window is the one used)."""
    out: dict[str, dict[str, Any]] = {}
    for p in providers:
        if getattr(p, "provider", None) != "ollama" or p.spec.name in out:
            continue
        try:
            out[p.spec.name] = provenance(status(p.base_url, p.spec.name))
        except OSError as e:
            out[p.spec.name] = {"model": p.spec.name, "error": f"server status unavailable ({type(e).__name__})"}
    return out
