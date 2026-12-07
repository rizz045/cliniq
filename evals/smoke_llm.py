"""Pre-flight check for an eval profile: is the key set, are the configured
models available to it, and does each model accept the request parameters
the evals use (strict JSON schema, reasoning effort)?

One tiny uncached structured call per model; total cost is a fraction of a
cent. Any capability fallback (e.g. json_schema rejected, reasoning_effort
dropped) is printed, since it changes how the eval talks to that model.

For self-hosted Ollama models it also checks, from the server's native API,
that the model was loaded with a large enough context window (the
OpenAI-compatible endpoint cannot set it, and over-long prompts are cut
silently) and whether all of it fits in GPU memory.

Usage:
    python -m evals.smoke_llm [--profile xai]
"""

from __future__ import annotations

import argparse
import sys

from cliniq.llm import ollama
from cliniq.llm.providers import OpenAICompatibleProvider, provider_for_model
from cliniq.llm.runtime import RateLimitStop, ResponseCache, eval_profile, model_spec, provider_settings

# The longest eval prompt (~4K tokens) plus a model's output budget.
MIN_OLLAMA_CONTEXT = 8192

SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}, "word": {"type": "string"}},
    "required": ["ok", "word"],
    "additionalProperties": False,
}


def check_ollama(base_url: str, model: str) -> int:
    """Print the server's view of a just-used model; 1 if it would truncate."""
    try:
        info = ollama.status(base_url, model)
    except OSError as e:
        print(f"  FAIL {model}: could not read the Ollama server's status ({type(e).__name__})")
        return 1
    ctx, vram = info.get("context_length"), info.get("vram_fraction")
    print(
        f"       Ollama {info.get('version')}: {info.get('parameter_size')} {info.get('quantization')}, "
        f"context {ctx}, {f'{vram:.0%}' if vram is not None else '?'} of {info.get('size_gb')} GB in VRAM"
    )
    if not ctx or ctx < MIN_OLLAMA_CONTEXT:
        print(
            f"  FAIL {model}: context window {ctx} < {MIN_OLLAMA_CONTEXT}. Set OLLAMA_CONTEXT_LENGTH="
            f"{MIN_OLLAMA_CONTEXT} on the Ollama server and restart it."
        )
        return 1
    if vram is not None and vram < 1.0:
        print(f"  WARN {model}: part of the model runs on the CPU, so it will be much slower")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile")
    args = parser.parse_args()
    profile = eval_profile(args.profile)
    models = list(dict.fromkeys([*profile["generators"], profile["judge"], profile["relevance_judge"]]))
    print(f"Profile {profile['name']}: {', '.join(models)}\n")

    failures = 0
    listed: dict[str, set[str]] = {}
    total_cost = 0.0
    for model in models:
        spec = model_spec(model)
        try:
            provider = provider_for_model(model, cache=ResponseCache(enabled=False))
        except RuntimeError as e:  # missing key
            print(f"  FAIL {model}: {e}")
            failures += 1
            continue
        if isinstance(provider, OpenAICompatibleProvider) and spec.provider not in listed:
            try:
                listed[spec.provider] = {m.id for m in provider.client.models.list()}
            except Exception as e:  # listing is informational only
                print(f"  note: could not list {spec.provider} models ({type(e).__name__})")
                listed[spec.provider] = set()
        available = listed.get(spec.provider)
        if available and model not in available:
            where = (
                f"not pulled on the Ollama server (run `ollama pull {model}` there)"
                if spec.provider == "ollama"
                else f"not in the models available to this {provider_settings(spec.provider)['api_key_env']}"
            )
            print(f"  FAIL {model}: {where}")
            failures += 1
            continue
        try:
            resp = provider.complete_json(
                'Return {"ok": true, "word": "ready"}.', SCHEMA, system="Return JSON only.", schema_name="smoke"
            )
        except RateLimitStop as e:
            # The key and model work; this model's quota is used up for now
            # (e.g. a free tier's daily tokens after an earlier run).
            print(f"  LIMIT {model}: {e}")
            continue
        except Exception as e:
            print(f"  FAIL {model}: {type(e).__name__}: {str(e)[:200]}")
            failures += 1
            continue
        ok = bool(resp.data and resp.data.get("ok") is True)
        u = resp.usage
        total_cost += u.cost_usd or 0.0
        cost = f"${u.cost_usd:.5f}" if u.cost_usd is not None else "cost n/a"
        print(
            f"  {'OK  ' if ok else 'FAIL'} {model}: {u.latency_s:.2f}s, {u.input_tokens} in / {u.output_tokens} out "
            f"({u.reasoning_tokens} reasoning), {cost}"
        )
        for note in getattr(provider, "fallbacks", []):
            print(f"       fallback: {note}")
        failures += 0 if ok else 1
        if spec.provider == "ollama" and isinstance(provider, OpenAICompatibleProvider):
            failures += check_ollama(provider.base_url, model)
    print(f"\nTotal smoke-test cost: ${total_cost:.5f}")
    if failures:
        print(
            f"{failures} model(s) failed. Fix the key, credits, or model IDs in configs/llm.toml before `make results`."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
