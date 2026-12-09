"""Build the static GitHub Pages demo from the real API's responses.

Runs the FastAPI app in-process on every demo patient, once with the template
narrative and once with the LLM, and saves each response exactly as
/api/assess returned it, plus /health, /api/schema and /api/samples, under
docs/data/. docs/index.html is the app's own UI with static mode switched on,
so it reads those files instead of calling the API. GitHub Pages serves docs/
from main.

Needs the trained artifacts (make pipeline), the NLI model (make models), and
GROQ_API_KEY in .env. An LLM call that falls back to the template is retried,
then fails the build: a template narrative is never published as the LLM's.

Usage: python scripts/build_static_demo.py [--provider groq] [--model openai/gpt-oss-20b]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"
REPO_URL = "https://github.com/rizz045/cliniq"
LLM_ATTEMPTS = 3


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", default="groq")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    # The app reads these at import and at startup.
    os.environ.update(
        {
            "CLINIQ_LLM_PROVIDER": args.provider,
            "CLINIQ_LLM_MODEL": args.model,
            "CLINIQ_ENTAILMENT": "on",
            "CLINIQ_RATE_LIMIT_PER_MIN": "10000",
            "CLINIQ_REVIEW_QUEUE": str(Path(tempfile.mkdtemp()) / "review_queue.jsonl"),
            "HF_HUB_OFFLINE": "1",
        }
    )
    from fastapi.testclient import TestClient

    from cliniq.api.app import STATIC_DIR, app

    data = OUT / "data"
    shutil.rmtree(data, ignore_errors=True)
    with TestClient(app) as client:
        health = client.get("/health").json()
        if not health["llm"]:
            print(f"LLM unavailable: {health['llm_unavailable_reason']}")
            return 1
        if not health["entailment_model"]:
            print("The NLI model is not loaded; run `make models` first.")
            return 1
        write_json(data / "health.json", health)
        write_json(data / "schema.json", client.get("/api/schema").json())
        samples = client.get("/api/samples").json()
        write_json(data / "samples.json", samples)

        for s in samples:
            for narrative in ("template", "llm"):
                request = {"patient": s["patient"], "patient_id": s["encounter_id"], "narrative": narrative}
                for attempt in range(1, LLM_ATTEMPTS + 1):
                    response = client.post("/api/assess", json=request)
                    response.raise_for_status()
                    body = response.json()
                    if narrative == "template" or not body["provider_note"]:
                        break
                    print(
                        f"  {s['encounter_id']}: attempt {attempt} fell back to the template: {body['provider_note']}"
                    )
                else:
                    print(
                        f"{s['encounter_id']}: the LLM kept failing; not publishing a template narrative as the LLM's."
                    )
                    return 1
                write_json(data / "assess" / f"{s['encounter_id']}-{narrative}.json", body)
            print(f"{s['label']}: {body['provider_used']}, grounded={body['grounded']}, retries={body['retry_count']}")

    html = (STATIC_DIR / "index.html").read_text()
    marker = '<script>\n"use strict";'
    if marker not in html:
        print("Could not find the UI's main <script> tag; update build_static_demo.py.")
        return 1
    config = json.dumps({"repo": REPO_URL, "built": datetime.now(UTC).date().isoformat()})
    (OUT / "index.html").write_text(
        html.replace(marker, f"<script>window.CLINIQ_STATIC = {config};</script>\n{marker}", 1)
    )
    (OUT / ".nojekyll").touch()
    print(f"Wrote {OUT.relative_to(ROOT)}/. Preview: python -m http.server -d docs. Publish: push to main.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
