"""One-time setup: download every pinned model and record its exact revision.

Run this once with network access. Afterwards the whole application runs with
`HF_HUB_OFFLINE=1`.

    python scripts/download_models.py

Writes `models.lock.json` at the repo root with the resolved commit SHA for each
model, which is what the README and the submission form should quote.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huggingface_hub import model_info, snapshot_download  # noqa: E402

from orbitdesk_agent.config import REPO_ROOT, all_model_pins  # noqa: E402


def main() -> int:
    lock: dict[str, dict[str, object]] = {}
    for pin in all_model_pins():
        print(f"→ {pin.repo_id}")
        started = time.perf_counter()
        try:
            info = model_info(pin.repo_id)
            resolved = info.sha
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"  ! could not resolve revision: {exc}")
            resolved = pin.revision

        snapshot_download(
            repo_id=pin.repo_id,
            revision=resolved,
            ignore_patterns=["*.onnx", "*.msgpack", "*.h5", "*openvino*", "*.tflite"],
        )
        elapsed = time.perf_counter() - started
        matches = resolved == pin.revision
        print(f"  revision {resolved}  ({elapsed:.1f}s)" + ("" if matches else "  [config pin differs]"))
        lock[pin.repo_id] = {
            "revision": resolved,
            "configured_revision": pin.revision,
            "matches_config": matches,
            "note": pin.note,
            "download_seconds": round(elapsed, 2),
        }

    out = REPO_ROOT / "models.lock.json"
    out.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out}")

    drift = [k for k, v in lock.items() if not v["matches_config"]]
    if drift:
        print("\nUpdate config.py revisions for:")
        for repo in drift:
            print(f"  {repo} -> {lock[repo]['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
