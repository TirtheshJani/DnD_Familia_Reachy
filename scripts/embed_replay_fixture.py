"""Store bge-small vectors for the replay sample, so the liveliness test needs no model.

    python scripts/embed_replay_fixture.py

Embeds every distinct line of tests/fixtures/session_20261126_sample.jsonl and every
example line of config/mood_prototypes.yaml with the model the app uses (BgeEmbedder,
bge-small-en-v1.5 on the CPU) and writes them to
tests/fixtures/session_20261126_sample_bge.npz (`texts`, and `vectors` as float16).
tests/test_replay.py replays the sample through the real MoodMatcher with these vectors,
deterministic and in well under a second. Rerun after editing the prototypes; the test
fails naming the first line it has no vector for.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # run as a file, scripts/ is on the path and the repo is not
    sys.path.insert(0, str(ROOT))

from familiar_brain.mood_match import load_prototypes  # noqa: E402

SAMPLE = ROOT / "tests" / "fixtures" / "session_20261126_sample.jsonl"
PROTOTYPES = ROOT / "config" / "mood_prototypes.yaml"
OUT = ROOT / "tests" / "fixtures" / "session_20261126_sample_bge.npz"


def collect_texts(sample: Path, prototypes: Path) -> list[str]:
    """Every distinct sample line and prototype line, sorted."""
    lines = sample.read_text(encoding="utf-8").splitlines()
    texts = {str(json.loads(raw)["text"]) for raw in lines if raw.strip()}
    texts.update(line for examples in load_prototypes(prototypes).values() for line in examples)
    return sorted(texts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    from familiar_brain.embeddings import BgeEmbedder

    texts = collect_texts(SAMPLE, PROTOTYPES)
    vectors = np.asarray(BgeEmbedder().embed(texts), dtype=np.float16)
    np.savez_compressed(args.out, texts=np.array(texts), vectors=vectors)
    print(f"{len(texts)} lines -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
