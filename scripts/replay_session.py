"""Replay a recorded session log through the brain's turn logic and print the score.

    uv run python scripts/replay_session.py data/sessions/<file>.jsonl

Uses config/brain.toml and the persona it names (config/persona.yaml), or
config/persona.example.yaml when that gitignored file is absent. Prints the
ReplayReport as JSON on stdout; the persona used goes to stderr. With
--reaction-embed, table lines also go through the embedding mood match
(bge-small, the [motion] prototypes, threshold and margin), as with
`reaction = "embed"` in the app.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # run as a file, scripts/ is on the path and the repo is not
    sys.path.insert(0, str(ROOT))

from familiar_brain.config import load_config  # noqa: E402
from familiar_brain.embeddings import BgeEmbedder  # noqa: E402
from familiar_brain.mood_match import MoodMatcher, load_prototypes  # noqa: E402
from familiar_brain.persona import load_persona  # noqa: E402
from familiar_brain.replay import replay  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session", type=Path, help="a session log, one JSON object per line")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "brain.toml")
    ap.add_argument("--reaction-embed", action="store_true",
                    help="react to table lines with the embedding mood match (loads bge-small)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    persona_path = ROOT / cfg.paths.persona
    if not persona_path.exists():
        persona_path = ROOT / "config" / "persona.example.yaml"
    print(f"persona: {persona_path}", file=sys.stderr)
    with args.session.open(encoding="utf-8") as f:
        lines = [json.loads(raw) for raw in f if raw.strip()]
    reaction_classifier = None
    if args.reaction_embed:
        bge = BgeEmbedder()
        reaction_classifier = MoodMatcher(
            lambda texts: np.asarray(bge.embed(texts)),
            load_prototypes(ROOT / cfg.motion.mood_prototypes),
            threshold=cfg.motion.reaction_threshold, margin=cfg.motion.reaction_margin,
        )
    report = replay(lines, cfg=cfg, persona=load_persona(persona_path),
                    reaction_classifier=reaction_classifier)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
