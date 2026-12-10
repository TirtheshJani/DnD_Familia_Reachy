from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from familiar_brain.gaze import GazeConfig


@dataclass(frozen=True)
class Server:
    host: str
    port: int


@dataclass(frozen=True)
class Upstream:
    base_url: str
    generate_slot: int
    classify_slot: int
    classify_timeout_s: float
    classify_cooldown_s: float = 30.0
    # llama slot for the session summariser and campaign memory (LLMClient.complete).
    # Two requests pinned to one slot corrupt each other, so it must differ from
    # generate_slot and classify_slot, and start_all.sh runs -np 3 to have it. Defaulted
    # so a brain.toml written before it existed still loads.
    summary_slot: int = 2
    # At startup, how long to wait for llama-server to load its model before the LLM warmup
    # and the learner's catch-up give up, and how often to ask its /health meanwhile.
    ready_timeout_s: float = 300.0
    ready_poll_s: float = 2.0
    # How long a request waits for the live slot (generate_slot) while another holds it,
    # before going ahead anyway (familiar_brain/upstream.py Upstream._slot).
    slot_wait_s: float = 3.0


@dataclass(frozen=True)
class Gate:
    follow_up_window_s: float
    # Consecutive follow-up grants allowed before the gate is handed back to the
    # classifier. Defaulted so a brain.toml written before this existed still loads.
    max_follow_ups: int = 3
    # Slot-1 LLM classifier is opt-in; disabled by default to eliminate ReadTimeout stalls.
    llm_classifier: bool = False


@dataclass(frozen=True)
class Paths:
    persona: str
    sessions_dir: str
    # Both defaulted so a brain.toml written before they existed still loads, and both
    # tolerate a missing file: an absent lexicon means no corrections, an absent players
    # file means no names to scrub.
    lexicon: str = "config/lexicon.tsv"
    players: str = "config/players.txt"


@dataclass(frozen=True)
class Knowledge:
    db_path: str
    notes_dir: str
    chunks_per_corpus: int
    max_context_chars: int
    retention_days: int
    embedder: str = "bge"


@dataclass(frozen=True)
class Motion:
    # No two gestures closer than this, whatever their source.
    min_gesture_gap_s: float = 6.0
    # No two reactions to table lines closer than this; also skips the reaction call.
    # Was 15 while every reaction cost a classify call; most now come from the free
    # keyword rules (motion.TABLE_RULES), so a shorter gap costs the GPU nothing.
    reaction_gap_s: float = 10.0
    # Thinking mode ends after this long without an addressed turn.
    mode_timeout_s: float = 300.0
    # Slot-1 LLM reaction classifier is opt-in; disabled by default to eliminate ReadTimeout stalls.
    llm_reaction: bool = False
    # Reactions to table lines: "rules" is the keyword rules alone; "embed" adds the
    # embedding mood match (mood_match.MoodMatcher), which costs no LLM call.
    reaction: str = "rules"
    # A mood wins when its closest example line is over the threshold and beats the
    # next mood's by the margin (cosine similarity, bge-small).
    reaction_threshold: float = 0.62
    reaction_margin: float = 0.04
    mood_prototypes: str = "config/mood_prototypes.yaml"


@dataclass(frozen=True)
class Speakers:
    enabled: bool = False
    backend: str = "auto"
    store_path: str = "data/speakers.json"
    tap_url: str = "http://127.0.0.1:8767"
    threshold: float = 0.72
    min_margin: float = 0.03
    max_age_s: float = 15.0
    onnx_model_path: str = "data/models/speaker.onnx"


@dataclass(frozen=True)
class Behavior:
    humor: int = 75
    honesty: int = 90
    expressiveness: int = 60
    curiosity: int = 50
    bravery: int = 55
    # Default True for backward compatibility with minimal configs/tests; config/brain.toml
    # sets camera_enabled = false so Thursday's table starts with Eyes Closed until consented.
    camera_enabled: bool = True


@dataclass(frozen=True)
class Gaze(GazeConfig):
    """[gaze]: the GazeDirector's timings (familiar_brain/gaze.py GazeConfig, defaults
    there) and whether it runs at all. Off keeps the old policy, tracking always on while
    awake (attention.py). Default off for a brain.toml written before the director, as
    camera_enabled is default on for minimal configs; config/brain.toml sets it true.
    use_sound_direction: glance toward the voice the robot's mic array places
    (robot_link.py), polled in the background every sound_direction_poll_s (each GET
    gives up after sound_direction_timeout_s); a turn uses the last angle heard with
    speech if it is at most sound_direction_max_age_s old. face_check_s: at most this often, on a line not said to
    Rocky, the brain adds a camera call of its own and matches the frame against the
    enrolled faces (faces.py), only while camera_enabled and someone is enrolled;
    face_threshold is the match cosine, face_models_dir where the two models live.
    face_retry_s: the least time between two looks, even while an enrolment waits for
    one; face_enroll_timeout_s: an enrolment nobody has given a frame by then is
    dropped (the companion UI stops asking after 3 minutes)."""
    enabled: bool = False
    use_sound_direction: bool = True
    sound_direction_timeout_s: float = 0.15
    sound_direction_poll_s: float = 0.2
    sound_direction_max_age_s: float = 3.0
    face_check_s: float = 45.0
    face_threshold: float = 0.36
    face_models_dir: str = "data/models"
    face_retry_s: float = 10.0
    face_enroll_timeout_s: float = 180.0


@dataclass(frozen=True)
class BargeIn:
    # Read by scripts/run_s2s.py, not the brain. Once Rocky's reply has started, table talk
    # cancels it only after the reply has spoken this long and the new speech has this much
    # active audio, or when the speech names Rocky. FAMILIAR_BARGE_IN_AFTER_S and
    # FAMILIAR_BARGE_IN_MIN_MS override them for one launch.
    after_s: float = 1.0
    min_ms: float = 700.0


@dataclass(frozen=True)
class Config:
    server: Server
    upstream: Upstream
    gate: Gate
    paths: Paths
    knowledge: Knowledge
    # Optional: load_config passes {} for a missing section, so a brain.toml written
    # before it existed still loads.
    motion: Motion = Motion()
    speakers: Speakers = Speakers()
    behavior: Behavior = Behavior()
    gaze: Gaze = Gaze()
    barge_in: BargeIn = BargeIn()


# Settings for the DoA glances, gone since head tracking became always on (deviation
# P14). A brain.toml written before then still has them, so they are dropped on load
# rather than failing it, and its [robot] section is never read; any other unknown key
# still fails, so a typo is not silent.
RETIRED_MOTION_KEYS = frozenset({"glance_gap_s", "tracking_linger_s"})

REACTION_KINDS = ("rules", "embed")


def load_config(path: Path | str) -> Config:
    raw = tomllib.loads(Path(path).read_text())
    k_raw = dict(raw["knowledge"])
    env_embedder = os.environ.get("FAMILIAR_EMBEDDER", "").strip().lower()
    if env_embedder:
        k_raw["embedder"] = env_embedder
    elif "embedder" in k_raw:
        k_raw["embedder"] = str(k_raw["embedder"]).strip().lower()
    if k_raw.get("embedder", "bge") not in ("bge", "deterministic"):
        raise ValueError(f"knowledge.embedder must be 'bge' or 'deterministic', got {k_raw.get('embedder')!r}")
    speakers_cfg = Speakers(**{"enabled": True, **raw["speakers"]}) if "speakers" in raw else Speakers()
    behavior_cfg = Behavior(**raw["behavior"]) if "behavior" in raw else Behavior()
    motion_cfg = Motion(**{k: v for k, v in raw.get("motion", {}).items() if k not in RETIRED_MOTION_KEYS})
    if motion_cfg.reaction not in REACTION_KINDS:
        raise ValueError(f"motion.reaction must be one of {REACTION_KINDS}, got {motion_cfg.reaction!r}")
    return Config(
        server=Server(**raw["server"]),
        upstream=Upstream(**raw["upstream"]),
        gate=Gate(**raw["gate"]),
        paths=Paths(**raw["paths"]),
        knowledge=Knowledge(**k_raw),
        motion=motion_cfg,
        speakers=speakers_cfg,
        behavior=behavior_cfg,
        gaze=Gaze(**raw.get("gaze", {})),
        barge_in=BargeIn(**raw.get("barge_in", {})),
    )
