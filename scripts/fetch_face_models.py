"""Download the two face models into data/models/ (gitignored), checked by SHA-256.

Both come from the OpenCV model zoo, pinned to one commit:

  face_detection_yunet_2026may.onnx   YuNet face detector, MIT License (Shiqi Yu, 2020).
                                      The dynamic-shape export the zoo README names as the
                                      default for OpenCV 5.x; opencv-python-headless here
                                      is 5.1.
  face_recognition_sface_2021dec.onnx SFace face embedder, Apache License 2.0.

The models run on the laptop only (familiar_brain/faces.py). Nothing about a face is ever
sent anywhere by this script; it only downloads.

    uv run python scripts/fetch_face_models.py               # into data/models/
    uv run python scripts/fetch_face_models.py --dest other/dir
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
BASE = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO_COMMIT}/models"
MODELS = {
    "face_detection_yunet_2026may.onnx": (
        f"{BASE}/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "data" / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (url, sha) in MODELS.items():
        path = dest / name
        if path.exists() and _sha256(path) == sha:
            print(f"have {name}")
            continue
        print(f"fetching {name}")
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if _sha256(tmp) != sha:
            tmp.unlink()
            print(f"checksum mismatch for {name}; not kept", file=sys.stderr)
            ok = False
            continue
        tmp.replace(path)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    return 0 if fetch(ap.parse_args().dest) else 1


if __name__ == "__main__":
    sys.exit(main())
