"""Who is at the table, from one camera frame, on the laptop only (plan of 2026-12-09, Task 5).

Detection is OpenCV's FaceDetectorYN (YuNet) and the embedding its FaceRecognizerSF
(SFace), both from the OpenCV model zoo; scripts/fetch_face_models.py puts the two files in
data/models/. A face matches an enrolled person when the cosine of their SFace embeddings
reaches threshold (0.36; the zoo's SFace figure is 0.363).

Consent first. Only a person enrolled on purpose is written to the store, as SFace
embeddings, never as a picture, and only from a frame holding their face alone. identify() never writes anything: an unknown face is
returned as name None and then forgotten. forget_all() deletes the store. Whether the
camera may be used at all is the caller's question ([behavior] camera_enabled, app.py).

Without the model files or OpenCV the book is inert: enroll() returns False and
identify() returns [], so a missing download costs the table nothing but the feature.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("familiar.faces")

YUNET_FILE = "face_detection_yunet_2026may.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
MODELS_DIR = Path("data/models")
# Frames wider than this are shrunk before detection; the robot's camera sends far more
# pixels than a face at a table needs, and YuNet's time grows with them.
MAX_WIDTH = 640
DETECT_SCORE = 0.8


@dataclass(frozen=True)
class SeenFace:
    name: str | None  # None: someone, not enrolled
    bearing: str  # "left", "front" or "right", from the face centre in the frame
    score: float  # best cosine against the enrolled people, 0.0 with nobody enrolled


def bearing_from_x(centre_x: float, width: float) -> str:
    if centre_x < width / 3:
        return "left"
    if centre_x > 2 * width / 3:
        return "right"
    return "front"


class FaceBook:
    def __init__(self, store_path: Path, *, threshold: float = 0.36, models_dir: Path = MODELS_DIR):
        self.store_path = Path(store_path)
        self.threshold = threshold
        self.models_dir = Path(models_dir)
        self._lock = threading.Lock()
        self._models: tuple | None = None
        self._people: dict[str, list[list[float]]] = self._load()

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._people)

    def models_present(self) -> bool:
        return all((self.models_dir / f).exists() for f in (YUNET_FILE, SFACE_FILE))

    def enroll(self, name: str, jpeg: bytes) -> bool:
        """Add the one face in the frame to name. False unless exactly one face is there:
        with two or more, the face under the name may be a bystander who never agreed.
        False too when that face already matches someone else enrolled: it is theirs."""
        import numpy as np

        name = name.strip()
        if not name:
            return False
        with self._lock:
            faces = self._embed(jpeg)
            if len(faces) != 1:
                log.info("enrol %s: %d faces in the frame, need exactly one", name, len(faces))
                return False
            _, embedding, _ = faces[0]
            for other, known in self._people.items():
                if other != name and float(np.max(np.asarray(known, dtype=np.float32)
                                                  @ np.asarray(embedding, dtype=np.float32))) >= self.threshold:
                    log.info("enrol %s: the face already matches %s", name, other)
                    return False
            self._people.setdefault(name, []).append(embedding)
            self._save()
        log.info("enrolled a face for %s", name)
        return True

    def identify(self, jpeg: bytes) -> list[SeenFace]:
        import numpy as np

        with self._lock:
            faces = self._embed(jpeg)
            people = {n: np.asarray(v, dtype=np.float32) for n, v in self._people.items()}
        seen: list[SeenFace] = []
        for bearing, embedding, _ in faces:
            best_name, best = None, 0.0
            for name, known in people.items():
                score = float(np.max(known @ np.asarray(embedding, dtype=np.float32)))
                if score > best:
                    best_name, best = name, score
            seen.append(SeenFace(name=best_name if best >= self.threshold else None,
                                 bearing=bearing, score=round(best, 3)))
        return seen

    def forget_all(self) -> None:
        with self._lock:
            self._people = {}
            self.store_path.unlink(missing_ok=True)
        log.info("all enrolled faces forgotten")

    def _load(self) -> dict[str, list[list[float]]]:
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log.warning("face store %s unreadable, starting empty: %s", self.store_path, e)
            return {}
        people = raw.get("people") if isinstance(raw, dict) else None
        return {str(n): v for n, v in people.items()} if isinstance(people, dict) else {}

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"people": self._people}), encoding="utf-8")
        os.replace(tmp, self.store_path)

    def _load_models(self) -> tuple | None:
        if self._models is None and self.models_present():
            try:
                import cv2

                detector = cv2.FaceDetectorYN.create(str(self.models_dir / YUNET_FILE), "", (320, 320),
                                                     DETECT_SCORE, 0.3, 5000)
                recognizer = cv2.FaceRecognizerSF.create(str(self.models_dir / SFACE_FILE), "")
                self._models = (detector, recognizer)
            except Exception as e:  # no OpenCV, or a broken model file
                log.warning("face models failed to load: %s", e)
        return self._models

    def _embed(self, jpeg: bytes) -> list[tuple[str, list[float], float]]:
        """(bearing, unit SFace embedding, face area) for every face in the frame."""
        models = self._load_models()
        if models is None:
            log.warning("face models absent in %s: run scripts/fetch_face_models.py", self.models_dir)
            return []
        import cv2
        import numpy as np

        detector, recognizer = models
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return []
        h, w = image.shape[:2]
        if w > MAX_WIDTH:
            image = cv2.resize(image, (MAX_WIDTH, round(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        detector.setInputSize((w, h))
        _, rows = detector.detect(image)
        out: list[tuple[str, list[float], float]] = []
        for row in [] if rows is None else rows:
            feature = recognizer.feature(recognizer.alignCrop(image, row)).flatten()
            norm = float(np.linalg.norm(feature))
            if norm == 0.0:
                continue
            x, _, fw, fh = (float(v) for v in row[:4])
            out.append((bearing_from_x(x + fw / 2, w), [float(v) for v in feature / norm], fw * fh))
        return out
