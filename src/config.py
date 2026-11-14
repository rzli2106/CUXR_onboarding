"""Central configuration: paths and tunable values.

All paths are built relative to the project root so nothing depends on
where the repo is cloned or which directory the program is launched from.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Directories ---
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# --- Models (OpenCV Zoo) ---
DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# --- Dataset (Labeled Faces in the Wild, offline experiments) ---
LFW_DIR = DATA_DIR / "lfw"          # scikit-learn caches the download here
LFW_MIN_FACES_PER_PERSON = 20
SPLIT_SEED = 42                      # fixed so the enroll/eval split is reproducible
SPLIT_ENROLL_PER_PERSON = 5          # gallery images per known identity
SPLIT_UNKNOWN_FRACTION = 0.2         # share of identities held out as never-enrolled

# --- Persistent state ---
# Checkpoint 0: simple name -> {times_seen, first_seen, last_seen} store.
PEOPLE_STATE_PATH = DATA_DIR / "people_state.json"
