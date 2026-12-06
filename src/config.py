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

# Minimum confidence to keep a detection. Lower finds more hard faces
# (dim, angled, small) but also more false detections.
DETECTOR_SCORE_THRESHOLD = 0.9
# Non-maximum suppression: overlapping boxes above this IoU are merged
# so one face doesn't get several boxes.
DETECTOR_NMS_THRESHOLD = 0.3
DETECTOR_TOP_K = 5000             # max candidates considered before NMS
# Frames wider than this are shrunk before detection (boxes are scaled back).
# YuNet misses faces larger than ~300 px, i.e. people close to a 720p camera.
# At 640 px wide, a face fills at most ~half the frame before that happens.
# None = always detect at full resolution.
DETECTOR_MAX_INPUT_WIDTH = 640

# --- Recognition (SFace embeddings + cosine similarity) ---
# SFace turns an aligned 112x112 face into a 128-number vector (embedding).
EMBEDDING_DIM = 128
# Two faces are called "the same person" when their cosine similarity is at
# or above this value. It is a similarity score, NOT a probability.
# 0.363 is SFace's published reference value (tuned on LFW pairs by the model
# authors); see experiments/checkpoint3_similarity.py for our own measurement.
RECOGNITION_THRESHOLD = 0.363

# --- Gallery (enrolled people) ---
# embeddings.npz holds every reference embedding plus which person it belongs
# to; people.json maps stable internal IDs (person_001) to display names.
GALLERY_EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"
GALLERY_PEOPLE_PATH = DATA_DIR / "people.json"

# --- Enrollment ---
# Several reference images per person (all kept, not averaged): one photo is
# fragile under pose, lighting and camera changes.
ENROLL_MIN_IMAGES = 5
ENROLL_MAX_IMAGES = 10
ENROLL_WEBCAM_IMAGES = 8          # how many frames the webcam flow captures
ENROLL_CAPTURE_INTERVAL_S = 0.6   # gap between captures, so frames differ
# After the user confirms the next pose (SPACE), wait this long before
# capturing so they have time to turn their head.
ENROLL_POSE_SETTLE_S = 1.0
# Faces smaller than this (box width, px) are too low-detail to enroll from.
ENROLL_MIN_FACE_PX = 80
# After capture, an image is dropped if its median similarity to the person's
# other images is below this (blurry frame, or someone else's photo).
ENROLL_CONSISTENCY_MIN = RECOGNITION_THRESHOLD

# --- Dataset (Labeled Faces in the Wild, offline experiments) ---
LFW_DIR = DATA_DIR / "lfw"          # scikit-learn caches the download here
# Original 250x250 photos (scikit-learn's arrays are cropped + shrunk copies).
LFW_RAW_DIR = LFW_DIR / "lfw_home" / "lfw_funneled"
LFW_MIN_FACES_PER_PERSON = 20
SPLIT_SEED = 42                      # fixed so the enroll/eval split is reproducible
SPLIT_ENROLL_PER_PERSON = 5          # gallery images per known identity
SPLIT_UNKNOWN_FRACTION = 0.2         # share of identities held out as never-enrolled

# --- Persistent state ---
# Checkpoint 0: simple name -> {times_seen, first_seen, last_seen} store.
PEOPLE_STATE_PATH = DATA_DIR / "people_state.json"

# --- Encounter memory (Checkpoint 5) ---
# Per-person encounter records, keyed by person ID (person_001).
MEMORY_PATH = DATA_DIR / "memory.json"
# A person not recognized for this long is "gone": the next sighting is a new
# encounter. Shorter gaps (turning away, briefly blocked, wearer looks away)
# stay part of the same encounter.
ABSENCE_GAP_SECONDS = 10
# A NEW encounter only starts after the person is recognized in this many
# frames within ENCOUNTER_CONFIRM_WINDOW_S. Filters out one-frame
# misrecognitions (a stranger briefly scoring above threshold).
ENCOUNTER_CONFIRM_FRAMES = 3
ENCOUNTER_CONFIRM_WINDOW_S = 1.0
# Keep the start/end of only the most recent encounters (count is kept in full).
ENCOUNTER_HISTORY_MAX = 50
# While someone is in view, write memory.json at most this often (it is also
# saved immediately when an encounter starts or ends, and on exit).
MEMORY_SAVE_INTERVAL_S = 5.0
