# Facial Recognition Onboarding (CUXR)

Live face detection + recognition with persistent encounter memory, built on
OpenCV's YuNet (detection) and SFace (recognition) models, targeting a laptop
webcam first and the RayNeo X3 Pro glasses second.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Models

Download from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) into `models/`:

```bash
B=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
curl -L -o models/face_detection_yunet_2023mar.onnx  $B/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -L -o models/face_recognition_sface_2021dec.onnx $B/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

Note: cloning the opencv_zoo repo without Git LFS gives ~130-byte pointer files,
not real models. The real files are ~227 KB (YuNet) and ~37 MB (SFace).

## Run

All commands run from the project root.

```bash
# Tests
python -m pytest

# Checkpoint 0: state persists across runs
python -m experiments.checkpoint0_state Alice
python -m experiments.checkpoint0_state Alice Bob   # Alice's times_seen keeps growing

# Checkpoint 1: download LFW into data/lfw/, build the seeded split
python -m experiments.checkpoint1_dataset

# Live webcam: face boxes + landmarks, FPS, detection time (press q to quit)
python -m src.main
python -m src.main --source path/to/video.mp4      # replay a recording instead
python -m src.main --score-threshold 0.6           # looser detector

# Checkpoint 2: detection robustness on LFW (darkness / rotation / size)
python -m experiments.checkpoint2_detection
# Checkpoint 2: box stability on the webcam (10 s) or a recording
python -m experiments.checkpoint2_detection --source 0

# Checkpoint 3: same- vs different-person cosine scores on LFW enrollment photos
# -> experiments/similarity_scores.csv and .png, plus a FAR/FRR threshold table
python -m experiments.checkpoint3_similarity
python -m experiments.checkpoint3_similarity --people 10 --per-person 3
```

### Enrollment and live recognition (Checkpoint 4)

```bash
# Enroll from the webcam: 3 poses (straight, left, right); press SPACE before each (q cancels)
python -m src.enroll --name "Richard Li"
# ...or from a folder of photos (JPEG/PNG, you as the only face; export HEIC to JPEG)
python -m src.enroll --name "Richard Li" --images data/enroll_photos
python -m src.enroll --name "Richard Li" --add       # more images (e.g. new lighting)
python -m src.enroll --name "Richard Li" --replace   # start over
python -m src.enroll --list
python -m src.enroll --remove person_001

# Live recognition: name + match score, or Unknown
python -m src.main
python -m src.main --threshold 0.5

# Offline FAR/FRR test on held-out LFW images
# -> experiments/recognition_eval.csv and .png
python -m experiments.checkpoint4_recognition_eval
```

### Encounter memory (Checkpoint 5)

`python -m src.main` also keeps an encounter history per person in
`data/memory.json` (gitignored) and shows "encounters: N" and "last seen ..."
under each recognized face. Encounter starts/ends are printed in the terminal.

- One encounter = one continuous visit. Gaps shorter than
  `ABSENCE_GAP_SECONDS` (10 s) don't start a new one.
- A sighting only counts after 3 frames within 1 s, so a single
  misrecognized frame can't start or extend an encounter.
- "Last seen" is the end of the previous encounter, not the current frame.
- `python -m src.enroll --remove ID` also deletes that person's history.

```bash
# Replay the spec's encounter scenarios (continuous, brief loss, leave and
# return, ...) through the debouncer and compare with the expected counts
python -m experiments.checkpoint5_scenarios
```

Only embeddings are stored (`data/embeddings.npz`, `data/people.json`), never
photos or frames. Both files, and `data/enroll_photos/`, are gitignored:
face embeddings are biometric data.

The recognition threshold is `RECOGNITION_THRESHOLD` in `src/config.py`.
It is a cosine-similarity cutoff, not a probability.

**macOS SSL error when downloading LFW** (`CERTIFICATE_VERIFY_FAILED`): the
python.org installer doesn't install root certificates. Either run
`/Applications/Python 3.x/Install Certificates.command` once, or:

```bash
pip install certifi
SSL_CERT_FILE=$(python -m certifi) python -m experiments.checkpoint1_dataset
```

**Webcam won't open on macOS:** allow camera access for your terminal / VS Code
in System Settings → Privacy & Security → Camera.

## Layout

- `src/` — application modules (`config.py`, `memory.py`, ...)
- `tests/` — unit tests
- `experiments/` — offline experiments and evaluation scripts
- `models/` — ONNX weights (not committed)
- `data/` — datasets and runtime state (not committed)
