# python-opencv — Football Tracking & Computer Vision

Computer vision experiments with OpenCV, YOLOv8, SAM2 and EasyOCR.
The main project is player tracking on FC Berdi indoor-soccer footage: detection, tracking, team assignment, jersey numbers and roster lookup.

## Repo layout

```
football/                 main project (FC Berdi)
  football_tracking.py      YOLOv8 + ByteTrack + SAM2 masks + team colours + jersey OCR + roster
  train_jersey_detector.py  converts the Roboflow COCO export to YOLO and trains the jersey-number detector
  jerseydetection/          Roboflow COCO export (classes: people, ball, jerseynumber, logo)
  jerseydetection_yolo/     converted dataset + trained detector (runs/jersey_detector/weights/best.pt)
models/                   YOLO weights (yolov8-soccer.pt is the main player/ball/referee detector)
experiments/              other, older CV experiments (pose, region counting, segmentation, RF-DETR, finger counter, ...)
archive/football-attempts/  first FC Berdi attempts (hard-coded paths, kept for history)
notes/                    plans, e.g. the after-exams jersey/sponsor reader
```

Reference: Roboflow's [basketball AI notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb) (team classification + jersey numbers), which the tracking pipeline is based on.

## Football tracking (`football/football_tracking.py`)

- **Player & ball detection**: `models/yolov8-soccer.pt` (classes: ball, goalkeeper, referee, soccer-player)
- **Tracking**: ByteTrack via Ultralytics
- **Segmentation masks**: SAM2 per player
- **Team classification**: colour clustering with the `sports` library
- **Jersey numbers**: jersey-number detector trained on FC Berdi frames + EasyOCR
- **Roster lookup**: maps jersey numbers to player names (`ROSTER` in the script)

### Setup

```bash
pip install ultralytics supervision easyocr sports
pip install torch==2.4.0 torchvision==0.19.0
git clone https://github.com/facebookresearch/sam2 /path/to/segment-anything-model-2
```

Set `SAM2_CHECKPOINT`, `VIDEO_PATH` and `OUTPUT_PATH` at the top of the script (they point to local files), then run from the repo root:

```bash
python football/football_tracking.py
```

Model paths are resolved relative to the script, so it works from any working directory.

## Jersey-number detector (`football/train_jersey_detector.py`)

Trains YOLOv8n on the `jerseynumber` class from the Roboflow export in `football/jerseydetection/`.

```bash
python football/train_jersey_detector.py
```

Best weights: `football/jerseydetection_yolo/runs/jersey_detector/weights/best.pt` (mAP50 0.42 on 41 images; more annotated frames will help).

## Experiments (`experiments/`)

| Script | What it does |
|---|---|
| `regiondetection.py` | count objects crossing user-defined regions |
| `segmentit.py` | instance segmentation + tracking on video |
| `boxingvideo.py` | pose estimation on boxing footage |
| `Ghentdriving.py` (+ `sort.py`) | detection + SORT tracking on driving footage |
| `seppe.py` | OpenCV DNN pose estimation |
| `motion-dection-security-camera.py` | Faster R-CNN detection on video |
| `rfdetr/` | RF-DETR inference on webcam, image and video |
| `finger-counter-hand-tracking/` | MediaPipe hand tracking and finger counter |
| `media/` | sample videos (Git LFS) |

Standard YOLO weights in `models/` (yolov8n, yolov8s, pose, seg) are downloaded automatically by Ultralytics if missing.

## Environment notes

- Python 3.10, PyTorch 2.4.0, Apple M2 Max (MPS)
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set in the tracking script for SAM2
