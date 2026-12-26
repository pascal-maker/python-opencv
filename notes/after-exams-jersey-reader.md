# After exams: jersey reader (numbers, names, sponsor)

Parked on 26 Dec 2026, to pick up after the January exams.

**Why:** Emilio asked under the LinkedIn post whether the model can also read the FC Berdi sponsor (Rebin). Back then the footage and annotations weren't good enough. With SAM 3 + a vision LLM it should be doable now.

## Goal
Python pipeline that reads, per tracked player: jersey number, optional surname, and sponsor text/logo from futsal/football video.
Use SAM 3 (or the existing YOLO + ByteTrack tracker) for tracking/segmentation and a **multimodal VLM** for reading. Not a document-OCR model (DeepSeek-OCR etc. is built for documents, not moving shirts).

## Spec
1. **Tracking & ROIs**: accept a video, or SAM 3 / Roboflow tracking output (`track_id`, `frame_idx`, `bbox`, optional masks). Crop `back_jersey` (name + number) and `front_jersey` (chest/sponsor).
2. **Gating before any VLM call**: Laplacian sharpness, crop size, border clipping, occlusion by a player in front, rough front/back orientation. Drop bad crops.
3. **VLM, strict JSON only**: top-K sharpest crops per track (front and back separately), schema:
   `{"view": "front|back|unclear", "jersey_number": str|null, "player_name": str|null, "sponsor_text": str|null, "sponsor_brand_guess": str|null, "confidence": 0-1, "is_legible": bool, "reason_if_unreadable": str|null}`.
   Never guess or autocomplete names/brands; null + `is_legible: false` when blurred, warped or absent (amateur kits).
4. **Temporal consensus**: confidence-weighted voting per track; name and sponsor need agreement across 2+ frames. Output `outputs/tracks.json`, `outputs/summary.csv`, `outputs/debug/<track_id>.jpg` contact sheets.
5. **CLI + tests**: `python -m jersey_reader run --input ... --output ... --dry-run` (gating + mock VLM), unit tests for consensus and gating.

## Reuse from this repo
- `football/football_tracking.py`: YOLOv8 (`yolov8-soccer.pt`) + ByteTrack, SAM2 masks, `ROSTER` dict (number -> name), `ConsecutiveValueTracker` voting idea
- `football/jerseydetection_yolo/runs/jersey_detector/weights/best.pt`: jersey-number box detector (mAP50 0.42, 41 images)
- Roboflow dataset classes already include `logo` and `jerseynumber`
- `models/yolov8n-pose.pt`: shoulders/face keypoints for front vs back
- SAM 3 in Ultralytics: `SAM("sam3.pt").predict(frame, bboxes=...)` (weights need Hugging Face access approval)

## File plan
```
jersey_reader/
  __main__.py, cli.py   CLI (run --input --output --dry-run --vlm --top-k ...)
  detections.py         load SAM 3 / Roboflow JSON, or track video (YOLO + ByteTrack + optional SAM 3 masks + pose)
  rois.py               front/back torso ROIs + orientation (pose keypoints, skin fallback)
  quality.py            gating (sharpness, size, border clip, occlusion, mask fill)
  vlm.py                strict prompt, OpenAI-compatible / Claude / Gemini / mock clients, retry on bad JSON
  schema.py             JSON schema + validation
  consensus.py          confidence-weighted voting, "absent" votes against hallucinated sponsors
  debug.py              contact sheets
  pipeline.py           end-to-end run, tracks.json + summary.csv
  demo.py               synthetic clip so --dry-run works without models
  fcberdi_roster.json   roster from football_tracking.py
tests/                  test_consensus.py, test_gating.py, test_schema.py, test_dry_run.py
```

## Status
A first draft of most `jersey_reader/` modules exists (not yet in this repo, not tested): `jersey_reader_draft.zip` from the Aside session of 26 Dec 2026. Still to do: `cli.py`, roster JSON, tests, a real run on the FC Berdi footage.

## FC Berdi squad 2023-2024 (LZV Cup, 1e Klasse Gent)
Source: https://www.lzvcup.be/history/teams/1202/2023 (team page: https://www.lzvcup.be/teams/detail/1202). Footage for the LinkedIn post was shot during this season. #96 Kyanu Delrue is left out: he did not play in the filmed match.

| # | Player | Matches | Goals |
|---|---|---|---|
| 1 | Sebastien De Brauwere | 18 | 1 |
| 2 | Lennert Verhoie | 2 | 1 |
| 3 | Vincent Reynvoet | 5 | 1 |
| 5 | Mathias Stevens | 4 | 0 |
| 6 | Bernard Vermeeren | 0 | 0 |
| 7 | Sergio Ramos | 13 | 22 |
| 8 | Simon De Geyter | 21 | 4 |
| 9 | Robin Speeckaert | 0 | 0 |
| 10 | Michaël Vermeeren | 21 | 40 |
| 11 | Emilio van der Linden | 11 | 6 |
| 12 | Frank Burssens | 0 | 0 |
| 13 | Matthias Reyntjens | 0 | 0 |
| 14 | Thibault Stevens | 20 | 18 |
| 17 | Dimitri Stevens | 0 | 0 |
| 95 | Nathan Isahakyan | 0 | 0 |
| 95 | Maxim De Braeckeleer | 1 | 0 |
| 97 | Florian Decoster | 0 | 0 |
| 98 | Robben Scheire | 4 | 3 |
| 99 | Florian Goossens | 0 | 0 |

Notes for the reader:
- Use this only as a **roster check after** the VLM reads a number (number -> expected name), never as a hint in the prompt, otherwise the model "reads" names it was told.
- **#95 is shared** by Nathan Isahakyan and Maxim De Braeckeleer, so #95 can't be resolved to one name from the number alone. `ROSTER` in `football_tracking.py` only has Isahakyan.
- Players with 0 matches are unlikely to be in the footage; the regulars in the filmed match were #1, #7, #8, #10, #11, #14.
