# Adaptive Edge Vision

**Road Hazard Assessment · UCS671 Embedded Vision · Dyaus Ghangas**

The project turns forward-facing road video into inspectable hazard advisories using pretrained vision models and temporal rules. Its objectives are to estimate a travel corridor, explain why a road user is flagged, and measure the latency and alert trade-offs of reducing inference frequency.

## System and methodology

PyAV decodes the video in presentation order. ONNX Runtime runs YOLOP for vehicle detection, lane markings and drivable-area segmentation, and YOLOX-Nano for pedestrians, bicycles and motorcycles. The application fits lane boundaries, checks them against the road mask, and scores road users using contact-strip overlap, detection confidence and a near-field image cue. A state machine produces PROCEED, CAUTION, STOP or UNKNOWN. Full, fixed and adaptive cadence control when fresh inference occurs. Flask and a browser canvas synchronize model outputs with video playback.

Original contributions include the corridor estimator, explainable image-space hazard score, temporal confirmation and hysteresis, scene-aware cadence policy, synchronized review interface and paired evaluation. Both models use published pretrained checkpoints.

## Data and models

The repository includes three JAAD 2.0 clips, their official annotation archive, a prepared KITTI front-camera clip, four saved demo runs, and the exact YOLOP 640/320 and YOLOX-Nano ONNX weights. JAAD 0016 and 0017 and a KITTI slice supply the labeled hazard pilot. JAAD 0022 is a qualitative rain example. The upstream YOLOP author video is a timing-only input and an optional fifth example. Its pinned download is required for the full benchmark. [Asset manifest](assets/manifest.json) · [Provenance, licences and recovery](THIRD_PARTY_NOTICES.md)

## Installation and execution

Use Windows x64, 64-bit Python 3.13, `uv`, and an account authorized to clone the private repository.

```powershell
gh repo clone DyausG/adaptive-edge-vision-submission
Set-Location adaptive-edge-vision-submission
uv venv --python 3.13 .venv
uv pip sync --python .venv/Scripts/python.exe requirements-lock.txt
& '.venv/Scripts/python.exe' -B setup_assets.py --verify
.\demo.ps1
```

Open [the local application](http://127.0.0.1:5050). Play a saved example or choose a recorded clip, select a cadence, and click **Analyze clip**. Uploads are limited to 100 MiB and the first 30 seconds are analyzed. Toggle overlays, select a flagged event to seek, and export an event CSV or run JSON. **Evaluation** opens the stored benchmark. Stop the server with Ctrl+C.

## Results

| Cadence | Median pipeline FPS | Model calls per second of footage |
|---|---:|---:|
| Full | 3.50 | 24.91 |
| Fixed | 9.25 | 10.00 |
| Adaptive | 3.75 | 23.47 |

Fixed cadence improved CPU throughput and alerted 1.23 seconds later on the pilot's single labeled crossing. Adaptive cadence saved 5.76% of calls, below the 25% gate, so full cadence remains the default. For 27 sampled JAAD frames at box IoU 0.50, pedestrian precision was 88.9% and recall was 37.4%. [Academic report](REPORT.md) · [Measurement summary](evidence/evaluation/summary.json) · [Per-trial evidence](evidence/evaluation)

## Reproduction

```powershell
$visionPython = '.venv/Scripts/python.exe'
& $visionPython -B setup_assets.py --upstream-sample
& $visionPython -B -m edgevision evaluate --repeats 3 --output runs/evaluation
& $visionPython -B evaluate_jaad.py evidence/gallery/crossing/result.json evidence/gallery/roadside/result.json --output runs/jaad-recheck.json
& $visionPython -B -m unittest discover -s tests -v
node tests/browser.mjs --evaluation --upload
```

The final command requires Node.js 24 and Chrome. Set `VISION_CHROME` if Chrome is installed in a nonstandard location. The evaluator writes fresh results to `runs/`. Each published trial JSON preserves the original frame, event, timing and configuration records. Timing depends on the computer and workload.

## Limitations and references

The pilot has 12.45 scored seconds and one positive interval, and the JAAD clips share a parking environment. The method uses image-space cues, with no calibrated distance or time-to-collision estimate. Missing lane markings, weather and occlusion can yield UNKNOWN. The measured environment is laptop CPU. CUDA, Jetson and TensorRT deployment have not been validated.

- Wu et al., *YOLOP: You Only Look Once for Panoptic Driving Perception*. [Paper](https://arxiv.org/abs/2108.11250)
- Ge et al., *YOLOX: Exceeding YOLO Series in 2021*. [Paper](https://arxiv.org/abs/2107.08430)
- Rasouli, Kotseruba and Tsotsos, *Are They Going to Cross?* [Paper](https://openaccess.thecvf.com/content_ICCV_2017_workshops/papers/w3/Rasouli_Are_They_Going_ICCV_2017_paper.pdf) · [JAAD 2.0](https://github.com/ykotseruba/JAAD/tree/JAAD_2.0)
- Geiger et al., *Vision Meets Robotics: The KITTI Dataset*. [Paper](https://www.cvlibs.net/publications/Geiger2013IJRR.pdf) · [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)
