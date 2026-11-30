# Adaptive Edge AI for Autonomous Driving Perception and Vision-Based Hazard Assessment

UCS671 · Edge AI and Robotics: Embedded Vision

**Dyaus Ghangas · Laptop implementation and pilot evaluation**

## Abstract

The system reviews forward-facing driving footage using pretrained YOLOP and YOLOX-Nano ONNX models. A corridor estimator combines lane and drivable-area masks with road-user detections. A temporal state machine produces explainable advisories, and an adaptive scheduler varies how often both models run. A local browser interface supports playback, overlay inspection, event seeking, and export. The evaluation compares the cost and alert quality of the alternative inference and reasoning configurations on the same footage.

## Foundation and original work

YOLOP shares a backbone across vehicle detection, drivable-area segmentation, and lane-marking segmentation. Its released detection head has one vehicle class. YOLOX-Nano contributes person, bicycle, and motorcycle detections. Separate letterbox transforms preserve each export's preprocessing, and both adapters restore outputs to source coordinates. YOLOP's lane and drivable masks decode independently of the number of objects. [YOLOP source and checkpoint](https://github.com/hustvl/YOLOP) · [YOLOX ONNX release](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime)

YOLOP's official fixed-shape ONNX assets fit the selected Windows environment without legacy PyTorch dependencies. YOLOPv2 offers a stronger published BDD100K model with a TorchScript release and older dependency pins. The Jetson Inference repository provides deployment patterns, pretrained detection, and semantic segmentation on Jetson. The selected composition retains its own portable ONNX backend and explicit lane masks. [YOLOPv2](https://github.com/CAIC-AD/YOLOPv2) · [Jetson Inference](https://github.com/dusty-nv/jetson-inference)

The original work covers corridor geometry and validity checks, visual hazard attribution, the advisory state machine, timestamp-based inference scheduling, video-interface integration, and the paired evaluation. Model weights are pretrained and credited.

## Method

1. **Restore and combine perception.** Decode frames in presentation order. Run the models on the frames selected by the cadence policy. Fit left and right markings from six image bands and cross-check the fitted polygon against the lower drivable component. Start the polygon at the first band with plausible width, below the extrapolated vanishing point. Use a reduced-confidence road-only corridor if the lane fit fails.
2. **Score visible overlap.** For each road user, estimate bottom-strip overlap with road-supported corridor pixels. The score is `0.45 × overlap + 0.25 × detection confidence + 0.30 × near-field cue`. The cue comes from normalized box-bottom position. A near-field STOP candidate requires sufficient corridor overlap, a high score, and a valid lane-and-road estimate. Drivable-area-only geometry supports caution.
3. **Stabilize advisories.** Confirm a sustained strong candidate before entering STOP and require multiple fresh clear observations before returning to PROCEED. Lane-boundary approach must persist before it is shown. Reset on a scene cut or expired evidence. All recommendations apply to offline footage review.
4. **Schedule work.** Compare every-frame inference, fixed 100 ms sampling, and adaptive sampling. Adaptive mode uses up to 200 ms between refreshes in a stable clear state and refreshes more frequently for uncertainty, high hazard scores, or scene change. Held frames retain the time of the last fresh inference and cannot count as new evidence.

The report and app distinguish decode-to-decision throughput from video playback. The browser plays a re-encoded local preview at source timing and selects overlays by the corresponding timestamp. The job API publishes completed results and streams the preview with HTTP byte ranges.

## Pilot protocol

The scored pilot uses a JAAD crossing clip, a roadside-pedestrian interval, and a clear KITTI road interval. The two JAAD clips depict the same parking environment, so they provide limited independent scene diversity. Label windows were chosen by inspecting source footage without benchmark outputs. Positive intervals cover a visible road user entering the apparent travel corridor. Remaining ambiguous time is left out of event scoring. The marked YOLOP author sample contributes timing only. A rainy JAAD clip provides a qualitative stress case. [JAAD 2.0](https://github.com/ykotseruba/JAAD/tree/JAAD_2.0) · [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)

Use a fixed model and thread count across paired runs. Exclude model warm-up, browser playback, and video encoding from decode-to-decision timing. Match alert and reference intervals one-to-one by greatest temporal overlap. Use actual source duration for calls per source second. Quality uses the first repetition so deterministic reruns do not inflate the event count. Report medians over clip-run timings. The event measures assess this small manually reviewed pilot. Pixel-level lane or road IoU and dataset-level detector accuracy require distinct ground truth.

The laptop was a Windows system with an Intel Core i5-12500H, 16 logical processors, and 15.69 GiB RAM. The experiment used ONNX Runtime 1.23.2 CPU with four threads per inference session and observed AC power during the run. The RTX 3050 Laptop GPU has 4 GiB VRAM. The project recorded the CPU-only environment and each model and clip hash in the evidence.

## Processing cost

Four clips were run three times under each cadence, after 20 untimed combined-model inferences. The YOLOP-only comparison uses one pass per clip with the same full-rate processing path. This comparison retained the combined-model sessions in the process, so the raw process memory figure for that pass includes those allocations.

| Configuration | Clip runs | Model calls per source second | Median pipeline FPS | Model P50 | Model P95 | Decision P50 | Decision P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOP only, full rate | 4 | 24.91 | 3.91 | 189.3 ms | 258.6 ms | 248.1 ms | 323.8 ms |
| Combined, full rate | 12 | 24.91 | 3.50 | 223.6 ms | 264.8 ms | 280.5 ms | 331.6 ms |
| Combined, fixed interval | 12 | 10.00 | 9.25 | 224.9 ms | 261.8 ms | 12.3 ms | 317.1 ms |
| Combined, adaptive | 12 | 23.47 | 3.75 | 222.1 ms | 264.1 ms | 282.1 ms | 329.5 ms |

Model latency measures fresh inferences. Decision latency includes held-frame processing, which explains the low fixed-cadence median. The combined runs recorded median per-run peak process RSS of about 337–339 MiB. The benchmark exports include per-run timing and CPU core equivalents.

Fixed cadence made **59.9% fewer model calls** and processed footage at **2.64×** the median full-rate throughput. Adaptive saved **5.76%** of calls overall. It saved 13 of 55 calls on the KITTI segment and 18 of 90 on the marked-road segment in each repetition. The policy refreshed on uncertainty throughout both parking-aisle clips. Adaptive matched the full-rate event at the same onset but missed the prespecified 25% call-reduction target, so the app defaults to full-rate temporal inference.

## Alert quality

The pilot contains 12.45 scored seconds and one positive interval. The first-pass event measurements are below. Onset error is relative to the hand-labeled start, so a negative value means the predicted alert was already active when the interval began.

| Method | Matched | False alerts | Missed | Onset error | Unknown time | Changes per clear minute |
|---|---:|---:|---:|---:|---:|---:|
| Box detections with fixed central corridor | 1 | 3 | 0 | −2,550 ms | 0.0% | 0.00 |
| Instantaneous lane-and-road fusion | 1 | 2 | 0 | +219 ms | 63.1% | 101.41 |
| Full cadence with temporal fusion | 1 | 2 | 0 | +219 ms | 79.9% | 39.44 |
| Fixed cadence with temporal fusion | 1 | 0 | 0 | +1,454 ms | 79.9% | 28.17 |
| Adaptive cadence with temporal fusion | 1 | 2 | 0 | +219 ms | 77.5% | 39.44 |

The fixed-corridor alert started before the positive interval and remained active long enough to match it. Instantaneous fusion reduced the false-alert count from three to two. With the same full-rate model outputs, temporal fusion reduced the number of transitions on clear intervals by 61% and kept the matched event. It also spent more time in UNKNOWN while waiting for valid evidence. Fixed sampling removed the two unmatched alerts but reported the crossing about 1.23 seconds later than full cadence. These comparisons show why alert counts, onset, and coverage all matter.

## Additional checks

- **Pedestrian boxes.** Compare every fifteenth freshly inferred frame from the two JAAD clips with JAAD 2.0 boxes. With confidence 0.30 and matching IoU ≥ 0.50, the 27 sampled frames yielded 40 matched boxes, 5 unmatched predictions, and 67 unmatched annotations. Precision was **88.9%** and recall was **37.4%** for this subset. These counts assess detection, independently of the corridor alert labels.
- **Smaller model export.** One full-rate run with the separately published 320×320 YOLOP export reached **10.67 pipeline FPS** and **68.8 ms model P95** on the marked-road sample. The same three-second sample with the 640×640 export had a median **3.43 FPS** and **257.8 ms model P95** over three runs. YOLOX-Nano stayed at 416×416. This check measures the supplied exports on one clip. Model-output parity and quality at the smaller size remain unverified. [Official YOLOP weights](https://github.com/hustvl/YOLOP/tree/main/weights)
- **Wet windshield.** In the 4.5-second JAAD 0022 stress sample, all 135 outputs were UNKNOWN. This shows how the interface communicates inability to establish reliable lane-and-road evidence under poor visibility.

## Validation and limitations

- Real YOLOP smoke inference ran on 24 road-video frames, producing both masks and 247 frame-level vehicle boxes. The combined JAAD smoke run produced both masks and 70 frame-level person boxes across 24 frames. These are per-frame observations.
- Thirteen automated tests cover corridor geometry, timestamp preservation, hazard scoring, hysteresis, stale evidence, cadence changes, event matching, media errors, and application routes.
- A real Chrome run verified preview playback, range streaming, overlay toggles, event seeking, the mobile layout, and the evaluation page. It also verified an invalid upload followed by successful fresh inference on a valid upload.
- The CPU workflow supports offline analysis after model and sample acquisition. A centered, forward-facing camera and visible road boundaries help the corridor estimate. Tight bends, partial lane paint, parking aisles, occlusion, and rain can reduce available visual evidence.
- Model confidence is one input to a heuristic. A bottom-box location and relative lane offset do not provide calibrated distance, time-to-collision, or an actual lane-departure measurement.
- The RTX 3050 driver was detected. All reported measurements use the CPU execution provider. CUDA, Jetson and TensorRT execution and output parity remain unverified.

## Reproducibility

[The README](README.md) documents the locked Windows setup, benchmark execution and verification commands. The [asset manifest](assets/manifest.json) identifies the exact inference inputs and checkpoints. [Third-party notices](THIRD_PARTY_NOTICES.md) list source licences and acquisition commands.

The [evaluation directory](evidence/evaluation) preserves the original timing and quality summaries, pilot labels and all 40 per-trial JSON records. The [four gallery runs](evidence/gallery) preserve the previews and exports used by the interface. [Pedestrian box scoring](evidence/jaad-detection.json) and the [320-pixel timing check](evidence/resolution320.json) record the additional experiments.
