"use strict";

const byId = (id) => document.getElementById(id);
const video = byId("video");
const canvas = byId("overlay");
const context = canvas.getContext("2d");
const modeNames = {
  full: "Full rate", fixed: "Fixed interval", adaptive: "Adaptive", yolop_only: "YOLOP only",
  box: "Fixed corridor", instant: "Lane and road fusion",
};
const corridorNames = {lanes: "Lane and road", road: "Road estimate only", unavailable: "Unavailable"};
const cadenceDescriptions = {
  full: "Fresh inference on every frame.",
  fixed: "Refresh at intervals of at least 100 ms.",
  adaptive: "Refresh sooner for motion, hazards, or uncertainty.",
};
let selectedExamples = [];
let selectedId = null;
let selectedFile = null;
let current = null;
let showOverlay = true;
let busy = false;
let requestVersion = 0;
let renderedTime = 0;

async function get(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const message = await response.json().catch(() => ({}));
    throw new Error(message.error || `The request failed (${response.status}).`);
  }
  return response.json();
}

function text(id, value) {
  byId(id).textContent = value;
}

function status(message, kind = "") {
  text("job-status", message);
  byId("job-status").dataset.kind = kind;
}

function clock(time, digits = 1) {
  const rounded = Number(time.toFixed(digits));
  const minutes = Math.floor(rounded / 60);
  return `${String(minutes).padStart(2, "0")}:${(rounded % 60).toFixed(digits).padStart(3 + digits, "0")}`;
}

function seek(time) {
  if (!current || !Number.isFinite(video.duration)) return;
  video.pause();
  video.currentTime = Math.max(0, Math.min(time, video.duration, current.duration));
}

function frameAt(time) {
  let start = 0;
  let end = current.frames.length - 1;
  while (start < end) {
    const midpoint = Math.ceil((start + end) / 2);
    if (current.frames[midpoint].t <= time + 0.001) start = midpoint;
    else end = midpoint - 1;
  }
  return current.frames[start];
}

function drawPaths(paths, fill, stroke) {
  context.beginPath();
  for (const path of paths) {
    path.forEach(([x, y], index) => {
      if (index === 0) context.moveTo(x * canvas.width, y * canvas.height);
      else context.lineTo(x * canvas.width, y * canvas.height);
    });
    context.closePath();
  }
  if (fill) {
    context.fillStyle = fill;
    context.fill("evenodd");
  }
  if (stroke) {
    context.strokeStyle = stroke;
    context.stroke();
  }
}

function drawDetections(detections, hazard) {
  const displayUnit = Math.max(1, canvas.width / 640);
  context.font = `600 ${10 * displayUnit}px Segoe UI, sans-serif`;
  context.textBaseline = "middle";
  for (const item of detections) {
    const [x1, y1, x2, y2] = item.box;
    const highlighted = hazard && item.box.every((coordinate, index) => coordinate === hazard[index]);
    const color = highlighted ? "#ffcc7c" : (item.label === "vehicle" ? "#79caff" : "#e3d6ff");
    const x = x1 * canvas.width;
    const y = y1 * canvas.height;
    context.strokeStyle = color;
    context.lineWidth = (highlighted ? 1.65 : 1) * displayUnit;
    context.strokeRect(x, y, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height);
    if ((x2 - x1) * canvas.width < 28 * displayUnit && !highlighted) continue;
    const tag = `${item.label}  ${Math.round(item.score * 100)}%`;
    const tagWidth = context.measureText(tag).width + 8 * displayUnit;
    const tagHeight = 14 * displayUnit;
    const tagTop = Math.max(0, y - tagHeight);
    context.fillStyle = highlighted ? "#472d15" : "#0c1b2b";
    context.fillRect(x, tagTop, tagWidth, tagHeight);
    context.fillStyle = color;
    context.fillText(tag, x + 4 * displayUnit, tagTop + tagHeight * 0.53);
  }
}

function render(time) {
  if (!current || !Number.isFinite(time)) return;
  renderedTime = time;
  const row = frameAt(time);
  context.clearRect(0, 0, canvas.width, canvas.height);
  const layers = current.overlays[String(row.overlay)];
  if (showOverlay && layers) {
    context.lineWidth = Math.max(1, canvas.width / 550);
    if (byId("show-road").checked) drawPaths(layers.road, "rgba(30, 205, 168, 0.22)", null);
    if (byId("show-lanes").checked) {
      drawPaths(layers.lanes, "rgba(255, 196, 92, 0.55)", null);
      if (layers.corridor.length) {
        context.setLineDash([canvas.width / 95, canvas.width / 135]);
        drawPaths([layers.corridor], null, row.corridor === "lanes" ? "#79edde" : "#f5c87d");
        context.setLineDash([]);
      }
    }
    if (byId("show-objects").checked) drawDetections(layers.detections, row.hazard_box);
  }
  byId("state").dataset.state = row.advisory;
  byId("state").querySelector("strong").textContent = row.advisory;
  text("reason", row.reason);
  text("corridor", corridorNames[row.corridor] || "Unavailable");
  text("alignment", row.lane_approach ? "Boundary approach" :
    (row.lane_offset === null ? "Uncertain" : (Math.abs(row.lane_offset) > 1 ? "Outside inferred lane" : "Within inferred lane")));
  text("freshness", row.fresh ? "Fresh inference" : (row.age_ms === null ? "Unavailable" : `Held · ${row.age_ms.toFixed(0)} ms`));
  byId("score").hidden = !row.label;
  if (row.label) {
    text("candidate", `${row.label} · ${row.score.toFixed(2)}`);
    byId("score-meter").value = row.score;
    text("score-parts", `Overlap ${row.overlap.toFixed(2)} · Confidence ${row.confidence.toFixed(2)} · Near-field ${row.near.toFixed(2)}`);
  }
  text("timecode", `${clock(time)} / ${clock(current.duration)}`);
  byId("scrub").value = time;
  byId("progress-line").style.left = `${Math.max(0, Math.min(100, time / current.duration * 100))}%`;
}

function displayEvents(events, duration) {
  byId("events").replaceChildren();
  byId("timeline").querySelectorAll("button").forEach((marker) => marker.remove());
  text("event-count", events.length);
  byId("events-empty").hidden = Boolean(events.length);
  text("events-empty", "No caution or stop advisories in this run.");
  for (const event of events) {
    const description = `${clock(event.start, 2)}–${clock(event.end, 2)} · ${event.state}`;
    const entry = document.createElement("li");
    const button = document.createElement("button");
    const title = document.createElement("span");
    const reason = document.createElement("span");
    title.textContent = description;
    reason.textContent = event.reason;
    button.dataset.state = event.state;
    button.append(title, reason);
    button.addEventListener("click", () => seek(event.start));
    entry.append(button);
    byId("events").append(entry);
    const marker = document.createElement("button");
    marker.dataset.state = event.state;
    marker.style.left = `${event.start / duration * 100}%`;
    marker.style.width = `${Math.max(0.7, (event.end - event.start) / duration * 100)}%`;
    marker.setAttribute("aria-label", description);
    marker.title = description;
    marker.addEventListener("click", (click) => { click.stopPropagation(); seek(event.start); });
    byId("timeline").append(marker);
  }
}

function playbackControls() {
  const ready = Boolean(current && video.readyState >= HTMLMediaElement.HAVE_METADATA && !video.error);
  for (const id of ["play", "restart", "scrub", "speed"]) byId(id).disabled = !ready;
  byId("expand").disabled = !ready;
  text("play", video.paused || video.ended ? "Play" : "Pause");
}

function clearRun(title, prompt) {
  current = null;
  renderedTime = 0;
  video.pause();
  video.removeAttribute("src");
  video.load();
  context.clearRect(0, 0, canvas.width, canvas.height);
  byId("stage").style.removeProperty("aspect-ratio");
  byId("placeholder").hidden = false;
  text("placeholder-text", prompt);
  text("footage-title", title);
  text("footage-context", "");
  byId("state").dataset.state = "UNKNOWN";
  byId("state").querySelector("strong").textContent = "—";
  text("reason", "Awaiting analysis.");
  for (const id of ["corridor", "alignment", "freshness", "run-fps", "run-p95", "run-calls", "run-mode"]) text(id, "—");
  byId("score").hidden = true;
  byId("exports").hidden = true;
  displayEvents([], 1);
  text("events-empty", "Events appear after analysis.");
  text("timecode", "00:00.0 / 00:00.0");
  byId("progress-line").style.left = "0";
  byId("scrub").value = 0;
  playbackControls();
}

async function loadRun(files, title, detail, version) {
  const result = await get(files["result.json"]);
  if (requestVersion !== version) return;
  video.pause();
  current = result;
  text("footage-title", title || result.display_name || result.source);
  text("footage-context", `${detail ? detail + " · " : ""}${result.duration.toFixed(1)} s · ${result.source_fps.toFixed(1)} source FPS`);
  video.src = files["preview.mp4"];
  video.load();
  video.playbackRate = Number(byId("speed").value);
  byId("scrub").max = result.duration;
  byId("placeholder").hidden = true;
  displayEvents(result.events, result.duration);
  text("run-fps", result.metrics.pipeline_fps.toFixed(1));
  text("run-p95", `${result.metrics.model_ms.p95.toFixed(0)} ms`);
  text("run-calls", `${result.metrics.calls} / ${result.metrics.frames}`);
  text("run-mode", modeNames[result.mode]);
  byId("events-download").href = files["events.csv"];
  byId("json-download").href = files["result.json"];
  byId("exports").hidden = false;
  render(0);
}

function selectedExample() {
  return selectedExamples.find((item) => item.id === selectedId);
}

function chosenCadence() {
  return document.querySelector("input[name=cadence]:checked").value;
}

function cadenceHelp() {
  text("cadence-help", cadenceDescriptions[chosenCadence()]);
}

function synchronizeControls() {
  byId("analyze").disabled = busy || (!selectedExample() && !selectedFile);
  byId("pick-upload").disabled = busy;
  for (const button of byId("examples").querySelectorAll("button")) {
    button.disabled = busy;
    button.setAttribute("aria-pressed", String(button.dataset.example === selectedId));
  }
  for (const option of byId("mode").querySelectorAll("input")) option.disabled = busy;
  byId("pick-upload").setAttribute("aria-pressed", String(Boolean(selectedFile)));
  byId("source-file").hidden = !selectedFile;
  text("source-file", selectedFile?.name || "");
}

async function pickExample(id) {
  selectedId = id;
  selectedFile = null;
  byId("upload").value = "";
  synchronizeControls();
  const example = selectedExample();
  const version = ++requestVersion;
  if (!example) return;
  clearRun(example.title, example.saved ? "Loading saved review…" : "Run analysis to review this clip.");
  if (!example.saved) {
    status(`Ready to analyze ${example.title}.`);
    return;
  }
  try {
    status("Loading saved review…", "busy");
    await loadRun(example.saved, example.title, example.detail, version);
    if (requestVersion === version) status("Saved inference run · analyze to recompute");
  } catch (error) {
    if (requestVersion === version) {
      text("placeholder-text", "Saved review could not load. Run analysis to retry.");
      status(error.message, "error");
    }
  }
}

async function submit() {
  if (busy) return;
  const example = selectedExample();
  if (!example && !selectedFile) return;
  const version = ++requestVersion;
  const form = new FormData();
  form.set("mode", chosenCadence());
  if (selectedFile) form.set("video", selectedFile);
  else form.set("example", example.id);
  busy = true;
  synchronizeControls();
  clearRun(selectedFile?.name || example.title, "Processing footage…");
  status("Starting local analysis…", "busy");
  try {
    const job = await get("/api/jobs", {method: "POST", body: form});
    while (true) {
      const entry = await get(job.status_url);
      if (entry.status === "failed") throw new Error(entry.error);
      if (entry.status === "complete") {
        await loadRun(entry.files, entry.display_name, selectedFile ? "Local upload" : example.detail, version);
        status("Analysis complete");
        break;
      }
      status(entry.frames ? `Analyzed ${entry.frames} frames · ${entry.video_time.toFixed(1)} s of footage` : entry.stage, "busy");
      await new Promise((resolve) => setTimeout(resolve, 850));
    }
  } catch (error) {
    text("placeholder-text", "Analysis failed. Choose a video or retry.");
    status(error.message, "error");
  } finally {
    busy = false;
    synchronizeControls();
  }
}

function cells(parent, values) {
  const row = document.createElement("tr");
  for (const value of values) {
    const cell = document.createElement("td");
    cell.textContent = value ?? "—";
    row.append(cell);
  }
  parent.append(row);
}

function milliseconds(value) {
  return value === null ? "—" : `${value.toFixed(0)} ms`;
}

async function evaluation() {
  text("evaluation-status", "Loading completed measurements…");
  try {
    const report = await get("/api/evaluation/summary.json");
    const gate = report.adaptive_gate;
    const recommendation = document.createElement("strong");
    recommendation.textContent = `${modeNames[gate.recommended_mode]} selected for the demo. `;
    byId("gate").replaceChildren(recommendation, document.createTextNode(
      `Adaptive used ${gate.call_reduction_pct.toFixed(1)}% fewer model calls and paired ${gate.paired_events} full-rate events.`
    ));
    text("evaluation-method", `${report.backend.toUpperCase()} · ${report.model_size}px YOLOP · ${report.threads} inference threads · ${report.repeats} paired repeat${report.repeats === 1 ? "" : "s"}`);
    byId("timing-rows").replaceChildren();
    byId("quality-rows").replaceChildren();
    byId("evaluation-clips").replaceChildren();
    for (const [key, timing] of Object.entries(report.timing)) {
      cells(byId("timing-rows"), [modeNames[key], timing.model_calls_per_source_second,
        timing.pipeline_fps, milliseconds(timing.model_p50_ms), milliseconds(timing.model_p95_ms),
        milliseconds(timing.decision_p95_ms)]);
    }
    for (const [key, result] of Object.entries(report.quality)) {
      cells(byId("quality-rows"), [modeNames[key], result.tp, result.fp, result.fn,
        milliseconds(result.median_onset_ms), result.unknown_pct === null ? "—" : `${result.unknown_pct.toFixed(1)}%`,
        result.clear_state_changes_per_min]);
    }
    for (const clip of report.clips) {
      const item = document.createElement("li");
      item.textContent = `${clip.title} · ${clip.video} · ${clip.duration} s${clip.timing_only ? " · Timing only" : " reviewed"}`;
      byId("evaluation-clips").append(item);
    }
    text("evaluation-status", "");
    byId("evaluation-content").hidden = false;
    byId("evaluation-exports").hidden = false;
  } catch (error) {
    text("evaluation-status", error.message);
  }
}

function showView(name) {
  const review = name === "review";
  byId("review-view").hidden = !review;
  byId("evaluation-view").hidden = review;
  byId("review-tab").classList.toggle("active", review);
  byId("evaluation-tab").classList.toggle("active", !review);
  const active = byId(review ? "review-tab" : "evaluation-tab");
  const inactive = byId(review ? "evaluation-tab" : "review-tab");
  active.setAttribute("aria-current", "page");
  inactive.removeAttribute("aria-current");
  if (!review) {
    video.pause();
    evaluation();
  }
}

byId("pick-upload").addEventListener("click", () => byId("upload").click());
byId("upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) return;
  ++requestVersion;
  selectedId = null;
  selectedFile = null;
  clearRun("Local video", "Choose a video to analyze.");
  if (file.size > 100 * 1024 * 1024 || !file.size) {
    status("Choose a non-empty video no larger than 100 MB.", "error");
    synchronizeControls();
    return;
  }
  selectedFile = file;
  status(`Selected ${file.name}`);
  synchronizeControls();
});
byId("mode").addEventListener("change", cadenceHelp);
byId("analyze").addEventListener("click", submit);
byId("review-tab").addEventListener("click", () => showView("review"));
byId("evaluation-tab").addEventListener("click", () => showView("evaluation"));
for (const id of ["original", "annotated"]) {
  byId(id).addEventListener("click", () => {
    showOverlay = id === "annotated";
    byId("original").setAttribute("aria-pressed", String(!showOverlay));
    byId("annotated").setAttribute("aria-pressed", String(showOverlay));
    for (const checkbox of byId("layers").querySelectorAll("input")) checkbox.disabled = !showOverlay;
    render(renderedTime);
  });
}
for (const id of ["show-road", "show-lanes", "show-objects"]) {
  byId(id).addEventListener("change", () => render(renderedTime));
}
byId("timeline").addEventListener("click", (event) => {
  if (!current) return;
  const box = event.currentTarget.getBoundingClientRect();
  seek((event.clientX - box.left) / box.width * current.duration);
});
byId("play").addEventListener("click", async () => {
  if (!video.paused && !video.ended) {
    video.pause();
    return;
  }
  if (video.ended) video.currentTime = 0;
  try {
    await video.play();
  } catch {
    status("Playback could not start. Try restarting the clip.", "error");
  }
});
byId("restart").addEventListener("click", () => seek(0));
byId("scrub").addEventListener("input", (event) => seek(Number(event.target.value)));
byId("speed").addEventListener("input", (event) => {
  const rate = Number(event.target.value);
  if (current) video.playbackRate = rate;
  text("speed-value", `${rate.toFixed(2)}×`);
});
byId("expand").addEventListener("click", async () => {
  const stage = byId("stage");
  stage.classList.add("theater");
  byId("exit-expanded").focus();
  if (document.fullscreenEnabled) {
    try {
      await stage.requestFullscreen();
      if (document.fullscreenElement === stage) stage.classList.remove("theater");
    } catch {
      // The page can still expand the footage when the browser denies fullscreen.
    }
  }
});
function closeExpanded() {
  byId("stage").classList.remove("theater");
  if (document.fullscreenElement === byId("stage")) document.exitFullscreen();
  byId("expand").focus();
}
byId("exit-expanded").addEventListener("click", closeExpanded);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && byId("stage").classList.contains("theater")) closeExpanded();
});
video.addEventListener("loadedmetadata", () => {
  if (!current) return;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  byId("stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  render(video.currentTime);
  playbackControls();
});
video.addEventListener("seeked", () => render(video.currentTime));
for (const event of ["play", "pause", "ended", "emptied"]) video.addEventListener(event, playbackControls);
video.addEventListener("error", () => {
  if (current) {
    status("The browser could not play this preview. The result exports are still available.", "error");
    playbackControls();
  }
});
if ("requestVideoFrameCallback" in video) {
  const onFrame = (_, metadata) => {
    if (!video.seeking) render(metadata.mediaTime);
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener("timeupdate", () => render(video.currentTime));
}

async function initialize() {
  try {
    const catalog = await get("/api/examples");
    selectedExamples = catalog.examples;
    for (const example of selectedExamples) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.example = example.id;
      button.textContent = example.title;
      button.title = example.detail;
      button.addEventListener("click", () => pickExample(example.id));
      byId("examples").append(button);
    }
    for (const option of byId("mode").querySelectorAll("input")) option.checked = option.value === catalog.default_mode;
    cadenceHelp();
    const first = selectedExamples.find((item) => item.id === "crossing") || selectedExamples[0];
    if (first) {
      await pickExample(first.id);
    } else {
      status("No examples installed. Upload your own clip to begin.");
    }
    synchronizeControls();
  } catch (error) {
    status(error.message, "error");
  } finally {
    cadenceHelp();
    playbackControls();
  }
}
initialize();
