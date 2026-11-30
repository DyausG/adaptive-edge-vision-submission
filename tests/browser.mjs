import assert from "node:assert/strict";
import {spawn, spawnSync} from "node:child_process";
import {mkdir, writeFile, stat} from "node:fs/promises";
import {join, resolve} from "node:path";
import {setTimeout as delay} from "node:timers/promises";

const root = process.cwd();
const base = "http://127.0.0.1:5077";
const debugging = "http://127.0.0.1:9227";
const output = resolve("runs/verification");
const evidence = resolve(process.argv.includes("--capture") ? "evidence" : "runs/verification/screenshots");
await mkdir(output, {recursive: true});
await mkdir(evidence, {recursive: true});
const python = join(root, ".venv", "Scripts", "python.exe");
const server = spawn(python,
  ["-B", "-m", "edgevision", "serve", "--port", "5077"], {stdio: "pipe", windowsHide: true});
const chrome = spawn(process.env.VISION_CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe", [
  "--headless=new", "--disable-background-networking", "--disable-extensions", "--no-first-run",
  "--no-default-browser-check", "--mute-audio", "--remote-debugging-port=9227",
  "--remote-debugging-address=127.0.0.1", "--user-data-dir=" + join(output, "chrome-profile"),
  "about:blank"
], {stdio: "pipe", windowsHide: true});
server.stderr.on("data", (message) => process.stderr.write(message));
chrome.on("error", (error) => console.error(error.message));

async function until(check, timeout = 20000) {
  let last;
  for (let start = Date.now(); Date.now() - start < timeout; ) {
    try {
      last = await check();
      if (last) return last;
    } catch (error) {
      last = error.message;
    }
    await delay(200);
  }
  throw new Error("Waited for browser condition: " + last);
}

let socket;
try {
  await until(async () => (await fetch(base + "/api/examples")).ok);
  const page = await until(async () => {
    const response = await fetch(debugging + "/json/list");
    return (await response.json()).find((entry) => entry.type === "page");
  });
  socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((accept, reject) => {
    socket.addEventListener("open", accept, {once: true});
    socket.addEventListener("error", reject, {once: true});
  });
  let sequence = 0;
  const replies = new Map();
  const errors = [];
  socket.addEventListener("message", (message) => {
    const data = JSON.parse(message.data);
    if (data.method === "Runtime.exceptionThrown") errors.push(data.params.exceptionDetails);
    if (!replies.has(data.id)) return;
    const handler = replies.get(data.id);
    replies.delete(data.id);
    if (data.error) handler.reject(new Error(data.error.message));
    else handler.resolve(data.result);
  });

  function call(method, params = {}) {
    return new Promise((resolveCall, reject) => {
      const id = ++sequence;
      replies.set(id, {resolve: resolveCall, reject});
      socket.send(JSON.stringify({id, method, params}));
    });
  }

  async function evaluate(expression) {
    const response = await call("Runtime.evaluate", {expression, returnByValue: true, awaitPromise: true, userGesture: true});
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.text);
    return response.result.value;
  }

  async function screenshot(name) {
    const shot = await call("Page.captureScreenshot", {format: "png"});
    await writeFile(join(evidence, name), Buffer.from(shot.data, "base64"));
  }

  const choose = (id) => evaluate(`document.querySelector('[data-example="${id}"]').click()`);
  const ready = () => evaluate("document.querySelector('#video')?.readyState >= 2");
  const painted = `(() => {
    const canvas = document.querySelector('#overlay');
    return canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data
      .some((channel,index) => index % 4 === 3 && channel > 0);
  })()`;

  await call("Runtime.enable");
  await call("Page.enable");
  await call("Emulation.setDeviceMetricsOverride", {width: 1365, height: 960, deviceScaleFactor: 1, mobile: false});
  await call("Page.navigate", {url: base});
  await until(ready);
  assert.equal(await evaluate("selectedId"), "crossing");
  const catalog = await (await fetch(base + "/api/examples")).json();
  const benchmark = await (await fetch(base + "/api/evaluation/summary.json")).json();
  assert.equal(await evaluate("chosenCadence()"), benchmark.adaptive_gate.recommended_mode);
  for (const example of catalog.examples) {
    await choose(example.id);
    if (!example.saved) {
      assert.equal(await evaluate("current"), null);
      assert.equal(await evaluate("document.querySelector('#exports').hidden"), true);
      continue;
    }
    await until(ready);
    assert.equal(await evaluate("document.querySelector('#footage-title').textContent"), example.title);
    const result = await (await fetch(base + example.saved["result.json"])).json();
    assert.ok(Object.keys(result.overlays).length);
    assert.equal(await evaluate("document.querySelector('#run-calls').textContent"),
      `${result.metrics.calls} / ${result.metrics.frames}`);
    assert.equal(await evaluate("document.querySelector('#run-fps').textContent"), result.metrics.pipeline_fps.toFixed(1));
  }
  if (catalog.examples.some((item) => item.id === "road" && item.saved)) {
    await choose("road");
    await until(ready);
    await screenshot("road-review.png");
  }
  await choose("crossing");
  await until(ready);
  assert.equal(await evaluate(painted), true);
  const layerIds = ["show-road", "show-lanes", "show-objects"];
  for (let mask = 0; mask < 8; mask++) {
    await evaluate(`(() => {
       ${JSON.stringify(layerIds)}.forEach((id,index) => {
          document.getElementById(id).checked = Boolean(${mask} & (1 << index));
          document.getElementById(id).dispatchEvent(new Event('change'));
       });
    })()`);
    assert.equal(await evaluate(painted), mask !== 0);
    await evaluate("document.querySelector('#original').click()");
    assert.equal(await evaluate(painted), false);
    assert.equal(await evaluate("document.querySelector('#show-road').disabled"), true);
    await evaluate("document.querySelector('#annotated').click()");
  }
  await evaluate("document.querySelector('#original').click()");
  assert.equal(await evaluate(painted), false);
  await evaluate("document.querySelector('#annotated').click()");
  await until(() => evaluate(`document.querySelector('#footage-title').textContent === 'Pedestrian crossing'
      && document.querySelector('#video').readyState >= 2 && !!document.querySelector('#events button')`));
  for (const mode of ["full", "fixed", "adaptive"]) {
    await evaluate(`document.querySelector('[name=cadence][value=${mode}]').click()`);
    assert.equal(await evaluate("chosenCadence()"), mode);
    assert.equal(await evaluate("current.mode"), "full");
  }
  await evaluate("document.querySelector('[name=cadence][value=full]').click()");
  await evaluate(`(() => { const speed = document.querySelector('#speed'); speed.value = 1.5; speed.dispatchEvent(new Event('input')); })()`);
  assert.equal(await evaluate("video.playbackRate"), 1.5);
  await evaluate("document.querySelector('#play').click()");
  await until(() => evaluate("!video.paused && video.currentTime > 0.1"));
  await evaluate("document.querySelector('#play').click()");
  assert.equal(await evaluate("video.paused"), true);
  await evaluate(`(() => { const scrub = document.querySelector('#scrub'); scrub.value = 1.3; scrub.dispatchEvent(new Event('input')); })()`);
  await until(() => evaluate("!video.seeking && Math.abs(video.currentTime - 1.3) < 0.034"));
  await evaluate("document.querySelector('#restart').click()");
  await until(() => evaluate("!video.seeking && video.currentTime < 0.034 && video.paused"));
  await evaluate("document.querySelector('#expand').click()");
  await until(() => evaluate("document.fullscreenElement?.id === 'stage' || document.querySelector('#stage').classList.contains('theater')"));
  await evaluate("document.querySelector('#exit-expanded').click()");
  await until(() => evaluate("!document.fullscreenElement && !document.querySelector('#stage').classList.contains('theater')"));
  await evaluate(`(() => { const speed = document.querySelector('#speed'); speed.value = 1; speed.dispatchEvent(new Event('input')); })()`);
  const firstEvent = await evaluate("current.events[0].start");
  await evaluate(`document.querySelector('#events button').click()`);
  await until(() => evaluate(`!video.seeking && Math.abs(video.currentTime - ${firstEvent}) < 1 / current.source_fps`));
  const eventTime = await evaluate(`current.events.find(event => event.start > 2.55 && event.start < 4.35)?.start
    ?? current.events[0].start`);
  await evaluate(`document.querySelector('#video').currentTime = ${eventTime}`);
  await delay(400);
  await screenshot("ui-after.png");
  await evaluate("document.querySelector('#original').click()");
  await screenshot("original-review.png");
  await evaluate("document.querySelector('#annotated').click()");
  const range = await fetch(base + "/files/gallery/crossing/preview.mp4", {headers: {Range: "bytes=0-1023"}});
  assert.equal(range.status, 206);
  assert.equal((await range.arrayBuffer()).byteLength, 1024);
  const csv = await fetch(base + "/files/gallery/crossing/events.csv");
  assert.ok((await csv.text()).includes("peak_score"));

  await call("Emulation.setDeviceMetricsOverride", {width: 420, height: 900, deviceScaleFactor: 1, mobile: true});
  await delay(300);
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"), true);
  await screenshot("ui-mobile.png");
  await call("Emulation.setDeviceMetricsOverride", {width: 1365, height: 960, deviceScaleFactor: 1, mobile: false});

  if (process.argv.includes("--evaluation")) {
    await evaluate("document.querySelector('#evaluation-tab').click()");
    await until(() => evaluate("document.querySelector('#timing-rows').children.length >= 4"));
    assert.equal(await evaluate("document.querySelector('#timing-rows tr td:nth-child(2)').textContent"),
      String(benchmark.timing.yolop_only.model_calls_per_source_second));
    await screenshot("ui-evaluation.png");
  }
  if (process.argv.includes("--upload")) {
    await evaluate("document.querySelector('#review-tab').click()");
    const {root: documentRoot} = await call("DOM.getDocument");
    const {nodeId} = await call("DOM.querySelector", {nodeId: documentRoot.nodeId, selector: "#upload"});
    const invalid = join(output, "invalid-test-video.mp4");
    await writeFile(invalid, "invalid media fixture");
    await call("DOM.setFileInputFiles", {nodeId, files: [invalid]});
    await evaluate("document.querySelector('#analyze').click()");
    await until(() => evaluate(`document.querySelector('#job-status').dataset.kind === 'error'`), 30000);
    const fixture = join(output, "browser-upload.mp4");
    if (!(await stat(fixture).catch(() => null))) {
      const command = "from edgevision.media import PreviewWriter,video_frames\nwith PreviewWriter(r'runs/verification/browser-upload.mp4') as writer:\n for time,image,_,fps in video_frames(r'assets/video_0016.mp4',0.65): writer.write(image,time,fps)";
      assert.equal(spawnSync(python, ["-B", "-c", command], {windowsHide: true}).status, 0);
    }
    for (const mode of ["full", "fixed", "adaptive"]) {
      await call("DOM.setFileInputFiles", {nodeId, files: [fixture]});
      await evaluate(`document.querySelector('[name=cadence][value=${mode}]').click()`);
      await evaluate("document.querySelector('#analyze').click()");
      await until(() => evaluate(`document.querySelector('#job-status').textContent === 'Analysis complete'`), 60000);
      assert.equal(await evaluate("current.mode"), mode);
      assert.ok(await evaluate("current.frames.length > 0 && Object.keys(current.overlays).length > 0"));
    }
    await choose("kitti");
    await until(ready);
    await evaluate("document.querySelector('#analyze').click()");
    assert.equal(await evaluate("current"), null);
    assert.equal(await evaluate("document.querySelector('#exports').hidden"), true);
    await until(() => evaluate(`document.querySelector('#job-status').textContent === 'Analysis complete'`), 60000);
    assert.equal(await evaluate("current.source"), "kitti-0001.mp4");
  }
  assert.equal(errors.length, 0, JSON.stringify(errors));
  console.log("Passed Chrome scenarios, playback, speed, restart, all eight layer combinations, event seeking, range streaming, CSV, and mobile layout"
    + (process.argv.includes("--evaluation") ? ", evaluation" : "")
    + (process.argv.includes("--upload") ? ", invalid upload recovery and genuine uploaded-video analysis" : ""));
} finally {
  socket?.close();
  for (const child of [chrome, server]) {
    if (child.pid) spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], {windowsHide: true, stdio: "ignore"});
  }
}
await until(async () => {
  try {
    await fetch(base + "/api/examples", {signal: AbortSignal.timeout(700)});
    return false;
  } catch {
    return true;
  }
}, 5000);
console.log("Verified server shutdown on the test port");
