const MOVEMENT_CLASSES = ["Fixation", "Saccade", "Regression"];
const CAPTURE_WIDTH = 640;
const CAPTURE_HEIGHT = 360;
const SEND_INTERVAL_MS = 120;
const TRAIL_MAX = 24;

const MOVEMENT_COLORS = {
  Fixation: "#4caf50",
  Saccade: "#ffb74d",
  Regression: "#64b5f6",
  default: "#7ee8fa",
};

const els = {
  startBtn: document.getElementById("startBtn"),
  resetBtn: document.getElementById("resetBtn"),
  movementBadge: document.getElementById("movementBadge"),
  statusText: document.getElementById("statusText"),
  gazeVal: document.getElementById("gazeVal"),
  predVal: document.getElementById("predVal"),
  bufferVal: document.getElementById("bufferVal"),
  video: document.getElementById("cameraVideo"),
  canvas: document.getElementById("overlayCanvas"),
  placeholder: document.getElementById("cameraPlaceholder"),
};

const ctx = els.canvas.getContext("2d");

let cameraActive = false;
let sendInFlight = false;
let lastSendAt = 0;
let animId = null;

let displayGaze = { x: null, y: null };
let displayPred = { x: null, y: null };
let clientTrail = [];
let lastState = {};
let lastMeta = null;
let displayPupils = [];
let stickyOverlay = null;
let stickyOverlayAt = 0;

const UI_SMOOTH = 0.32;
const UI_SMOOTH_PUPIL = 0.42;
const META_HOLD_MS = 1000;
const GAZE_DISPLAY_GAIN = 2.2;

function lerp(a, b, t) {
  if (a === null || b === null) return b;
  return a + (b - a) * t;
}

function smoothPair(cur, tx, ty) {
  return {
    x: cur.x === null ? tx : lerp(cur.x, tx, UI_SMOOTH),
    y: cur.y === null ? ty : lerp(cur.y, ty, UI_SMOOTH),
  };
}

function normToCanvas(x, y, w, h) {
  return { px: (x + 1) * 0.5 * w, py: (y + 1) * 0.5 * h };
}

function scaleRect(rect, srcW, srcH, dstW, dstH) {
  const [x, y, rw, rh] = rect;
  return [
    (x / srcW) * dstW,
    (y / srcH) * dstH,
    (rw / srcW) * dstW,
    (rh / srcH) * dstH,
  ];
}

function pixelToCanvas(px, py, srcW, srcH, dstW, dstH) {
  return { px: (px / srcW) * dstW, py: (py / srcH) * dstH };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function mergeOverlayMeta(meta) {
  const now = performance.now();
  if (!meta?.frame_width) {
    if (stickyOverlay && now - stickyOverlayAt < META_HOLD_MS) {
      return stickyOverlay;
    }
    return null;
  }

  const hasEyes = (meta.eyes || []).length > 0;
  const hasPupils = (meta.pupils || []).length > 0;

  if (hasEyes || hasPupils || meta.face) {
    stickyOverlay = {
      frame_width: meta.frame_width,
      frame_height: meta.frame_height,
      face: meta.face || stickyOverlay?.face || null,
      eyes: hasEyes ? meta.eyes : stickyOverlay?.eyes || [],
      pupils: hasPupils ? meta.pupils : stickyOverlay?.pupils || [],
    };
    stickyOverlayAt = now;
    return stickyOverlay;
  }

  if (stickyOverlay && now - stickyOverlayAt < META_HOLD_MS) {
    return stickyOverlay;
  }
  return meta;
}

function gazeCenterFromFace(meta) {
  if (!meta?.face || !meta.frame_width) {
    return { x: 0, y: 0 };
  }
  const [fx, fy, fw, fh] = meta.face;
  const sw = meta.frame_width;
  const sh = meta.frame_height;
  return {
    x: ((fx + fw / 2) / sw) * 2 - 1,
    y: ((fy + fh / 2) / sh) * 2 - 1,
  };
}

function amplifyGazeForDisplay(x, y, center) {
  return {
    x: clamp(center.x + (x - center.x) * GAZE_DISPLAY_GAIN, -1, 1),
    y: clamp(center.y + (y - center.y) * GAZE_DISPLAY_GAIN, -1, 1),
  };
}

function updateDisplayPupils(meta, sw, sh, w, h) {
  const raw = (meta?.pupils || []).map(([px, py]) =>
    pixelToCanvas(px, py, sw, sh, w, h)
  );
  if (raw.length === 0) return;

  if (displayPupils.length !== raw.length) {
    displayPupils = raw.map((p) => ({ px: p.px, py: p.py }));
    return;
  }

  for (let i = 0; i < raw.length; i++) {
    displayPupils[i].px = lerp(displayPupils[i].px, raw[i].px, UI_SMOOTH_PUPIL);
    displayPupils[i].py = lerp(displayPupils[i].py, raw[i].py, UI_SMOOTH_PUPIL);
  }
}

function formatPair(x, y) {
  if (x === null || y === null) return "—";
  return `(${x.toFixed(3)}, ${y.toFixed(3)})`;
}

function updateSidebar(state) {
  els.statusText.textContent = state.message || "";

  if (state.movement_type && MOVEMENT_CLASSES.includes(state.movement_type)) {
    els.movementBadge.textContent = state.movement_type;
    els.movementBadge.className = `movement-badge ${state.movement_type}`;
  } else {
    els.movementBadge.textContent = "—";
    els.movementBadge.className = "movement-badge idle";
  }

  els.gazeVal.textContent = formatPair(displayGaze.x, displayGaze.y);
  els.predVal.textContent = formatPair(displayPred.x, displayPred.y);
  els.bufferVal.textContent = `${state.buffer_fill || 0} / 10`;
}

function pushTrail(x, y) {
  clientTrail.push({ x, y });
  if (clientTrail.length > TRAIL_MAX) clientTrail.shift();
}

function drawVideoFrame() {
  const vw = els.video.videoWidth;
  const vh = els.video.videoHeight;
  if (vw === 0 || vh === 0) return false;

  if (els.canvas.width !== CAPTURE_WIDTH || els.canvas.height !== CAPTURE_HEIGHT) {
    els.canvas.width = CAPTURE_WIDTH;
    els.canvas.height = CAPTURE_HEIGHT;
  }

  ctx.save();
  ctx.scale(-1, 1);
  ctx.drawImage(els.video, -CAPTURE_WIDTH, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);
  ctx.restore();
  return true;
}

function drawOverlay() {
  const w = els.canvas.width;
  const h = els.canvas.height;

  const movement = lastState.movement_type;
  const trailColor = MOVEMENT_COLORS[movement] || MOVEMENT_COLORS.default;

  const overlayMeta = mergeOverlayMeta(lastMeta);
  if (overlayMeta?.frame_width) {
    const sw = overlayMeta.frame_width;
    const sh = overlayMeta.frame_height;

    if (overlayMeta.face) {
      const [fx, fy, fw, fh] = scaleRect(overlayMeta.face, sw, sh, w, h);
      ctx.strokeStyle = "rgba(180, 180, 200, 0.7)";
      ctx.lineWidth = 1;
      ctx.strokeRect(fx, fy, fw, fh);
    }

    for (const eye of overlayMeta.eyes || []) {
      const [ex, ey, ew, eh] = scaleRect(eye, sw, sh, w, h);
      ctx.strokeStyle = "rgba(140, 160, 200, 0.6)";
      ctx.strokeRect(ex, ey, ew, eh);
    }

    updateDisplayPupils(overlayMeta, sw, sh, w, h);
    for (const p of displayPupils) {
      ctx.beginPath();
      ctx.arc(p.px, p.py, 5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(72, 220, 110, 0.95)";
      ctx.fill();
      ctx.strokeStyle = "rgba(24, 72, 40, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  if (clientTrail.length > 1) {
    const trailCenter = gazeCenterFromFace(mergeOverlayMeta(lastMeta));
    ctx.lineCap = "round";
    for (let i = 1; i < clientTrail.length; i++) {
      const t = i / clientTrail.length;
      const p0n = amplifyGazeForDisplay(
        clientTrail[i - 1].x,
        clientTrail[i - 1].y,
        trailCenter
      );
      const p1n = amplifyGazeForDisplay(clientTrail[i].x, clientTrail[i].y, trailCenter);
      const p0 = normToCanvas(p0n.x, p0n.y, w, h);
      const p1 = normToCanvas(p1n.x, p1n.y, w, h);
      ctx.strokeStyle = trailColor;
      ctx.globalAlpha = 0.25 + 0.55 * t;
      ctx.lineWidth = 2 + t * 2;
      ctx.beginPath();
      ctx.moveTo(p0.px, p0.py);
      ctx.lineTo(p1.px, p1.py);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  if (displayGaze.x != null) {
    const center = gazeCenterFromFace(mergeOverlayMeta(lastMeta));
    const gVis = amplifyGazeForDisplay(displayGaze.x, displayGaze.y, center);
    const g = normToCanvas(gVis.x, gVis.y, w, h);
    const gazeColor = MOVEMENT_COLORS[movement] || MOVEMENT_COLORS.default;
    ctx.beginPath();
    ctx.arc(g.px, g.py, 14, 0, Math.PI * 2);
    ctx.fillStyle = gazeColor + "33";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(g.px, g.py, 7, 0, Math.PI * 2);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.strokeStyle = gazeColor;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  if (displayPred.x != null) {
    const p = normToCanvas(displayPred.x, displayPred.y, w, h);
    ctx.strokeStyle = "#50c8ff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.px, p.py, 18, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(p.px - 12, p.py);
    ctx.lineTo(p.px + 12, p.py);
    ctx.moveTo(p.px, p.py - 12);
    ctx.lineTo(p.px, p.py + 12);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(p.px, p.py, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#50c8ff";
    ctx.fill();
  }
}

function renderLoop(timestamp) {
  if (!cameraActive) return;

  const frameReady = drawVideoFrame();
  if (frameReady) {
    drawOverlay();
  }

  if (
    frameReady &&
    timestamp - lastSendAt >= SEND_INTERVAL_MS &&
    !sendInFlight
  ) {
    lastSendAt = timestamp;
    sendFrameToServer();
  }

  animId = requestAnimationFrame(renderLoop);
}

function canvasLooksEmpty() {
  const sample = ctx.getImageData(
    Math.floor(els.canvas.width * 0.4),
    Math.floor(els.canvas.height * 0.4),
    8,
    8
  ).data;
  let sum = 0;
  for (let i = 0; i < sample.length; i += 4) {
    sum += sample[i] + sample[i + 1] + sample[i + 2];
  }
  return sum < 120;
}

async function sendFrameToServer() {
  if (!cameraActive || sendInFlight || els.video.videoWidth === 0) return;
  if (canvasLooksEmpty()) {
    els.statusText.textContent = "Ожидание кадра с камеры…";
    return;
  }

  sendInFlight = true;
  try {
    const blob = await new Promise((resolve) => {
      els.canvas.toBlob(resolve, "image/jpeg", 0.88);
    });
    if (!blob) return;

    const form = new FormData();
    form.append("frame", blob, "frame.jpg");

    const res = await fetch("/api/process_frame", { method: "POST", body: form });
    if (!res.ok) return;

    const state = await res.json();
    lastState = state;
    lastMeta = state.meta || null;
    mergeOverlayMeta(lastMeta);

    if (state.gaze_x != null) {
      displayGaze = smoothPair(displayGaze, state.gaze_x, state.gaze_y);
      pushTrail(displayGaze.x, displayGaze.y);
    }
    if (state.pred_x != null) {
      displayPred = smoothPair(displayPred, state.pred_x, state.pred_y);
    }

    updateSidebar(state);
  } catch (_) {
    els.statusText.textContent = "Ошибка связи с сервером";
  } finally {
    sendInFlight = false;
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    els.statusText.textContent = "Браузер не поддерживает доступ к камере";
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });

    els.video.srcObject = stream;
    els.video.setAttribute("playsinline", "true");
    await els.video.play();

    await new Promise((resolve) => {
      if (els.video.videoWidth > 0) {
        resolve();
        return;
      }
      els.video.addEventListener("loadeddata", resolve, { once: true });
    });

    cameraActive = true;
    els.placeholder.classList.add("hidden");
    els.startBtn.textContent = "Камера включена";
    els.startBtn.disabled = true;
    els.statusText.textContent = "Камера активна, идёт анализ…";

    lastSendAt = 0;
    animId = requestAnimationFrame(renderLoop);
  } catch (err) {
    els.statusText.textContent = `Нет доступа к камере: ${err.message}`;
  }
}

function stopCamera() {
  cameraActive = false;
  if (animId) cancelAnimationFrame(animId);
  const stream = els.video.srcObject;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  els.video.srcObject = null;
  els.placeholder.classList.remove("hidden");
  els.startBtn.textContent = "Включить камеру";
  els.startBtn.disabled = false;
}

els.startBtn.addEventListener("click", () => {
  if (!cameraActive) startCamera();
});

els.resetBtn.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  displayGaze = { x: null, y: null };
  displayPred = { x: null, y: null };
  clientTrail = [];
  lastState = {};
  lastMeta = null;
  stickyOverlay = null;
  displayPupils = [];
  updateSidebar({ message: cameraActive ? "Буфер сброшен" : "Камера выключена" });
});

window.addEventListener("beforeunload", stopCamera);
