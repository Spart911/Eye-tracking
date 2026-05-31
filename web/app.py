import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine import InferenceEngine
from gaze import GazeEstimator

STATIC_DIR = Path(__file__).parent / "static"

engine = InferenceEngine()
gaze_estimator = GazeEstimator()
_process_lock = asyncio.Lock()


def _meta_to_json(meta: dict, frame_w: int, frame_h: int) -> dict:
    out = {"frame_width": frame_w, "frame_height": frame_h}
    if meta.get("face"):
        out["face"] = list(meta["face"])
    out["eyes"] = [list(r) for r in meta.get("eyes", [])]
    out["pupils"] = [list(p) for p in meta.get("pupils", [])]
    if meta.get("hint"):
        out["hint"] = meta["hint"]
    return out


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load_models()
    yield


app = FastAPI(title="Eye Lab Web", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def api_state():
    payload = engine.get_state_dict()
    payload["trail"] = engine.get_trail()
    return JSONResponse(payload)


@app.post("/api/reset")
async def api_reset():
    engine.reset_tracking()
    return JSONResponse({"ok": True})


@app.post("/api/process_frame")
async def process_frame(frame: UploadFile = File(...)):
    raw = await frame.read()
    if not raw:
        return JSONResponse({"error": "empty frame"}, status_code=400)

    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse({"error": "invalid image"}, status_code=400)

    h, w = image.shape[:2]

    async with _process_lock:
        gaze_x, gaze_y, meta = gaze_estimator.estimate(image)
        if gaze_x is not None and gaze_y is not None:
            engine.process_gaze_sample(gaze_x, gaze_y)
        else:
            hint = meta.get("hint")
            if hint == "face_not_found":
                engine.set_message(
                    "Лицо не найдено — лицо в кадре, хорошее освещение, смотрите в камеру"
                )
            elif hint == "eyes_not_found":
                engine.set_message("Глаза не найдены — приблизьтесь, не закрывайте глаза")
            else:
                engine.set_message("Взгляд не обнаружен — смотрите в камеру")

        payload = engine.get_state_dict()
        payload["trail"] = engine.get_trail()
        payload["meta"] = _meta_to_json(meta, w, h)

    return JSONResponse(payload)


if __name__ == "__main__":
    import os

    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
