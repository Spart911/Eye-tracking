from collections import deque
from dataclasses import dataclass, asdict
from threading import Lock

import numpy as np

from config import (
    DATA_CSV_PATH,
    FIXATION_MODEL_PATH,
    MOVEMENT_HOLD_FRAMES,
    MOVEMENT_MODEL_PATH,
    SEQUENCE_LENGTH,
    TRAIL_LENGTH,
    WEB_SAMPLE_INTERVAL_MS,
)
from features import extract_rf_features_from_xy_window, load_low_motion_threshold
from smoothing import GazeTrail, MovementStabilizer


@dataclass
class InferenceState:
    ready: bool = False
    gaze_x: float | None = None
    gaze_y: float | None = None
    pred_x: float | None = None
    pred_y: float | None = None
    movement_type: str | None = None
    buffer_fill: int = 0
    message: str = "Инициализация..."


class InferenceEngine:
    def __init__(self):
        self._lock = Lock()
        self.state = InferenceState()
        self.sequence_length = SEQUENCE_LENGTH
        self._gaze_buffer: deque[list[float]] = deque(maxlen=SEQUENCE_LENGTH)
        self._movement_stable = MovementStabilizer(hold_frames=MOVEMENT_HOLD_FRAMES)
        self._trail = GazeTrail(maxlen=TRAIL_LENGTH)
        self._fixation_model = None
        self._movement_model = None
        self._low_motion_threshold = load_low_motion_threshold(DATA_CSV_PATH)

    def load_models(self):
        import joblib
        from tensorflow.keras.models import load_model

        if not FIXATION_MODEL_PATH.exists():
            raise FileNotFoundError(f"Нет LSTM-модели: {FIXATION_MODEL_PATH}")
        if not MOVEMENT_MODEL_PATH.exists():
            raise FileNotFoundError(f"Нет RF-модели: {MOVEMENT_MODEL_PATH}")

        self._fixation_model = load_model(FIXATION_MODEL_PATH, compile=False)
        self._movement_model = joblib.load(MOVEMENT_MODEL_PATH)

        with self._lock:
            self.state.message = "Модели загружены. Ожидание взгляда..."
            self.state.ready = True

    def reset_tracking(self):
        self._gaze_buffer.clear()
        self._movement_stable.reset()
        self._trail.reset()
        with self._lock:
            self.state.gaze_x = None
            self.state.gaze_y = None
            self.state.pred_x = None
            self.state.pred_y = None
            self.state.movement_type = None
            self.state.buffer_fill = 0

    def process_gaze_sample(self, raw_x: float, raw_y: float):
        self._gaze_buffer.append([raw_x, raw_y])
        self._trail.push(raw_x, raw_y)

        with self._lock:
            self.state.gaze_x = raw_x
            self.state.gaze_y = raw_y
            self.state.buffer_fill = len(self._gaze_buffer)

        if len(self._gaze_buffer) < self.sequence_length:
            with self._lock:
                self.state.message = (
                    f"Накопление окна: {len(self._gaze_buffer)}/{self.sequence_length}"
                )
            return

        window = np.array(self._gaze_buffer, dtype=np.float32)
        lstm_input = window.reshape(1, self.sequence_length, 2)
        raw_pred = self._fixation_model.predict(lstm_input, verbose=0)[0]
        pred_x, pred_y = float(raw_pred[0]), float(raw_pred[1])

        rf_input = extract_rf_features_from_xy_window(
            window,
            self._low_motion_threshold,
            sample_interval_ms=WEB_SAMPLE_INTERVAL_MS,
            adapt_threshold=True,
        )
        movement_raw = self._movement_model.predict(rf_input)[0]
        movement = self._movement_stable.update(str(movement_raw))

        with self._lock:
            self.state.pred_x = pred_x
            self.state.pred_y = pred_y
            self.state.movement_type = movement
            self.state.ready = True
            self.state.message = "Анализ активен"

    def set_message(self, message: str):
        with self._lock:
            self.state.message = message

    def get_state_dict(self) -> dict:
        with self._lock:
            return asdict(self.state)

    def get_trail(self) -> list[tuple[float, float]]:
        return self._trail.as_list()
