from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
EYE_LAB_DIR = ROOT_DIR.parent

SEQUENCE_LENGTH = 10
SAMPLE_INTERVAL_MS = 4
SAMPLE_INTERVAL_SEC = SAMPLE_INTERVAL_MS / 1000
# должен совпадать с SEND_INTERVAL_MS в app.js)
WEB_SAMPLE_INTERVAL_MS = 120
WEB_SAMPLE_INTERVAL_SEC = WEB_SAMPLE_INTERVAL_MS / 1000

FIXATION_MODEL_PATH = EYE_LAB_DIR / "fixation_prediction_model_fixed.h5"
MOVEMENT_MODEL_PATH = EYE_LAB_DIR / "movement_classifier_fixed.pkl"
DATA_CSV_PATH = EYE_LAB_DIR / "emip_model_sample_100000.csv"

# Сглаживание только на клиенте (UI_SMOOTH в app.js)
GAZE_EYE_SPAN_X = 1.15
GAZE_EYE_SPAN_Y = 0.95
GAZE_SENSITIVITY_GAIN = 1.35
TRAIL_LENGTH = 24
MOVEMENT_HOLD_FRAMES = 4

RF_FEATURE_NAMES = [
    "mean_speed", "max_speed", "std_speed", "mean_direction", "std_direction",
    "mean_dx", "mean_dy", "mean_abs_dx", "mean_abs_dy",
    "mean_duration", "max_duration", "path_length", "net_displacement",
]

MOVEMENT_COLORS_BGR = {
    "Fixation": (76, 175, 80),
    "Saccade": (255, 183, 77),
    "Regression": (100, 181, 246),
}
