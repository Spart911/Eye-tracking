import numpy as np
import pandas as pd

from config import RF_FEATURE_NAMES, SAMPLE_INTERVAL_MS, SAMPLE_INTERVAL_SEC


def load_low_motion_threshold(csv_path) -> float:
    if csv_path.exists():
        distances = pd.read_csv(csv_path, usecols=["distance"])["distance"]
        return float(distances.quantile(0.75))
    return 0.01254


def extract_rf_features_from_xy_window(
    window_xy: np.ndarray,
    low_motion_threshold: float | None = None,
    *,
    sample_interval_ms: int = SAMPLE_INTERVAL_MS,
    adapt_threshold: bool = False,
) -> pd.DataFrame:
    window_xy = np.asarray(window_xy, dtype=np.float32)
    x = window_xy[:, 0]
    y = window_xy[:, 1]

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    distance = np.sqrt(dx**2 + dy**2)
    interval_sec = sample_interval_ms / 1000.0
    speed = distance / interval_sec
    direction = np.arctan2(dy, dx)

    if adapt_threshold or low_motion_threshold is None:
        thresh = float(np.quantile(distance, 0.75)) if len(distance) else 0.0
    else:
        thresh = low_motion_threshold

    duration_proxy = np.where(
        distance < thresh,
        sample_interval_ms,
        0,
    )
    path_length = np.sum(distance)
    net_displacement = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)

    return pd.DataFrame(
        [[
            np.mean(speed), np.max(speed), np.std(speed),
            np.mean(direction), np.std(direction),
            np.mean(dx), np.mean(dy), np.mean(np.abs(dx)), np.mean(np.abs(dy)),
            np.mean(duration_proxy), np.max(duration_proxy),
            path_length, net_displacement,
        ]],
        columns=RF_FEATURE_NAMES,
    )
