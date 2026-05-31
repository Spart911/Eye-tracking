import cv2
import numpy as np

from config import MOVEMENT_COLORS_BGR


def _norm_to_pixel(x: float, y: float, w: int, h: int) -> tuple[int, int]:
    px = int((x + 1) * 0.5 * w)
    py = int((y + 1) * 0.5 * h)
    return np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)


def _draw_soft_glow(canvas: np.ndarray, center: tuple[int, int], color: tuple, radius: int):
    overlay = canvas.copy()
    cv2.circle(overlay, center, radius + 8, color, -1, lineType=cv2.LINE_AA)
    cv2.circle(overlay, center, radius + 3, color, 2, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
    cv2.circle(canvas, center, radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, radius, color, 2, lineType=cv2.LINE_AA)


def _draw_trail(
    canvas: np.ndarray,
    trail: list[tuple[float, float]],
    w: int,
    h: int,
    base_color: tuple[int, int, int],
):
    if len(trail) < 2:
        return
    overlay = canvas.copy()
    n = len(trail)
    for i in range(1, n):
        alpha = i / n
        thickness = max(1, int(2 + alpha * 3))
        p0 = _norm_to_pixel(*trail[i - 1], w, h)
        p1 = _norm_to_pixel(*trail[i], w, h)
        c = tuple(int(base_color[j] * (0.25 + 0.75 * alpha)) for j in range(3))
        cv2.line(overlay, p0, p1, c, thickness, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)


def _draw_prediction_marker(canvas: np.ndarray, x: float, y: float, w: int, h: int):
    px, py = _norm_to_pixel(x, y, w, h)
    color = (80, 200, 255)
    overlay = canvas.copy()
    cv2.circle(overlay, (px, py), 22, color, 2, lineType=cv2.LINE_AA)
    cv2.line(overlay, (px - 14, py), (px + 14, py), color, 2, lineType=cv2.LINE_AA)
    cv2.line(overlay, (px, py - 14), (px, py + 14), color, 2, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
    cv2.circle(canvas, (px, py), 6, color, -1, lineType=cv2.LINE_AA)


def render_frame(
    frame: np.ndarray,
    meta: dict,
    state: dict,
    trail: list[tuple[float, float]],
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    cv2.rectangle(out, (0, 0), (w, 72), (12, 14, 22), -1)
    cv2.addWeighted(out, 0.55, frame, 0.45, 0, out)

    face = meta.get("face")
    if face is not None:
        fx, fy, fw, fh = face
        cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (180, 180, 200), 1, lineType=cv2.LINE_AA)

    for ex, ey, ew, eh in meta.get("eyes", []):
        cv2.rectangle(out, (ex, ey), (ex + ew, ey + eh), (140, 160, 200), 1, lineType=cv2.LINE_AA)

    movement = state.get("movement_type")
    trail_color = MOVEMENT_COLORS_BGR.get(movement or "Fixation", (200, 200, 200))
    _draw_trail(out, trail, w, h, trail_color)

    if state.get("gaze_x") is not None and state.get("gaze_y") is not None:
        gx, gy = state["gaze_x"], state["gaze_y"]
        gpx, gpy = _norm_to_pixel(gx, gy, w, h)
        gaze_color = MOVEMENT_COLORS_BGR.get(movement or "Fixation", (200, 220, 255))
        _draw_soft_glow(out, (gpx, gpy), gaze_color, radius=7)

    if state.get("pred_x") is not None and state.get("pred_y") is not None:
        _draw_prediction_marker(out, state["pred_x"], state["pred_y"], w, h)

    cv2.putText(out, "Eye Lab", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 242, 248), 2, cv2.LINE_AA)

    if movement:
        badge_color = MOVEMENT_COLORS_BGR.get(movement, (200, 200, 200))
        cv2.rectangle(out, (16, 40), (16 + 8 + len(movement) * 11, 62), badge_color, -1)
        cv2.putText(
            out, movement, (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 24, 32), 2, cv2.LINE_AA
        )

    if state.get("gaze_x") is not None:
        pred_x, pred_y = state.get("pred_x"), state.get("pred_y")
        if pred_x is not None and pred_y is not None:
            pred_text = f"Pred: ({pred_x:.2f}, {pred_y:.2f})"
        else:
            pred_text = "Pred: —"
        info = (
            f"Gaze: ({state['gaze_x']:.2f}, {state['gaze_y']:.2f})  "
            f"{pred_text}  "
            f"Buf: {state.get('buffer_fill', 0)}"
        )
    else:
        info = state.get("message", "Взгляд не обнаружен")

    cv2.putText(out, info, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 214, 224), 1, cv2.LINE_AA)
    return out
