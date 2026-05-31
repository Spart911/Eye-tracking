import cv2
import numpy as np

from config import GAZE_EYE_SPAN_X, GAZE_EYE_SPAN_Y, GAZE_SENSITIVITY_GAIN


class GazeEstimator:
    """Приближённая оценка взгляда через Haar-каскады."""

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    @staticmethod
    def _pupil_in_eye(eye_gray: np.ndarray) -> tuple[int, int] | None:
        if eye_gray.size == 0:
            return None
        h, w = eye_gray.shape[:2]
        if h < 4 or w < 4:
            return None

        blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)
        _, dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)

        moments = cv2.moments(dark)
        if moments["m00"] > 80:
            return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])

        _, _, min_loc, _ = cv2.minMaxLoc(blurred)
        return int(min_loc[0]), int(min_loc[1])

    @staticmethod
    def _map_eye_relative_gaze(
        rel_x: float,
        rel_y: float,
        face_nx: float,
        face_ny: float,
    ) -> tuple[float, float]:
        gaze_x = face_nx + rel_x * GAZE_EYE_SPAN_X
        gaze_y = face_ny + rel_y * GAZE_EYE_SPAN_Y
        gain = GAZE_SENSITIVITY_GAIN
        gaze_x = face_nx + (gaze_x - face_nx) * gain
        gaze_y = face_ny + (gaze_y - face_ny) * gain
        return (
            float(np.clip(gaze_x, -1, 1)),
            float(np.clip(gaze_y, -1, 1)),
        )

    def estimate(self, frame: np.ndarray) -> tuple[float | None, float | None, dict]:
        if frame is None or frame.size == 0:
            return None, None, {"face": None, "eyes": [], "pupils": []}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        h, w = frame.shape[:2]
        meta: dict = {"face": None, "eyes": [], "pupils": []}

        min_face = max(48, int(min(w, h) * 0.12))
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_face, min_face),
        )
        if len(faces) == 0:
            meta["hint"] = "face_not_found"
            return None, None, meta

        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        meta["face"] = (int(x), int(y), int(fw), int(fh))

        face_gray = gray[y : y + fh, x : x + fw]
        min_eye = max(14, int(fw * 0.07))
        eyes = self.eye_cascade.detectMultiScale(
            face_gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(min_eye, min_eye),
        )

        pupil_points = []
        rel_x_vals = []
        rel_y_vals = []
        for ex, ey, ew, eh in eyes[:2]:
            if ey > fh * 0.65:
                continue
            eye_gray = face_gray[ey : ey + eh, ex : ex + ew]
            loc = self._pupil_in_eye(eye_gray)
            if loc is None:
                continue

            meta["eyes"].append((int(x + ex), int(y + ey), int(ew), int(eh)))
            pupil_x = x + ex + loc[0]
            pupil_y = y + ey + loc[1]
            pupil_points.append((int(pupil_x), int(pupil_y)))
            meta["pupils"].append((int(pupil_x), int(pupil_y)))

            half_w = max(ew / 2, 1.0)
            half_h = max(eh / 2, 1.0)
            rel_x_vals.append((loc[0] - half_w) / half_w)
            rel_y_vals.append((loc[1] - half_h) / half_h)

        if not pupil_points:
            meta["hint"] = "eyes_not_found"
            return None, None, meta

        avg_x = float(np.mean([p[0] for p in pupil_points]))
        avg_y = float(np.mean([p[1] for p in pupil_points]))
        meta["gaze_pixel"] = (int(avg_x), int(avg_y))

        face_cx = x + fw / 2
        face_cy = y + fh / 2
        face_nx = (face_cx / w) * 2 - 1
        face_ny = (face_cy / h) * 2 - 1

        rel_x = float(np.clip(np.mean(rel_x_vals), -1, 1))
        rel_y = float(np.clip(np.mean(rel_y_vals), -1, 1))
        meta["eye_relative"] = (rel_x, rel_y)

        gaze_x, gaze_y = self._map_eye_relative_gaze(rel_x, rel_y, face_nx, face_ny)
        return gaze_x, gaze_y, meta
