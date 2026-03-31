"""
detector.py
Face detector using:
  - OpenCV Haar Cascade  →  finds face bounding boxes (same as Karan-Malik repo)
  - Keras CNN (.h5)      →  classifies each face as Mask / No_Mask

Replaces the YOLOv4-tiny + DeepStream pipeline from the original paper.
The rest of the pipeline (Norfair tracker, temporal voting, MQTT) is unchanged.
"""

import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing import image as keras_image

CLASSES = ["Face_Mask", "Face_No_Mask"]


class YOLODetector:
    """
    Drop-in replacement for the original YOLODetector.
    Keeps the exact same interface (detect method, same return format)
    so tracker.py / voter.py / main.py need zero changes.
    """

    def __init__(self, model_path: str = "mymodel.h5",
                 cascade_path: str = "haarcascade_frontalface_default.xml",
                 conf_thresh: float = 0.5,
                 # unused kwargs kept for interface compatibility
                 weights=None, config=None, nms_thresh=None, input_size=None):

        self.conf_thresh = conf_thresh

        # ── Keras CNN ────────────────────────────────────────────────────────
        print(f"[INFO] Loading Keras model from '{model_path}' ...")
        self.model = load_model(model_path)

        # ── Haar Cascade face detector ───────────────────────────────────────
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise FileNotFoundError(
                f"Haar Cascade not found at '{cascade_path}'.\n"
                "Download it from:\n"
                "https://raw.githubusercontent.com/opencv/opencv/master/"
                "data/haarcascades/haarcascade_frontalface_default.xml"
            )
        print("[INFO] Detector ready.")

    def _preprocess(self, face_roi: np.ndarray) -> np.ndarray:
        """Resize + normalise a BGR face crop for the Keras model."""
        rgb     = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (150, 150))
        arr     = keras_image.img_to_array(resized)
        arr     = np.expand_dims(arr, axis=0) / 255.0
        return arr

    def detect(self, frame: np.ndarray) -> list:
        """
        Detect faces and classify mask status.

        Returns list of dicts — identical format to the original YOLODetector:
          { 'bbox': (x1,y1,x2,y2), 'class_id': int,
            'label': str,           'confidence': float }
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60)
        )

        results = []
        for (x, y, w, h) in faces:
            # Clamp ROI to frame bounds
            x1 = max(0, x);      y1 = max(0, y)
            x2 = min(frame.shape[1], x + w)
            y2 = min(frame.shape[0], y + h)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            inp  = self._preprocess(face_roi)
            pred = float(self.model.predict(inp, verbose=0)[0][0])

            # Karan-Malik model: pred==1 → No Mask, pred==0 → Mask
            if pred >= 0.5:
                class_id   = 1          # Face_No_Mask
                confidence = pred
            else:
                class_id   = 0          # Face_Mask
                confidence = 1.0 - pred

            if confidence < self.conf_thresh:
                continue

            results.append({
                "bbox":       (x1, y1, x2, y2),
                "class_id":   class_id,
                "label":      CLASSES[class_id],
                "confidence": confidence,
            })

        return results
