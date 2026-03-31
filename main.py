"""
main.py
MaskCam — laptop webcam edition.

Pipeline:
  Webcam → Haar Cascade (face detection) → Keras CNN (mask classification)
         → Norfair Tracker → Temporal Voting → MQTT Telemetry → OpenCV display

Usage:
    python main.py
    python main.py --model mymodel.h5 --cascade haarcascade_frontalface_default.xml
    python main.py --broker localhost --camera 0
"""

import argparse
import time
import cv2
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(__file__))

from detection.detector       import YOLODetector
from tracking.tracker         import MaskTracker
from voting.voter             import TemporalVoter
from telemetry.mqtt_publisher import MQTTPublisher

# ── Label / colour config ────────────────────────────────────────────────────
LABEL_COLOUR = {
    "Face_Mask":    (0,   200, 0),    # green
    "Face_No_Mask": (0,   0,   220),  # red
}
FALLBACK_COLOUR = (200, 200, 0)


def draw_track(frame, bbox, label, confidence, track_id, consensus):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    display_label = {0: "Face_Mask", 1: "Face_No_Mask"}.get(consensus, label)
    colour = LABEL_COLOUR.get(display_label, FALLBACK_COLOUR)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    status_text = {0: "MASK", 1: "NO MASK"}.get(consensus, label)
    header = f"ID {track_id}  {status_text}  {confidence:.0%}"
    cv2.putText(frame, header, (x1, max(y1 - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)


def main():
    ap = argparse.ArgumentParser(description="MaskCam — laptop webcam")
    ap.add_argument("--model",       default="mymodel.h5",
                    help="Keras .h5 model path (default: mymodel.h5)")
    ap.add_argument("--cascade",     default="haarcascade_frontalface_default.xml",
                    help="Haar Cascade XML path")
    ap.add_argument("--broker",      default="localhost",
                    help="MQTT broker host (default: localhost)")
    ap.add_argument("--camera",      type=int, default=0,
                    help="Webcam index (default: 0)")
    ap.add_argument("--window-size", type=int, default=30,
                    help="Temporal voting window N (default: 30)")
    ap.add_argument("--t-min",       type=int, default=10,
                    help="Min frames before consensus (default: 10)")
    args = ap.parse_args()

    # ── Checks ───────────────────────────────────────────────────────────────
    if not os.path.exists(args.model):
        print(f"[ERROR] Keras model not found: '{args.model}'\n"
              "        Run:  python train.py   to train and save it first.")
        sys.exit(1)

    if not os.path.exists(args.cascade):
        print(f"[ERROR] Haar Cascade not found: '{args.cascade}'\n"
              "        Run:  python download_cascade.py   to download it.")
        sys.exit(1)

    # ── Detector (Haar Cascade + Keras CNN) ──────────────────────────────────
    detector = YOLODetector(model_path=args.model, cascade_path=args.cascade)

    # ── Tracker ──────────────────────────────────────────────────────────────
    tracker = MaskTracker(distance_threshold=80, hit_counter_max=15)

    # ── Temporal voter ───────────────────────────────────────────────────────
    voter = TemporalVoter(window_size=args.window_size, t_min=args.t_min)

    # ── MQTT publisher ───────────────────────────────────────────────────────
    publisher = MQTTPublisher(broker_host=args.broker, location="laptop-webcam")
    publisher.connect()
    publisher.start()

    # ── Webcam ───────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}")
        sys.exit(1)

    print(f"[INFO] Webcam opened (index {args.camera}). Press 'q' to quit.")

    fps_timer   = time.time()
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Empty frame — retrying …")
                continue

            frame_count += 1

            # ── Detection ────────────────────────────────────────────────────
            detections = detector.detect(frame)

            # ── Tracking ─────────────────────────────────────────────────────
            tracked_objects = tracker.update(detections)

            det_by_id = {}
            for obj in tracked_objects:
                if obj.last_detection is not None and obj.last_detection.data is not None:
                    det_by_id[obj.id] = obj.last_detection.data

            # ── Temporal voting ──────────────────────────────────────────────
            frame_compliant     = 0
            frame_non_compliant = 0

            for obj in tracked_objects:
                tid = obj.id
                raw = det_by_id.get(tid)

                if raw is not None:
                    class_id   = raw["class_id"]
                    confidence = raw["confidence"]
                else:
                    class_id   = None   # tracker alive, detector lost face
                    confidence = None

                consensus = voter.update(tid, class_id, confidence)

                if raw is not None:
                    draw_track(frame, raw["bbox"], raw["label"],
                               raw["confidence"], tid, consensus)

                if consensus == 0:
                    frame_compliant += 1
                elif consensus == 1:
                    frame_non_compliant += 1

            publisher.update_counts(frame_compliant, frame_non_compliant)

            # ── Overlays ─────────────────────────────────────────────────────
            elapsed = time.time() - fps_timer
            fps     = frame_count / elapsed if elapsed > 0 else 0
            ts      = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, f"FPS: {fps:.1f}   {ts}",
                        (8, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            total   = frame_compliant + frame_non_compliant
            pct     = f"{frame_compliant/total*100:.0f}%" if total else "-"
            summary = f"Compliance: {frame_compliant}/{total}  ({pct})"
            cv2.putText(frame, summary, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("MaskCam — Laptop Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        publisher.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
