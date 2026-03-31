# MaskCam — Laptop Webcam Edition

Full implementation of the paper's pipeline on a standard laptop webcam.
No Jetson Nano, DeepStream, or TensorRT required.

## What maps to what

| Paper component          | Laptop replacement                          |
|--------------------------|---------------------------------------------|
| Jetson Nano + IMX477     | Laptop webcam (OpenCV VideoCapture)         |
| NVIDIA DeepStream        | OpenCV DNN backend (CPU)                    |
| TensorRT FP16 engine     | YOLOv4-tiny .weights loaded via cv2.dnn     |
| Norfair tracker          | Same library — no change needed             |
| Temporal voting algo     | Identical Python implementation             |
| MQTT telemetry           | paho-mqtt to local/remote broker            |
| Streamlit GUI            | Same — run locally on your machine          |

---

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Get the YOLOv4-tiny mask-trained model

You need two files trained on a face-mask dataset:

- `yolov4-tiny-mask.weights`
- `yolov4-tiny-mask.cfg`

**Option A — use a pre-trained mask model (recommended)**
Download from the public MaskCam repository:
```
https://github.com/bdtinc/maskcam/tree/main/models
```
Place both files in the project root (`maskcam_laptop/`).

**Option B — train your own**
Use the Darknet framework with a face-mask dataset
(e.g. the Kaggle Face Mask Detection dataset) and export
`yolov4-tiny-mask.weights` + the matching `.cfg`.

---

## 3. (Optional) Start a local MQTT broker

Install Mosquitto:
```bash
# Ubuntu/Debian
sudo apt install mosquitto mosquitto-clients

# macOS
brew install mosquitto
```
Start it:
```bash
mosquitto -v
```
If you skip this step the detector still runs — telemetry payloads
are just printed to the console instead of being published.

---

## 4. Run the detector

```bash
cd maskcam_laptop
python main.py --weights yolov4-tiny-mask.weights \
               --config  yolov4-tiny-mask.cfg \
               --broker  localhost \
               --camera  0
```

| Flag            | Default              | Description                          |
|-----------------|----------------------|--------------------------------------|
| `--weights`     | yolov4-tiny-mask.weights | Path to model weights            |
| `--config`      | yolov4-tiny-mask.cfg | Path to Darknet config               |
| `--broker`      | localhost            | MQTT broker host                     |
| `--camera`      | 0                    | Webcam index (0 = built-in)          |
| `--window-size` | 30                   | Temporal voting buffer N             |
| `--t-min`       | 10                   | Min frames before consensus locks    |

Press **q** in the video window to quit.

---

## 5. Run the dashboard (separate terminal)

```bash
cd maskcam_laptop
streamlit run dashboard/dashboard.py
```

Open your browser at `http://localhost:8501`.

The dashboard subscribes to the same MQTT broker and shows:
- Live compliance rate
- Rolling time-series chart
- Per-device health status
- Configurable alert threshold

---

## Project structure

```
maskcam_laptop/
├── main.py                      ← entry point
├── requirements.txt
├── detection/
│   └── detector.py              ← YOLOv4-tiny via OpenCV DNN
├── tracking/
│   └── tracker.py               ← Norfair wrapper
├── voting/
│   └── voter.py                 ← temporal voting algorithm
├── telemetry/
│   └── mqtt_publisher.py        ← MQTT JSON payloads
└── dashboard/
    └── dashboard.py             ← Streamlit web GUI
```
