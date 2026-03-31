"""
dashboard.py
Run:
    streamlit run dashboard.py
"""

import json
import time
import threading
from collections import deque
from datetime import datetime
from queue import Queue

import streamlit as st
import pandas as pd
import paho.mqtt.client as mqtt

# ── Config ──────────────────────────────────────────────────────────────────
BROKER_HOST  = "localhost"
BROKER_PORT  = 1883
TOPIC_FILTER = "telemetry/+/compliance"
MAX_HISTORY  = 500

# ── Session State Init (PERSISTENT) ─────────────────────────────────────────
if "initialized" not in st.session_state:
    st.session_state.initialized = True

    # persistent storage
    st.session_state.records = deque(maxlen=MAX_HISTORY)
    st.session_state.devices = {}

    # queues (CRITICAL FIX)
    st.session_state.mqtt_queue = Queue()
    st.session_state.status_queue = Queue()

    st.session_state.mqtt_ok = False
    st.session_state.thread_started = False

# ── MQTT CALLBACK ───────────────────────────────────────────────────────────
def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
        userdata.put(payload)   # push into queue
    except Exception:
        pass

# ── MQTT THREAD ─────────────────────────────────────────────────────────────
def start_mqtt(mqtt_queue, status_queue):
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        userdata=mqtt_queue
    )
    client.on_message = on_message

    try:
        client.connect(BROKER_HOST, BROKER_PORT, keepalive=60)
        client.subscribe(TOPIC_FILTER)

        status_queue.put(True)
        print("[MQTT] Connected and listening...")

        client.loop_forever()   # 🔥 stable listener

    except Exception as e:
        print("[MQTT ERROR]", e)
        status_queue.put(False)

# ── START THREAD ONLY ONCE ──────────────────────────────────────────────────
if not st.session_state.thread_started:
    st.session_state.thread_started = True

    threading.Thread(
        target=start_mqtt,
        args=(st.session_state.mqtt_queue, st.session_state.status_queue),
        daemon=True
    ).start()

# ── UI SETUP ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="MaskCam Dashboard", layout="wide")
st.title("🎭 MaskCam — Compliance Monitoring Dashboard")

# ── UPDATE CONNECTION STATUS ────────────────────────────────────────────────
while not st.session_state.status_queue.empty():
    st.session_state.mqtt_ok = st.session_state.status_queue.get()

col_status, col_thresh = st.columns([3, 1])

with col_status:
    if st.session_state.mqtt_ok:
        st.success(f"Connected to MQTT broker at {BROKER_HOST}:{BROKER_PORT}")
    else:
        st.warning("Waiting for MQTT connection...")

with col_thresh:
    threshold = st.slider("Alert threshold (%)", 0, 100, 80)

st.divider()

# ── PROCESS INCOMING DATA ───────────────────────────────────────────────────
while not st.session_state.mqtt_queue.empty():
    payload = st.session_state.mqtt_queue.get()

    st.session_state.records.append(payload)
    st.session_state.devices[payload["device_id"]] = payload["timestamp"]

snapshot = list(st.session_state.records)

# ── DASHBOARD ───────────────────────────────────────────────────────────────
if snapshot:
    latest = snapshot[-1]

    total_c  = sum(r["compliant_count"] for r in snapshot)
    total_nc = sum(r["non_compliant_count"] for r in snapshot)
    total    = total_c + total_nc

    overall_pct = round(total_c / total * 100, 1) if total else 0.0
    live_rate   = latest["compliance_rate"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live Compliance", f"{live_rate}%")
    m2.metric("Overall Compliance", f"{overall_pct}%")
    m3.metric("Total Compliant", total_c)
    m4.metric("Total Non-Compliant", total_nc)

    if live_rate < threshold:
        st.error(f"⚠️ Compliance below threshold! ({live_rate}% < {threshold}%)")

    # ── Chart ───────────────────────────────────────────────────────────────
    st.subheader("Compliance Over Time")

    df = pd.DataFrame(snapshot)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")

    mode = st.radio("Aggregate by", ["Raw", "Hour", "Day"], horizontal=True)

    if mode == "Hour":
        df = df["compliance_rate"].resample("1H").mean()
    elif mode == "Day":
        df = df["compliance_rate"].resample("1D").mean()
    else:
        df = df["compliance_rate"]

    st.line_chart(df)

    # ── Device Health ───────────────────────────────────────────────────────
    st.subheader("Device Health")

    now = datetime.utcnow()
    rows = []

    for dev, ts in st.session_state.devices.items():
        try:
            parsed = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
            lag = (now - parsed).total_seconds()
            status = "🟢 Online" if lag < 15 else "🔴 Offline"
        except:
            status = "⚠️ Invalid"

        rows.append({
            "Device ID": dev,
            "Last Seen": ts,
            "Status": status
        })

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

else:
    st.info("Waiting for telemetry data...")

# ── AUTO REFRESH (SAFE) ─────────────────────────────────────────────────────
time.sleep(2)
st.rerun()