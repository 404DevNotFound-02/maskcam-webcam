"""
mqtt_publisher.py
Lightweight MQTT telemetry — Section V-A of the paper.

Publishes a JSON payload every PUBLISH_INTERVAL seconds to:
    telemetry/{device_id}/compliance

Payload fields:
    timestamp, device_id, location, compliant_count, non_compliant_count,
    compliance_rate
"""

import json
import time
import threading
import uuid
import paho.mqtt.client as mqtt


PUBLISH_INTERVAL = 5   # seconds — matches paper description


class MQTTPublisher:
    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883,
                 device_id: str = None, location: str = "webcam-node"):
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.device_id   = device_id or str(uuid.uuid4())[:8]
        self.location    = location
        self.topic       = f"telemetry/{self.device_id}/compliance"

        self._compliant     = 0
        self._non_compliant = 0
        self._lock          = threading.Lock()
        self._running       = False
        self._thread        = None

        self._client = mqtt.Client(client_id=self.device_id)
        self._client.on_connect = self._on_connect
        self._connected = False

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self._connected = True
            print(f"[MQTT] Connected to broker at {self.broker_host}:{self.broker_port}")
        else:
            print(f"[MQTT] Connection failed, rc={rc}. Running in offline mode.")

    def connect(self):
        try:
            self._client.connect(self.broker_host, self.broker_port, keepalive=60)
            self._client.loop_start()
        except Exception as e:
            print(f"[MQTT] Could not reach broker: {e}. Telemetry will print to console only.")

    def update_counts(self, compliant: int, non_compliant: int):
        """Called every frame with the current interval's tallies."""
        with self._lock:
            self._compliant     += compliant
            self._non_compliant += non_compliant

    def _build_payload(self):
        with self._lock:
            c  = self._compliant
            nc = self._non_compliant
            total = c + nc
            rate  = round(c / total * 100, 1) if total > 0 else 0.0
            # Reset interval counters
            self._compliant     = 0
            self._non_compliant = 0

        return {
            "timestamp":         time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device_id":         self.device_id,
            "location":          self.location,
            "compliant_count":   c,
            "non_compliant_count": nc,
            "compliance_rate":   rate,
        }

    def _publish_loop(self):
        while self._running:
            time.sleep(PUBLISH_INTERVAL)
            payload = self._build_payload()
            msg = json.dumps(payload)
            print(f"[MQTT] {self.topic} → {msg}")
            if self._connected:
                self._client.publish(self.topic, msg, qos=1)

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._publish_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._client.loop_stop()
        self._client.disconnect()
