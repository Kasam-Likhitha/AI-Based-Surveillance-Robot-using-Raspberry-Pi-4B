#!/usr/bin/env python3
"""AI surveillance robot: Raspberry Pi 4B, USB camera, YOLOv8 ONNX, HC-SR04, L298N."""

import cv2
import numpy as np
import threading
import time
import signal
from flask import Flask, Response, render_template_string
from gpiozero import DigitalOutputDevice, PWMOutputDevice, DistanceSensor

# Update this path if your ONNX model is stored elsewhere.
MODEL_PATH = "/home/likhitha/surveillance_robot/yolov8n_new.onnx"
CAMERA_INDEX = 0
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
YOLO_INPUT_SIZE = 640
CONFIDENCE_THRESHOLD = 0.45
NMS_THRESHOLD = 0.45
OBSTACLE_DISTANCE_CM = 25.0
MOTOR_SPEED = 0.55
WEB_HOST, WEB_PORT = "0.0.0.0", 8082

# BCM GPIO numbering: L298N
IN1, IN2, IN3, IN4 = 17, 27, 22, 23
ENA, ENB = 12, 13
# Ultrasonic, LED, active buzzer
TRIG, ECHO = 5, 6
LED_PIN, BUZZER_PIN = 19, 26

in1, in2 = DigitalOutputDevice(IN1), DigitalOutputDevice(IN2)
in3, in4 = DigitalOutputDevice(IN3), DigitalOutputDevice(IN4)
ena = PWMOutputDevice(ENA, frequency=1000)
enb = PWMOutputDevice(ENB, frequency=1000)
led = DigitalOutputDevice(LED_PIN)
buzzer = DigitalOutputDevice(BUZZER_PIN)
ultrasonic = DistanceSensor(echo=ECHO, trigger=TRIG, max_distance=3.0)

app = Flask(__name__)
frame_lock = threading.Lock()
status_lock = threading.Lock()
latest_frame = None
running = True
status = {"person": False, "distance_cm": None,
          "message": "Starting", "fps": 0.0}


def stop_motors():
    ena.value = 0
    enb.value = 0
    in1.off()
    in2.off()
    in3.off()
    in4.off()


def move_forward():
    in1.on()
    in2.off()
    in3.on()
    in4.off()
    ena.value = MOTOR_SPEED
    enb.value = MOTOR_SPEED


def load_model():
    net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    print("Loaded YOLO model:", MODEL_PATH)
    return net


def detect_person(net, frame):
    """For a common YOLOv8 COCO ONNX output: 84 values per prediction."""
    original_h, original_w = frame.shape[:2]
    resized = cv2.resize(frame, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
    blob = cv2.dnn.blobFromImage(
        resized, 1 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE),
        swapRB=True, crop=False
    )
    net.setInput(blob)
    output = net.forward()
    predictions = np.squeeze(output)

    if predictions.ndim != 2:
        raise RuntimeError(f"Unexpected YOLO output shape: {output.shape}")

    # Convert common [84, N] output to [N, 84].
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T

    boxes, scores = [], []
    for row in predictions:
        # YOLOv8 COCO: [cx, cy, w, h, 80 class scores].
        # Also accept YOLOv5-like [cx, cy, w, h, objectness, classes].
        if len(row) == 85:
            score = float(row[4] * row[5])  # person class = 0
        elif len(row) >= 84:
            score = float(row[4])           # YOLOv8 person class = 0
        else:
            continue

        if score < CONFIDENCE_THRESHOLD:
            continue

        cx, cy, bw, bh = map(float, row[:4])
        x = int((cx - bw / 2) * original_w / YOLO_INPUT_SIZE)
        y = int((cy - bh / 2) * original_h / YOLO_INPUT_SIZE)
        w = int(bw * original_w / YOLO_INPUT_SIZE)
        h = int(bh * original_h / YOLO_INPUT_SIZE)

        x = max(0, min(x, original_w - 1))
        y = max(0, min(y, original_h - 1))
        w = max(1, min(w, original_w - x))
        h = max(1, min(h, original_h - y))
        boxes.append([x, y, w, h])
        scores.append(score)

    person_found = False
    if boxes:
        indexes = cv2.dnn.NMSBoxes(
            boxes, scores, CONFIDENCE_THRESHOLD, NMS_THRESHOLD
        )
        for idx in np.array(indexes).flatten():
            x, y, w, h = boxes[int(idx)]
            person_found = True
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"PERSON {scores[int(idx)]:.2f}",
                        (x, max(25, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
    return frame, person_found


def read_distance_cm():
    try:
        return float(ultrasonic.distance * 100.0)
    except Exception as exc:
        print("Ultrasonic read error:", exc)
        return None


def update_outputs(person_found, distance_cm):
    if person_found:
        stop_motors()
        led.on()
        # Intermittent beeping for an active buzzer.
        if int(time.monotonic() * 2) % 2 == 0:
            buzzer.on()
        else:
            buzzer.off()
        message = "PERSON DETECTED - ROBOT STOPPED"
    elif distance_cm is not None and distance_cm <= OBSTACLE_DISTANCE_CM:
        stop_motors()
        led.off()
        buzzer.off()
        message = "OBSTACLE DETECTED - ROBOT STOPPED"
    else:
        move_forward()
        led.off()
        buzzer.off()
        message = "PATROLLING - NO PERSON DETECTED"

    with status_lock:
        status["person"] = person_found
        status["distance_cm"] = distance_cm
        status["message"] = message


def camera_worker():
    global latest_frame
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not camera.isOpened():
        print("ERROR: USB camera could not be opened.")
        stop_motors()
        with status_lock:
            status["message"] = "ERROR: USB camera not found"
        return

    try:
        net = load_model()
    except Exception as exc:
        print("ERROR loading ONNX model:", exc)
        stop_motors()
        with status_lock:
            status["message"] = "ERROR: YOLO model could not load"
        camera.release()
        return

    previous = time.monotonic()
    while running:
        ok, frame = camera.read()
        if not ok:
            stop_motors()
            time.sleep(0.1)
            continue

        try:
            frame, person_found = detect_person(net, frame)
        except Exception as exc:
            print("Detection error:", exc)
            stop_motors()
            with status_lock:
                status["message"] = "ERROR: Detection failed"
            continue

        distance_cm = read_distance_cm()
        update_outputs(person_found, distance_cm)

        now = time.monotonic()
        fps = 1.0 / max(now - previous, 0.0001)
        previous = now
        with status_lock:
            message = status["message"]
            status["fps"] = fps

        distance_label = (
            f"{distance_cm:.1f} cm" if distance_cm is not None
            else "Unavailable"
        )
        cv2.putText(frame, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255) if person_found else (255, 200, 0), 2)
        cv2.putText(frame, f"Distance: {distance_label} | FPS: {fps:.1f}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        with frame_lock:
            latest_frame = frame.copy()

    camera.release()


HTML_PAGE = """
<!doctype html><html><head><title>AI Surveillance Robot</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Arial;background:#101820;color:white;text-align:center;margin:20px}
img{width:min(95%,900px);border:2px solid #42d392;border-radius:8px}
.info{margin:12px auto;padding:12px;max-width:900px;background:#263746;border-radius:8px}
</style></head><body>
<h2>AI-Based Surveillance Robot</h2>
<p>Live USB camera feed with YOLOv8 person detection</p>
<img src="/video_feed" alt="Live camera feed">
<div class="info">
<p>Person detected: <b>{{person}}</b></p>
<p>Robot status: <b>{{message}}</b></p>
<p>Ultrasonic distance: <b>{{distance}}</b></p>
<p>Detection FPS: <b>{{fps}}</b></p>
</div></body></html>
"""


@app.route("/")
def home():
    with status_lock:
        current = dict(status)
    distance = (f"{current['distance_cm']:.1f} cm"
                if current["distance_cm"] is not None else "Unavailable")
    return render_template_string(
        HTML_PAGE,
        person="YES" if current["person"] else "NO",
        message=current["message"],
        distance=distance,
        fps=f"{current['fps']:.1f}"
    )


def video_frames():
    while running:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is None:
            time.sleep(0.05)
            continue
        ok, encoded = cv2.imencode(".jpg", frame)
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                   encoded.tobytes() + b"\r\n")


@app.route("/video_feed")
def video_feed():
    return Response(video_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


def shutdown_handler(signum=None, frame=None):
    global running
    running = False
    stop_motors()
    led.off()
    buzzer.off()


signal.signal(signal.SIGINT, shutdown_handler)
signal.signal(signal.SIGTERM, shutdown_handler)

if __name__ == "__main__":
    print(f"Dashboard: http://<PI-IP-ADDRESS>:{WEB_PORT}")
    worker = threading.Thread(target=camera_worker, daemon=True)
    worker.start()
    try:
        app.run(host=WEB_HOST, port=WEB_PORT, threaded=True,
                use_reloader=False)
    finally:
        shutdown_handler()
        stop_motors()
        led.off()
        buzzer.off()
        worker.join(timeout=2)
        ultrasonic.close()
        for device in (in1, in2, in3, in4, ena, enb, led, buzzer):
            device.close()
        print("Robot stopped safely.")
