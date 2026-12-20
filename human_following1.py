import cv2
import json
import math
import os
import secrets
import socket
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# HUMAN FOLLOWING ROBOT
# ============================================================

# CAMERA
CAMERA_URL = "http://192.168.1.2:4747/video"
ROTATE_CLOCKWISE = True
MIRROR = False
CAMERA_STALE_SECONDS = 0.70
CAMERA_RECONNECT_SECONDS = 0.40

# WEMOS
WEMOS_IP = "192.168.1.7"
UDP_PORT = 4210
COMMAND_INTERVAL = 0.08
COMMAND_TIMEOUT = 0.50
WEMOS_TIMEOUT = 1.50
PING_INTERVAL = 0.40

# YOLO
MODEL_NAME = "yolo11n.pt"
DETECTION_CONFIDENCE = 0.18
MAX_DETECTIONS = 30
CUDA_IMAGE_SIZE = 640
CPU_IMAGE_SIZE = 416
MIN_PERSON_HEIGHT_FRACTION = 0.008
AUTO_SELECT_CONFIRM_FRAMES = 3

# ============================================================
# MOTOR CALIBRATION
# ============================================================

BASE_LEFT_SPEED = 100
BASE_RIGHT_SPEED = 104
BASE_REFERENCE = 102.0

MAX_SPEED = 145
MIN_FORWARD = 50

LEFT_SPEED_TRIM = -2
RIGHT_SPEED_TRIM = 2

# Person on RIGHT = left motor faster.
# Person on LEFT = right motor faster.
STEERING_SIGN = 1.0

# STEERING
TURN_START_ERROR = 0.025
TURN_RELEASE_ERROR = 0.018

STEERING_GAIN = 68.0
STEERING_CURVE_GAIN = 15.0
MAX_STEERING = 42.0

STEERING_FILTER_SECONDS = 0.22
MAX_STEERING_CHANGE_PER_SECOND = 145.0

# MOTOR SMOOTHING
OUTPUT_FILTER = 0.42
ACCELERATION_RATE = 125.0
DECELERATION_RATE = 190.0

# DISTANCE
STOP_DISTANCE = 0.89
RESUME_DISTANCE = 0.84

# TRACKING
PREDICTED_DRIVE_SECONDS = 0.75
MAX_PREDICTED_SPEED = 48
FLOW_MAX_SHIFT_FRACTION = 0.30

# LOST-TARGET RECOVERY
LOST_TURN_SPEED = 32
LOST_TURN_DURATION = 0.90
LOST_TURN_RAMP_SECONDS = 0.20
LOST_TURN_RATE = 240.0

# RECORDING
RECORD_VIDEO = True
VIDEO_FPS = 20
WINDOW_NAME = "HUMAN FOLLOWING"


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def box_center(box):
    return (
        (box[0] + box[2]) * 0.5,
        (box[1] + box[3]) * 0.5
    )


def box_area(box):
    return (
        max(0.0, box[2] - box[0])
        * max(0.0, box[3] - box[1])
    )


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])

    intersection = (
        max(0.0, x2 - x1) * max(0.0, y2 - y1)
    )

    union = box_area(a) + box_area(b) - intersection

    return intersection / union if union > 0 else 0.0


def next_video_name():
    number = 1

    while Path(f"video{number}.mp4").exists():
        number += 1

    return f"video{number}.mp4"


# ============================================================
# CAMERA
# ============================================================

class CameraReader:

    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.frame = None
        self.frame_number = 0
        self.timestamp = 0.0

        self.status = "CONNECTING"

        self.thread = threading.Thread(
            target=self._run,
            name="camera-reader",
            daemon=True
        )

    def start(self):
        self.thread.start()

    def latest(self):
        with self.lock:
            frame = (
                None if self.frame is None
                else self.frame.copy()
            )

            return frame, self.frame_number

    def age(self):
        with self.lock:
            if self.timestamp == 0:
                return float("inf")

            return time.monotonic() - self.timestamp

    def _run(self):
        while not self.stop_event.is_set():

            cap = cv2.VideoCapture(CAMERA_URL)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                self.status = "CAMERA UNAVAILABLE"
                cap.release()
                self.stop_event.wait(1.0)
                continue

            self.status = "CAMERA CONNECTED"

            while not self.stop_event.is_set():

                ok, frame = cap.read()

                if not ok or frame is None:
                    self.status = "CAMERA INTERRUPTED"
                    break

                if ROTATE_CLOCKWISE:
                    frame = cv2.rotate(
                        frame,
                        cv2.ROTATE_90_CLOCKWISE
                    )

                if MIRROR:
                    frame = cv2.flip(frame, 1)

                with self.lock:
                    self.frame = frame
                    self.frame_number += 1
                    self.timestamp = time.monotonic()

            cap.release()
            self.stop_event.wait(CAMERA_RECONNECT_SECONDS)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)


# ============================================================
# WEMOS MOTOR COMMUNICATION
# ============================================================

class MotorLink:

    def __init__(self):

        self.sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.sock.settimeout(0.01)

        self.address = (WEMOS_IP, UDP_PORT)

        self.sid = secrets.token_hex(6)
        self.sequence = 0

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.left = 0
        self.right = 0

        self.last_update = time.monotonic()
        self.last_reply = 0.0

        self.thread = threading.Thread(
            target=self._run,
            name="wemos-udp",
            daemon=True
        )

        self.thread.start()

    def _send(self, command, left=0, right=0):

        self.sequence += 1

        packet = {
            "cmd": command,
            "sid": self.sid,
            "seq": self.sequence
        }

        if command == "DRIVE":
            packet["left"] = int(left)
            packet["right"] = int(right)

        try:
            self.sock.sendto(
                json.dumps(
                    packet,
                    separators=(",", ":")
                ).encode("utf-8"),
                self.address
            )

        except OSError as exc:
            print(f"Wemos UDP send failed: {exc}")

    def drive(self, left, right):

        with self.lock:
            self.left = int(
                clamp(left, -MAX_SPEED, MAX_SPEED)
            )

            self.right = int(
                clamp(right, -MAX_SPEED, MAX_SPEED)
            )

            self.last_update = time.monotonic()

    def stop(self):

        with self.lock:
            self.left = 0
            self.right = 0
            self.last_update = time.monotonic()

    def is_connected(self):

        return (
            self.last_reply > 0
            and time.monotonic() - self.last_reply
            < WEMOS_TIMEOUT
        )

    def _run(self):

        last_command = 0.0
        last_ping = 0.0

        while not self.stop_event.is_set():

            now = time.monotonic()

            try:
                data, address = self.sock.recvfrom(1024)

                reply = json.loads(
                    data.decode("utf-8", errors="ignore")
                )

                if (
                    address[0] == WEMOS_IP
                    and reply.get("sid") == self.sid
                ):
                    self.last_reply = time.monotonic()

            except socket.timeout:
                pass

            except (OSError, json.JSONDecodeError):
                pass

            with self.lock:
                left = self.left
                right = self.right

                expired = (
                    now - self.last_update > COMMAND_TIMEOUT
                )

            if expired:
                left = 0
                right = 0

            if now - last_command >= COMMAND_INTERVAL:

                if left == 0 and right == 0:
                    self._send("STOP")
                else:
                    self._send("DRIVE", left, right)

                last_command = now

            if now - last_ping >= PING_INTERVAL:
                self._send("PING")
                last_ping = now

            self.stop_event.wait(0.005)

        self._send("STOP")
        time.sleep(0.03)
        self.sock.close()

    def close(self):

        self.stop()
        time.sleep(0.12)

        self.stop_event.set()
        self.thread.join(timeout=1.0)


# ============================================================
# YOLO
# ============================================================

def load_model():

    if torch.cuda.is_available():

        torch.backends.cudnn.benchmark = True

        device = "0"
        image_size = CUDA_IMAGE_SIZE

        print(
            f"Using CUDA: {torch.cuda.get_device_name(0)}"
        )

    else:

        device = "cpu"
        image_size = CPU_IMAGE_SIZE

        torch.set_num_threads(
            max(1, min(8, os.cpu_count() or 4))
        )

        print("CUDA unavailable; using CPU")

    return YOLO(MODEL_NAME), device, image_size


def detect_people(model, device, image_size, frame):

    frame_h, frame_w = frame.shape[:2]

    def collect(results):

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for item in result.boxes:

                raw = item.xyxy[0].detach().cpu().numpy()

                x1, y1, x2, y2 = [
                    int(round(v)) for v in raw
                ]

                x1 = max(0, x1)
                x2 = min(frame_w, x2)
                y1 = max(0, y1)
                y2 = min(frame_h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue

                height_fraction = (y2 - y1) / frame_h

                # Accept close and partially cropped people.
                if height_fraction < MIN_PERSON_HEIGHT_FRACTION:
                    continue

                detections.append({

                    "box": (x1, y1, x2, y2),

                    "center": (
                        (x1 + x2) * 0.5,
                        (y1 + y2) * 0.5
                    ),

                    "height": height_fraction,

                    "confidence": float(
                        item.conf[0].detach().cpu()
                    ),

                    "predicted": False
                })

        return detections

    results = model.predict(
        source=frame,
        classes=[0],
        conf=DETECTION_CONFIDENCE,
        imgsz=image_size,
        max_det=MAX_DETECTIONS,
        device=device,
        verbose=False
    )

    detections = collect(results)

    # Higher-resolution close-up fallback.
    # Only runs when the normal detection pass finds nobody.
    if not detections:

        fallback_size = (
            800 if device != "cpu"
            else 512
        )

        fallback_results = model.predict(
            source=frame,
            classes=[0],
            conf=0.12,
            imgsz=fallback_size,
            max_det=MAX_DETECTIONS,
            device=device,
            augment=(device != "cpu"),
            verbose=False
        )

        detections = collect(fallback_results)

    return detections


# ============================================================
# PERSON TRACKER
# ============================================================

class PersonTracker:

    def __init__(self):

        self.box = None
        self.center = None

        self.confidence = 0.0

        self.histogram = None
        self.reference_histogram = None

        self.last_seen = 0.0
        self.last_update = 0.0

        self.previous_gray = None

        self.velocity = np.zeros(2, dtype=np.float32)

        self.visible = False

        # Automatic startup selection.
        self.acquire_box = None
        self.acquire_histogram = None
        self.acquire_count = 0

    def _clear_acquisition(self):

        self.acquire_box = None
        self.acquire_histogram = None
        self.acquire_count = 0

    def _histogram(self, frame, box):

        frame_h, frame_w = frame.shape[:2]

        x1, y1, x2, y2 = [
            int(round(v)) for v in box
        ]

        x1 = max(0, x1)
        x2 = min(frame_w, x2)

        y1 = max(0, y1)
        y2 = min(frame_h, y2)

        width = x2 - x1
        height = y2 - y1

        if width < 12 or height < 18:
            return None

        crop = frame[
            y1 + int(height * 0.08):
            y1 + int(height * 0.88),

            x1 + int(width * 0.18):
            x1 + int(width * 0.82)
        ]

        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2HSV
        )

        hist = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [20, 8],
            [0, 180, 0, 256]
        )

        cv2.normalize(
            hist,
            hist,
            alpha=1.0,
            norm_type=cv2.NORM_L1
        )

        return hist

    @staticmethod
    def _hist_distance(first, second):

        if first is None or second is None:
            return 0.50

        return float(
            cv2.compareHist(
                first,
                second,
                cv2.HISTCMP_BHATTACHARYYA
            )
        )

    def _appearance_distance(self, candidate_hist):

        if candidate_hist is None:
            return 0.65

        adaptive = self._hist_distance(
            self.histogram,
            candidate_hist
        )

        reference = self._hist_distance(
            self.reference_histogram,
            candidate_hist
        )

        return 0.65 * adaptive + 0.35 * reference

    def _flow_prediction(self, gray):

        if self.box is None or self.previous_gray is None:
            return None, 0.0

        frame_h, frame_w = gray.shape[:2]

        x1, y1, x2, y2 = [
            int(round(v)) for v in self.box
        ]

        width = x2 - x1
        height = y2 - y1

        if width < 18 or height < 24:
            return None, 0.0

        left = max(0, x1 + int(width * 0.12))
        right = min(frame_w, x2 - int(width * 0.12))

        top = max(0, y1 + int(height * 0.08))
        bottom = min(frame_h, y2 - int(height * 0.08))

        if right - left < 10 or bottom - top < 10:
            return None, 0.0

        mask = np.zeros(
            (frame_h, frame_w),
            dtype=np.uint8
        )

        mask[top:bottom, left:right] = 255

        points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=100,
            qualityLevel=0.012,
            minDistance=4,
            mask=mask,
            blockSize=5
        )

        if points is None or len(points) < 6:
            return None, 0.0

        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            points,
            None,
            winSize=(25, 25),
            maxLevel=3
        )

        if moved is None or status is None:
            return None, 0.0

        valid = status.reshape(-1) == 1

        old_points = points[valid].reshape(-1, 2)
        new_points = moved[valid].reshape(-1, 2)

        if len(old_points) < 6:
            return None, 0.0

        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.previous_gray,
            new_points.reshape(-1, 1, 2),
            None,
            winSize=(25, 25),
            maxLevel=3
        )

        if returned is not None and back_status is not None:

            fb_error = np.linalg.norm(
                returned.reshape(-1, 2) - old_points,
                axis=1
            )

            good = (
                (back_status.reshape(-1) == 1)
                & (fb_error < 2.0)
            )

            old_points = old_points[good]
            new_points = new_points[good]

        if len(old_points) < 5:
            return None, 0.0

        displacement = new_points - old_points

        median_dx, median_dy = np.median(
            displacement,
            axis=0
        )

        residual = np.linalg.norm(
            displacement - np.array([median_dx, median_dy]),
            axis=1
        )

        mad = float(np.median(residual))

        inliers = residual <= max(2.5, 2.8 * mad)

        if int(np.count_nonzero(inliers)) < 5:
            return None, 0.0

        dx, dy = np.median(
            displacement[inliers],
            axis=0
        )

        shift = math.hypot(float(dx), float(dy))

        if shift > math.hypot(frame_w, frame_h) * FLOW_MAX_SHIFT_FRACTION:
            return None, 0.0

        predicted = (
            self.box[0] + float(dx),
            self.box[1] + float(dy),
            self.box[2] + float(dx),
            self.box[3] + float(dy)
        )

        quality = min(
            1.0,
            int(np.count_nonzero(inliers)) / 24.0
        )

        return predicted, quality

    def _start_target(self, detections, frame):

        if not detections:
            self._clear_acquisition()
            self.visible = False
            return None

        frame_h, frame_w = frame.shape[:2]

        frame_diagonal = max(
            1.0,
            math.hypot(frame_w, frame_h)
        )

        # Select the largest visible person.
        # Centre position and confidence break close ties.
        def priority(detection):

            cx, cy = detection["center"]

            centre_offset = math.hypot(
                cx - frame_w * 0.5,
                cy - frame_h * 0.5
            ) / frame_diagonal

            return (
                1.40 * detection["height"]
                + 0.20 * detection["confidence"]
                - 0.08 * centre_offset
            )

        if self.acquire_box is None:

            candidate = max(
                detections,
                key=priority
            )

            self.acquire_box = tuple(
                float(v) for v in candidate["box"]
            )

            self.acquire_histogram = self._histogram(
                frame,
                self.acquire_box
            )

            self.acquire_count = 1
            self.visible = False

            return None

        previous_center = box_center(
            self.acquire_box
        )

        previous_diagonal = max(
            30.0,
            math.hypot(
                self.acquire_box[2] - self.acquire_box[0],
                self.acquire_box[3] - self.acquire_box[1]
            )
        )

        best = None
        best_hist = None
        best_score = float("inf")

        for detection in detections:

            candidate_box = detection["box"]
            candidate_center = detection["center"]

            distance = math.hypot(
                candidate_center[0] - previous_center[0],
                candidate_center[1] - previous_center[1]
            )

            overlap = box_iou(
                self.acquire_box,
                candidate_box
            )

            candidate_hist = self._histogram(
                frame,
                candidate_box
            )

            appearance = self._hist_distance(
                self.acquire_histogram,
                candidate_hist
            )

            gate = max(
                45.0,
                previous_diagonal * 0.85
            )

            if distance > gate and overlap < 0.08:
                continue

            if appearance > 0.72 and overlap < 0.20:
                continue

            score = (
                0.48 * min(1.0, distance / gate)
                + 0.32 * (1.0 - overlap)
                + 0.20 * min(1.0, appearance)
            )

            if score < best_score:
                best = detection
                best_hist = candidate_hist
                best_score = score

        if best is None:

            candidate = max(
                detections,
                key=priority
            )

            self.acquire_box = tuple(
                float(v) for v in candidate["box"]
            )

            self.acquire_histogram = self._histogram(
                frame,
                self.acquire_box
            )

            self.acquire_count = 1
            self.visible = False

            return None

        self.acquire_box = tuple(
            float(v) for v in best["box"]
        )

        if best_hist is not None:

            if self.acquire_histogram is None:
                self.acquire_histogram = best_hist.copy()

            else:
                cv2.addWeighted(
                    self.acquire_histogram,
                    0.90,
                    best_hist,
                    0.10,
                    0.0,
                    self.acquire_histogram
                )

        self.acquire_count += 1
        self.visible = False

        if self.acquire_count < AUTO_SELECT_CONFIRM_FRAMES:
            return None

        selected = best

        self.box = tuple(
            float(v) for v in selected["box"]
        )

        self.center = selected["center"]
        self.confidence = selected["confidence"]

        self.histogram = self._histogram(
            frame,
            self.box
        )

        self.reference_histogram = (
            None if self.histogram is None
            else self.histogram.copy()
        )

        self.last_seen = time.monotonic()

        self.velocity[:] = 0
        self.visible = True

        self._clear_acquisition()

        return selected

    def update(self, detections, frame):

        now = time.monotonic()

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        frame_h, frame_w = frame.shape[:2]

        dt = (
            clamp(now - self.last_update, 0.02, 0.60)
            if self.last_update else 0.05
        )

        lost_age = (
            now - self.last_seen
            if self.last_seen else float("inf")
        )

        if self.box is None:

            selected = self._start_target(
                detections,
                frame
            )

            self.previous_gray = gray
            self.last_update = now

            return selected, self.box, self.visible, 0.0

        previous_box = self.box
        previous_center = box_center(previous_box)

        flow_box, flow_quality = self._flow_prediction(gray)

        if flow_box is not None and flow_quality >= 0.18:
            predicted_box = flow_box

        else:

            self.velocity *= 0.78

            predicted_box = (
                previous_box[0] + float(self.velocity[0]) * dt,
                previous_box[1] + float(self.velocity[1]) * dt,
                previous_box[2] + float(self.velocity[0]) * dt,
                previous_box[3] + float(self.velocity[1]) * dt
            )

        predicted_center = box_center(
            predicted_box
        )

        target_diagonal = max(
            35.0,
            math.hypot(
                predicted_box[2] - predicted_box[0],
                predicted_box[3] - predicted_box[1]
            )
        )

        speed = float(
            np.linalg.norm(self.velocity)
        )

        distance_gate = max(
            50.0,
            target_diagonal * 0.55
            + min(
                speed * dt * 1.25,
                target_diagonal * 0.70
            )
        )

        predicted_area = max(
            1.0,
            box_area(predicted_box)
        )

        best = None
        best_hist = None
        best_score = float("inf")

        for detection in detections:

            candidate = detection["box"]
            candidate_center = detection["center"]

            distance = math.hypot(
                candidate_center[0] - predicted_center[0],
                candidate_center[1] - predicted_center[1]
            )

            overlap = box_iou(
                predicted_box,
                candidate
            )

            size_change = abs(
                math.log(
                    max(1.0, box_area(candidate)) / predicted_area
                )
            )

            candidate_hist = self._histogram(
                frame,
                candidate
            )

            appearance = self._appearance_distance(
                candidate_hist
            )

            # Allow larger box changes as the person approaches the camera.
            if size_change > 3.4:
                continue

            near_motion = (
                distance <= distance_gate * 1.35
                or overlap >= 0.08
            )

            strong_identity = (
                candidate_hist is not None
                and appearance < 0.34
            )

            if appearance > 0.70 and overlap < 0.08:
                continue

            if not near_motion and not strong_identity:
                continue

            if distance > distance_gate * 2.8 and appearance > 0.24:
                continue

            distance_score = min(
                1.0,
                distance / max(1.0, distance_gate)
            )

            size_score = min(
                1.0,
                size_change / 1.8
            )

            score = (
                0.36 * distance_score
                + 0.27 * (1.0 - overlap)
                + 0.17 * size_score
                + 0.20 * min(1.0, appearance)
                - 0.035 * detection["confidence"]
            )

            if score < best_score:
                best = detection
                best_hist = candidate_hist
                best_score = score

        if best is not None and best_score <= 0.82:

            measured_velocity = np.array([
                (
                    best["center"][0] - previous_center[0]
                ) / dt,

                (
                    best["center"][1] - previous_center[1]
                ) / dt
            ], dtype=np.float32)

            velocity_limit = (
                math.hypot(frame_w, frame_h) * 1.35
            )

            measured_speed = float(
                np.linalg.norm(measured_velocity)
            )

            if measured_speed > velocity_limit:
                measured_velocity *= (
                    velocity_limit / measured_speed
                )

            self.velocity = (
                0.55 * self.velocity
                + 0.45 * measured_velocity
            )

            self.box = tuple(
                float(v) for v in best["box"]
            )

            self.center = best["center"]
            self.confidence = best["confidence"]

            self.last_seen = now
            self.visible = True

            if best_hist is not None:

                if self.histogram is None:
                    self.histogram = best_hist.copy()

                else:
                    cv2.addWeighted(
                        self.histogram,
                        0.985,
                        best_hist,
                        0.015,
                        0.0,
                        self.histogram
                    )

            result = best

        else:

            self.box = predicted_box
            self.center = predicted_center

            self.visible = False
            result = None

            cx, cy = self.center

            inside_frame = (
                -target_diagonal * 0.25 <= cx
                < frame_w + target_diagonal * 0.25

                and

                -target_diagonal * 0.25 <= cy
                < frame_h + target_diagonal * 0.25
            )

            if (
                flow_box is not None
                and flow_quality >= 0.28
                and lost_age <= PREDICTED_DRIVE_SECONDS
                and inside_frame
            ):

                x1, y1, x2, y2 = predicted_box

                result = {

                    "box": tuple(
                        int(round(v)) for v in predicted_box
                    ),

                    "center": predicted_center,

                    "height": max(
                        0.0,
                        y2 - y1
                    ) / frame_h,

                    "confidence": (
                        self.confidence * flow_quality
                    ),

                    "predicted": True
                }

        self.previous_gray = gray
        self.last_update = now

        lost_age = (
            now - self.last_seen
            if self.last_seen else float("inf")
        )

        return result, self.box, self.visible, lost_age

    def reset(self):

        self.box = None
        self.center = None

        self.confidence = 0.0

        self.histogram = None
        self.reference_histogram = None

        self.last_seen = 0.0
        self.last_update = 0.0

        self.previous_gray = None

        self.velocity[:] = 0
        self.visible = False

        self._clear_acquisition()


# ============================================================
# FOLLOW CONTROLLER
# ============================================================

class FollowController:

    def __init__(self):

        self.left = 0.0
        self.right = 0.0

        self.filtered_error = 0.0

        self.error_history = deque(maxlen=3)

        self.turn_active = False
        self.close_stop = False

        self.steering = 0.0

        self.last_time = time.monotonic()

    @staticmethod
    def approach_speed(person_height):

        if person_height < 0.25:
            return 115

        if person_height < 0.38:
            return 110

        if person_height < 0.50:
            return 106

        if person_height < 0.62:
            return 104

        return 102

    @staticmethod
    def rate_limit(current, target, rate, dt):

        max_change = rate * dt

        return current + clamp(
            target - current,
            -max_change,
            max_change
        )

    def update(self, person, frame_width):

        now = time.monotonic()

        dt = clamp(
            now - self.last_time,
            0.01,
            0.15
        )

        self.last_time = now

        if person is None:
            return self.stop_output(dt)

        person_height = person["height"]

        if person_height >= STOP_DISTANCE:
            self.close_stop = True

        elif person_height <= RESUME_DISTANCE:
            self.close_stop = False

        if self.close_stop:

            self.left = 0.0
            self.right = 0.0
            self.steering = 0.0

            self.reset_steering()

            return 0, 0

        half_width = max(
            1.0,
            frame_width * 0.5
        )

        raw_error = clamp(
            (
                person["center"][0] - half_width
            ) / half_width,
            -1.0,
            1.0
        )

        self.error_history.append(raw_error)

        error = float(
            np.median(self.error_history)
        )

        if self.turn_active:

            if abs(error) <= TURN_RELEASE_ERROR:
                self.turn_active = False

        elif abs(error) >= TURN_START_ERROR:
            self.turn_active = True

        if self.turn_active:

            deadband_error = (
                np.sign(error)
                * max(
                    0.0,
                    abs(error) - TURN_RELEASE_ERROR
                )
                / (1.0 - TURN_RELEASE_ERROR)
            )

            alpha = dt / (
                STEERING_FILTER_SECONDS + dt
            )

            self.filtered_error += alpha * (
                deadband_error - self.filtered_error
            )

            requested_steering = STEERING_SIGN * (
                STEERING_GAIN * self.filtered_error

                + STEERING_CURVE_GAIN
                * self.filtered_error
                * abs(self.filtered_error)
            )

        else:

            self.filtered_error = 0.0
            requested_steering = 0.0

        # Forward speed varies with distance.
        speed_reference = self.approach_speed(
            person_height
        )

        speed_factor = (
            speed_reference / BASE_REFERENCE
        )

        calibrated_left = (
            BASE_LEFT_SPEED * speed_factor
        )

        calibrated_right = (
            BASE_RIGHT_SPEED * speed_factor
        )

        # Slow down when the person is far from the centre.
        turn_speed_factor = (
            1.0 - 0.45 * abs(raw_error)
        )

        calibrated_left *= turn_speed_factor
        calibrated_right *= turn_speed_factor

        steering_limit = min(
            MAX_STEERING,
            max(calibrated_left, calibrated_right)
        )

        requested_steering = clamp(
            requested_steering,
            -steering_limit,
            steering_limit
        )

        self.steering = self.rate_limit(
            self.steering,
            requested_steering,
            MAX_STEERING_CHANGE_PER_SECOND,
            dt
        )

        steering = clamp(
            self.steering,
            -steering_limit,
            steering_limit
        )

        # Person on RIGHT:
        # Left motor faster, right motor slower.
        #
        # Person on LEFT:
        # Right motor faster, left motor slower.

        left_target = clamp(
            calibrated_left + steering,
            0,
            MAX_SPEED
        )

        right_target = clamp(
            calibrated_right - steering,
            0,
            MAX_SPEED
        )

        left_smoothed = (
            OUTPUT_FILTER * left_target
            + (1 - OUTPUT_FILTER) * self.left
        )

        right_smoothed = (
            OUTPUT_FILTER * right_target
            + (1 - OUTPUT_FILTER) * self.right
        )

        self.left = self.rate_limit(
            self.left,
            left_smoothed,
            (
                ACCELERATION_RATE
                if left_smoothed > self.left
                else DECELERATION_RATE
            ),
            dt
        )

        self.right = self.rate_limit(
            self.right,
            right_smoothed,
            (
                ACCELERATION_RATE
                if right_smoothed > self.right
                else DECELERATION_RATE
            ),
            dt
        )

        return (
            int(round(self.left)),
            int(round(self.right))
        )

    def stop_output(self, dt):

        self.left = self.rate_limit(
            self.left,
            0.0,
            DECELERATION_RATE,
            dt
        )

        self.right = self.rate_limit(
            self.right,
            0.0,
            DECELERATION_RATE,
            dt
        )

        self.steering = self.rate_limit(
            self.steering,
            0.0,
            MAX_STEERING_CHANGE_PER_SECOND,
            dt
        )

        if abs(self.left) < 1:
            self.left = 0.0

        if abs(self.right) < 1:
            self.right = 0.0

        return (
            int(round(self.left)),
            int(round(self.right))
        )

    def reset_steering(self):

        self.filtered_error = 0.0
        self.error_history.clear()
        self.turn_active = False

    def reset(self):

        self.left = 0.0
        self.right = 0.0
        self.steering = 0.0

        self.close_stop = False

        self.last_time = time.monotonic()

        self.reset_steering()


# ============================================================
# SHARED STATE
# ============================================================

class SharedState:

    def __init__(self):

        self.lock = threading.Lock()

        self.box = None
        self.visible = False
        self.confidence = 0.0

        self.status = "WAITING FOR PERSON"
        self.error = ""

        self.motor_values = (0, 0)
        self.inference_fps = 0.0

    def update(self, **values):

        with self.lock:
            for key, value in values.items():
                setattr(self, key, value)

    def snapshot(self):

        with self.lock:

            keys = (
                "box",
                "visible",
                "confidence",
                "status",
                "error",
                "motor_values",
                "inference_fps"
            )

            return {
                key: getattr(self, key)
                for key in keys
            }


# ============================================================
# PERCEPTION WORKER
# ============================================================

class PerceptionWorker:

    def __init__(
        self,
        camera,
        motor,
        state,
        model,
        device,
        image_size
    ):

        self.camera = camera
        self.motor = motor
        self.state = state

        self.model = model
        self.device = device
        self.image_size = image_size

        self.tracker = PersonTracker()
        self.controller = FollowController()

        self.stop_event = threading.Event()
        self.manual_stop_event = threading.Event()

        self.last_frame_number = -1

        # +1 = last seen on right; -1 = last seen on left.
        # 0 = centred or no side has been recorded.
        self.last_target_side = 0

        self.recovery_started = None
        self.recovery_finished = False
        self.recovery_last_time = time.monotonic()

        self.thread = threading.Thread(
            target=self._run,
            name="yolo-tracker",
            daemon=True
        )

    def start(self):
        self.thread.start()

    def emergency_stop(self):
        self.manual_stop_event.set()
        self.motor.stop()

    def toggle_stop(self):

        # SPACE resumes the existing lock; it does not select a new person.
        if self.manual_stop_event.is_set():

            self.manual_stop_event.clear()

            self.controller.reset()

            self.recovery_started = None
            self.recovery_finished = False

            self.recovery_last_time = time.monotonic()

            self.motor.stop()

            print(
                "RESUMED - continuing the existing target lock"
            )

        else:

            self.manual_stop_event.set()
            self.motor.stop()

            print(
                "EMERGENCY STOP - press SPACE again to resume"
            )

    def _lost_side_commands(self, now):

        """Bounded, smoothly ramped pivot toward the last confirmed side."""

        dt = clamp(
            now - self.recovery_last_time,
            0.01,
            0.12
        )

        self.recovery_last_time = now

        if self.last_target_side == 0:

            self.recovery_finished = True

            target_left = 0.0
            target_right = 0.0

            status = "TARGET LOST - NO LAST SIDE, STOPPED"

        else:

            if (
                self.recovery_started is None
                and not self.recovery_finished
            ):

                self.recovery_started = now

            elapsed = (
                now - self.recovery_started
                if self.recovery_started is not None
                else LOST_TURN_DURATION
            )

            if (
                elapsed < LOST_TURN_DURATION
                and not self.recovery_finished
            ):

                ramp_up = (
                    elapsed / LOST_TURN_RAMP_SECONDS
                )

                ramp_down = (
                    LOST_TURN_DURATION - elapsed
                ) / LOST_TURN_RAMP_SECONDS

                envelope = clamp(
                    min(ramp_up, ramp_down, 1.0),
                    0.0,
                    1.0
                )

                pivot = LOST_TURN_SPEED * envelope

                # Last seen RIGHT: left forward / right reverse.
                # Last seen LEFT: left reverse / right forward.
                target_left = self.last_target_side * pivot
                target_right = -self.last_target_side * pivot

                side_name = (
                    "RIGHT"
                    if self.last_target_side > 0
                    else "LEFT"
                )

                status = (
                    f"SMOOTH RECOVERY TOWARD LAST {side_name}"
                )

            else:

                self.recovery_finished = True

                target_left = 0.0
                target_right = 0.0

                side_name = (
                    "RIGHT"
                    if self.last_target_side > 0
                    else "LEFT"
                )

                status = (
                    f"TARGET LOST - STOPPED AFTER {side_name} RECOVERY"
                )

        # Smooth transition from the previous forward command into
        # the recovery turn, and then back to zero.
        self.controller.left = self.controller.rate_limit(
            self.controller.left,
            target_left,
            LOST_TURN_RATE,
            dt
        )

        self.controller.right = self.controller.rate_limit(
            self.controller.right,
            target_right,
            LOST_TURN_RATE,
            dt
        )

        left = int(round(self.controller.left))
        right = int(round(self.controller.right))

        if (
            self.recovery_finished
            and abs(left) < 2
            and abs(right) < 2
        ):

            self.controller.left = 0.0
            self.controller.right = 0.0

            left, right = 0, 0

        return (left, right), status

    def _run(self):

        while not self.stop_event.is_set():

            if self.manual_stop_event.is_set():

                self.motor.stop()
                self.controller.reset()

                self.state.update(
                    status="MANUAL STOP - PRESS SPACE TO RESUME",
                    motor_values=(0, 0)
                )

                self.stop_event.wait(0.02)
                continue

            frame, number = self.camera.latest()

            if (
                frame is None
                or number == self.last_frame_number
            ):

                self.stop_event.wait(0.003)
                continue

            self.last_frame_number = number

            started = time.monotonic()

            try:

                try:

                    detections = detect_people(
                        self.model,
                        self.device,
                        self.image_size,
                        frame
                    )

                except Exception as exc:

                    if self.device == "cpu":
                        raise

                    print(
                        f"GPU inference failed; switching to CPU: {exc}"
                    )

                    self.model = YOLO(MODEL_NAME)

                    self.device = "cpu"
                    self.image_size = CPU_IMAGE_SIZE

                    torch.set_num_threads(
                        max(1, min(8, os.cpu_count() or 4))
                    )

                    detections = detect_people(
                        self.model,
                        self.device,
                        self.image_size,
                        frame
                    )

                person, tracked_box, visible, lost_age = (
                    self.tracker.update(
                        detections,
                        frame
                    )
                )

                predicted = bool(
                    person
                    and person.get("predicted", False)
                )

                if person is not None:

                    # Remember the most recently observed side.
                    # Tiny centre jitter does not change the saved direction.
                    error = (
                        person["center"][0]
                        - frame.shape[1] * 0.5
                    ) / max(
                        1.0,
                        frame.shape[1] * 0.5
                    )

                    if error > 0.035:
                        self.last_target_side = 1

                    elif error < -0.035:
                        self.last_target_side = -1

                    # Target found again: cancel the lost-target recovery.
                    self.recovery_started = None
                    self.recovery_finished = False
                    self.recovery_last_time = time.monotonic()

                    if not self.motor.is_connected():

                        self.motor.stop()

                        commands = (0, 0)

                        status = "STOPPED - WEMOS NO ACK"

                    else:

                        commands = self.controller.update(
                            person,
                            frame.shape[1]
                        )

                        if predicted:

                            commands = tuple(
                                int(
                                    clamp(
                                        value,
                                        -MAX_PREDICTED_SPEED,
                                        MAX_PREDICTED_SPEED
                                    )
                                )

                                for value in commands
                            )

                        if commands == (0, 0):

                            self.motor.stop()

                            status = "AT FOLLOW DISTANCE"

                        else:

                            self.motor.drive(*commands)

                            status = (
                                "SHORT OPTICAL-FLOW TRACK"
                                if predicted
                                else "FOLLOWING"
                            )

                else:

                    if self.tracker.box is None:

                        # No person has been selected yet.
                        self.controller.reset()
                        self.motor.stop()

                        commands = (0, 0)

                        status = "AUTO SELECTING PERSON"

                        self.recovery_started = None
                        self.recovery_finished = False

                        self.last_target_side = 0

                        self.recovery_last_time = time.monotonic()

                    else:

                        # Same selected person is temporarily not visible.
                        # Turn gently toward the last known side once.
                        # Never automatically switch to a different person.
                        commands, status = self._lost_side_commands(
                            time.monotonic()
                        )

                        if commands == (0, 0):

                            self.motor.stop()

                        elif self.motor.is_connected():

                            self.motor.drive(*commands)

                        else:

                            self.motor.stop()

                            commands = (0, 0)

                            status = "RECOVERY BLOCKED - WEMOS NO ACK"

                if self.camera.age() > CAMERA_STALE_SECONDS:

                    self.motor.stop()

                    commands = (0, 0)

                    status = "STOPPED - STALE CAMERA"

                elapsed = max(
                    0.001,
                    time.monotonic() - started
                )

                self.state.update(

                    box=tracked_box,

                    visible=visible,

                    confidence=(
                        person["confidence"]
                        if person is not None
                        else self.tracker.confidence
                    ),

                    status=status,

                    error="",

                    motor_values=commands,

                    inference_fps=1.0 / elapsed
                )

            except Exception as exc:

                self.motor.stop()

                self.state.update(
                    box=None,
                    visible=False,
                    status="ERROR - MOTORS STOPPED",
                    error=str(exc),
                    motor_values=(0, 0)
                )

                print(
                    f"Perception/control error; motors stopped: {exc}"
                )

    def close(self):

        self.stop_event.set()
        self.thread.join(timeout=3.0)


# ============================================================
# DISPLAY
# ============================================================

def draw_status(frame, state, camera, motor):

    view = frame.copy()

    data = state.snapshot()

    if data["box"] is not None:

        x1, y1, x2, y2 = [
            int(round(v))
            for v in data["box"]
        ]

        color = (
            (0, 255, 0)
            if data["visible"]
            else (0, 165, 255)
        )

        cv2.rectangle(
            view,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        label = (
            "SELECTED PERSON"
            if data["visible"]
            else "FLOW PREDICTION"
        )

        cv2.putText(
            view,
            label,
            (max(5, x1), max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            color,
            2
        )

    center_x = view.shape[1] // 2

    cv2.line(
        view,
        (center_x, 0),
        (center_x, view.shape[0]),
        (255, 255, 0),
        1
    )

    connected = motor.is_connected()

    link_color = (
        (0, 255, 0)
        if connected
        else (0, 0, 255)
    )

    left, right = data["motor_values"]

    lines = [

        (
            "WEMOS CONNECTED"
            if connected
            else "WEMOS NO ACK"
        ),

        (
            f"{data['status']} | "
            f"YOLO confidence: {data['confidence']:.2f}"
        ),

        (
            f"{camera.status} | "
            f"frame age: {camera.age():.2f}s"
        ),

        (
            f"Motor commands: LEFT {left} RIGHT {right}"
        ),

        (
            f"Inference: {data['inference_fps']:.1f} FPS "
            "| Q quit | SPACE stop/resume"
        )
    ]

    for index, text in enumerate(lines):

        cv2.putText(
            view,
            text,
            (10, 24 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (
                link_color
                if index == 0
                else (255, 255, 255)
            ),
            2
        )

    if data["error"]:

        cv2.putText(
            view,
            data["error"][:100],
            (10, view.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 255),
            2
        )

    return view


# ============================================================
# MAIN
# ============================================================

def main():

    print("Human following robot starting...")

    print("Motor calibration: LEFT 100 / RIGHT 104")

    model, device, image_size = load_model()

    camera = CameraReader()
    camera.start()

    motor = MotorLink()

    state = SharedState()

    worker = PerceptionWorker(
        camera,
        motor,
        state,
        model,
        device,
        image_size
    )

    worker.start()

    filename = (
        next_video_name()
        if RECORD_VIDEO
        else None
    )

    writer = None

    print(f"Camera: {CAMERA_URL}")
    print(f"Wemos: {WEMOS_IP}:{UDP_PORT}")

    print(
        "Q/ESC = quit | SPACE = emergency stop / resume"
    )

    try:

        while True:

            frame, _ = camera.latest()

            if frame is None:

                frame = np.zeros(
                    (480, 640, 3),
                    dtype=np.uint8
                )

                cv2.putText(
                    frame,
                    camera.status,
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            else:

                frame = draw_status(
                    frame,
                    state,
                    camera,
                    motor
                )

                if RECORD_VIDEO:

                    if writer is None:

                        height, width = frame.shape[:2]

                        writer = cv2.VideoWriter(
                            filename,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            VIDEO_FPS,
                            (width, height)
                        )

                    if writer.isOpened():
                        writer.write(frame)

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key == ord(" "):

                worker.toggle_stop()

            if camera.age() > CAMERA_STALE_SECONDS:
                motor.stop()

    except KeyboardInterrupt:

        print("Interrupted.")

    finally:

        motor.stop()

        worker.close()
        camera.close()
        motor.close()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()

        if filename:
            print(f"Recording saved: {filename}")

        print("Human following stopped.")


if __name__ == "__main__":
    main()
