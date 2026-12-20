import argparse
import json
import threading
import time
import webbrowser
from collections import deque
import cv2 as cv
import numpy as np
from flask import Flask, Response, jsonify, send_from_directory
from ultralytics import YOLO

# -----------------------------
# Configuration
# -----------------------------
VIDEO_PATH = "feed.mp4"
CALIBRATION_PATH = "court_points.json"
MODEL_PATH = "yolo26n.pt"

PLAYER_CONF = 0.5
PLAYER_IMGSZ = 640

BALL_CONF = 0.10          # low: the ball is tiny and blurry
BALL_IMGSZ = 1280         # higher resolution helps small objects (slower on CPU)
BALL_CLASS = 32           # COCO "sports ball"
BALL_TRAIL_LEN = 25
BALL_MAX_MISSING = 5      # frames to keep the last ball position when it's not detected

DEVICE = "cpu"

COURT_WIDTH = 438         # 10.97 m * 40 px/m
COURT_HEIGHT = 950        # 23.77 m * 40 px/m
SCALE = 40

MARGIN = 200              # 5 m of free space around the court in the 2D view
CANVAS_W = COURT_WIDTH + 2 * MARGIN
CANVAS_H = COURT_HEIGHT + 2 * MARGIN

MASK_DILATE_PX = 150      # how far outside the court polygon players are still detected

HOST = "127.0.0.1"
PORT = 5000

# -----------------------------
# Load calibration
# -----------------------------
with open(CALIBRATION_PATH, "r") as f:
    calibration = json.load(f)
H = np.array(calibration["homography"], dtype=np.float64)

court_polygon = np.array([
    (15, 414), (436, 275), (451, 139), (893, 132),
    (902, 295), (1271, 334), (1279, 691), (1277, 717), (0, 716)
], dtype=np.int32)


# -----------------------------
# Shared state (tracking thread -> web server)
# -----------------------------
class SharedState:
    def __init__(self):
        self.cond = threading.Condition()
        self.version = 0
        self.data = {"players": [], "ball": None, "trail": []}

    def publish(self, data):
        with self.cond:
            self.data = data
            self.version += 1
            self.cond.notify_all()

    def wait_for_update(self, last_version, timeout=15):
        with self.cond:
            self.cond.wait_for(lambda: self.version != last_version, timeout=timeout)
            return self.version, self.data


state = SharedState()
stop_event = threading.Event()

# -----------------------------
# Web server
# -----------------------------
app = Flask(__name__, static_folder="static")


@app.route("/")
def index():
    return send_from_directory("static", "court.html")


@app.route("/config")
def config():
    return jsonify({
        "canvasW": CANVAS_W,
        "canvasH": CANVAS_H,
        "courtW": COURT_WIDTH,
        "courtH": COURT_HEIGHT,
        "margin": MARGIN,
        "scale": SCALE,
    })


@app.route("/stream")
def stream():
    """Server-Sent Events: one JSON message per processed video frame."""
    def gen():
        version = -1
        while not stop_event.is_set():
            version, data = state.wait_for_update(version)
            yield f"data: {json.dumps(data)}\n\n"
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def start_server():
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)


# -----------------------------
# Helpers
# -----------------------------
def to_canvas(x, y):
    """Court coords (px) -> canvas coords with margin offset."""
    return int(x) + MARGIN, int(y) + MARGIN


def project(px, py):
    """Image point -> court point (px, relative to court top-left)."""
    pt = np.array([[[px, py]]], dtype=np.float32)
    cx, cy = cv.perspectiveTransform(pt, H)[0][0]
    return float(cx), float(cy)


def in_canvas(cx, cy):
    return 0 <= cx < CANVAS_W and 0 <= cy < CANVAS_H


# -----------------------------
# Tracking loop
# -----------------------------
def run_tracking(show_debug_windows=True):
    player_model = YOLO(MODEL_PATH)
    ball_model = YOLO(MODEL_PATH)   # separate instance so tracking state isn't disturbed

    cap = cv.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read video.")

    height, width = frame.shape[:2]

    # Player mask: court polygon expanded outward so off-court players are still seen
    mask = np.zeros((height, width), dtype=np.uint8)
    cv.fillPoly(mask, [court_polygon], 255)
    kernel = cv.getStructuringElement(
        cv.MORPH_ELLIPSE, (2 * MASK_DILATE_PX + 1, 2 * MASK_DILATE_PX + 1)
    )
    mask = cv.dilate(mask, kernel)

    ball_trail_img = deque(maxlen=BALL_TRAIL_LEN)     # image coords
    ball_trail_court = deque(maxlen=BALL_TRAIL_LEN)   # canvas coords
    last_ball = None
    missing = 0

    while not stop_event.is_set():
        masked_frame = cv.bitwise_and(frame, frame, mask=mask)
        court_players = []   # players for the web court map

        # ---------- Players ----------
        p_results = player_model.track(
            masked_frame, persist=True, tracker="bytetrack.yaml",
            classes=[0], conf=PLAYER_CONF, imgsz=PLAYER_IMGSZ,
            device=DEVICE, verbose=False
        )

        for result in p_results:
            if result.boxes is None or result.boxes.id is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()

            for box, track_id, conf in zip(boxes, ids, confs):
                x1, y1, x2, y2 = map(int, box)
                foot_x, foot_y = (x1 + x2) // 2, y2

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.circle(frame, (foot_x, foot_y), 5, (0, 0, 255), -1)
                cv.putText(frame, f"ID {track_id} | {conf:.2f}", (x1, y1 - 10),
                           cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                court_x, court_y = project(foot_x, foot_y)
                cx, cy = to_canvas(court_x, court_y)

                # Includes players outside the court, as long as they fit the canvas
                if in_canvas(cx, cy):
                    court_players.append({"id": int(track_id), "x": cx, "y": cy})

        # ---------- Ball (full frame, no mask) ----------
        b_results = ball_model.predict(
            frame, classes=[BALL_CLASS], conf=BALL_CONF,
            imgsz=BALL_IMGSZ, device=DEVICE, verbose=False
        )

        best = None
        for result in b_results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            i = int(np.argmax(confs))
            x1, y1, x2, y2 = boxes[i]
            best = (int((x1 + x2) / 2), int((y1 + y2) / 2), float(confs[i]))

        if best is not None:
            last_ball = best
            missing = 0
        else:
            missing += 1
            if missing > BALL_MAX_MISSING:
                last_ball = None
                ball_trail_img.clear()
                ball_trail_court.clear()

        if last_ball is not None and missing == 0:
            bx, by, bconf = last_ball
            ball_trail_img.append((bx, by))

            court_x, court_y = project(bx, by)
            cx, cy = to_canvas(court_x, court_y)
            if in_canvas(cx, cy):
                ball_trail_court.append((cx, cy))

            cv.circle(frame, (bx, by), 8, (0, 255, 255), 2)
            cv.putText(frame, f"ball {bconf:.2f}", (bx + 10, by - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Image-space trail (still drawn with OpenCV on the camera view)
        pts = list(ball_trail_img)
        for k in range(1, len(pts)):
            thickness = max(1, int(3 * k / len(pts)))
            cv.line(frame, pts[k - 1], pts[k], (0, 255, 255), thickness)

        cv.polylines(frame, [court_polygon], True, (255, 0, 0), 2)

        # ---------- Publish court-map state to the web page ----------
        trail = [list(p) for p in ball_trail_court]
        state.publish({
            "players": court_players,
            "ball": trail[-1] if trail else None,
            "trail": trail,
        })

        # ---------- Debug windows (camera view only; court map is on the web) ----------
        if show_debug_windows:
            cv.imshow("Player + Ball Tracking", frame)
            cv.imshow("Player Detection Mask", masked_frame)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break

        ret, frame = cap.read()
        if not ret:
            break

    cap.release()
    if show_debug_windows:
        cv.destroyAllWindows()
    stop_event.set()
    with state.cond:
        state.cond.notify_all()


# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--webview", action="store_true",
                        help="open the court map in a native window (needs `pip install pywebview`); "
                             "the OpenCV debug windows are disabled in this mode")
    args = parser.parse_args()

    url = f"http://{HOST}:{PORT}"
    threading.Thread(target=start_server, daemon=True).start()
    time.sleep(0.5)  # let Flask bind the port

    if args.webview:
        import webview  # pywebview needs the main thread, so tracking runs in a worker
        threading.Thread(target=run_tracking, kwargs={"show_debug_windows": False},
                         daemon=True).start()
        webview.create_window("2D Court Mapping", url, width=720, height=1100)
        webview.start()
        stop_event.set()
    else:
        webbrowser.open(url)
        print(f"Court map: {url}   (press 'q' in the video window to quit)")
        run_tracking(show_debug_windows=True)