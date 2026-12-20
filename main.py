import cv2 as cv
import numpy as np
import json
from collections import deque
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


def create_court():
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = (40, 70, 40)  # dark green surround

    white = (255, 255, 255)
    ox, oy = MARGIN, MARGIN

    # Court surface
    cv.rectangle(canvas, (ox, oy), (ox + COURT_WIDTH, oy + COURT_HEIGHT),
                 (110, 80, 50), -1)
    cv.rectangle(canvas, (ox, oy), (ox + COURT_WIDTH, oy + COURT_HEIGHT), white, 2)

    # Singles sidelines
    s = int((10.97 - 8.23) / 2 * SCALE)
    cv.line(canvas, (ox + s, oy), (ox + s, oy + COURT_HEIGHT), white, 1)
    cv.line(canvas, (ox + COURT_WIDTH - s, oy),
            (ox + COURT_WIDTH - s, oy + COURT_HEIGHT), white, 1)

    # Net
    net_y = oy + COURT_HEIGHT // 2
    cv.line(canvas, (ox, net_y), (ox + COURT_WIDTH, net_y), white, 2)

    # Service lines
    so = int(6.40 * SCALE)
    cv.line(canvas, (ox + s, net_y - so), (ox + COURT_WIDTH - s, net_y - so), white, 1)
    cv.line(canvas, (ox + s, net_y + so), (ox + COURT_WIDTH - s, net_y + so), white, 1)

    # Centre service line
    cx = ox + COURT_WIDTH // 2
    cv.line(canvas, (cx, net_y - so), (cx, net_y + so), white, 1)

    return canvas


BASE_COURT = create_court()

# -----------------------------
# Models and video
# -----------------------------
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

# -----------------------------
# Main loop
# -----------------------------
while True:
    court = BASE_COURT.copy()
    masked_frame = cv.bitwise_and(frame, frame, mask=mask)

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

            # Now includes players outside the court, as long as they fit the canvas
            if in_canvas(cx, cy):
                cv.circle(court, (cx, cy), 8, (0, 255, 0), -1)
                cv.putText(court, str(track_id), (cx + 10, cy - 10),
                           cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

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

    # Draw trails with fading thickness
    for trail, target in ((ball_trail_img, frame), (ball_trail_court, court)):
        pts = list(trail)
        for k in range(1, len(pts)):
            thickness = max(1, int(3 * k / len(pts)))
            cv.line(target, pts[k - 1], pts[k], (0, 255, 255), thickness)
    if ball_trail_court:
        cv.circle(court, ball_trail_court[-1], 6, (0, 255, 255), -1)

    cv.polylines(frame, [court_polygon], True, (255, 0, 0), 2)

    cv.imshow("Player + Ball Tracking", frame)
    cv.imshow("2D Court Mapping", court)
    cv.imshow("Player Detection Mask", masked_frame)

    if cv.waitKey(1) & 0xFF == ord("q"):
        break

    ret, frame = cap.read()
    if not ret:
        break

cap.release()
cv.destroyAllWindows()