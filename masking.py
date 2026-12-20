import cv2 as cv
from ultralytics import YOLO
import numpy as np

model = YOLO("yolo26n.pt")
cap = cv.VideoCapture("feed.mp4")

ret, frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read video")

height, width = frame.shape[:2]

points = []                      # clicked polygon points
mask = np.full((height, width), 255, dtype=np.uint8)  # start with no masking
paused = False
last_frame = frame.copy()


def rebuild_mask():
    global mask
    if len(points) >= 3:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    else:
        mask = np.full((height, width), 255, dtype=np.uint8)


def on_mouse(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        points.append((x, y))
        rebuild_mask()
    elif event == cv.EVENT_RBUTTONDOWN and points:
        points.pop()             # undo last point
        rebuild_mask()


cv.namedWindow("Court Mask")
cv.setMouseCallback("Court Mask", on_mouse)

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        last_frame = frame.copy()
    else:
        frame = last_frame.copy()

    masked_frame = cv.bitwise_and(frame, frame, mask=mask)

    results = model.predict(
        masked_frame, classes=[0], imgsz=640, conf=0.25, verbose=False
    )

    display = masked_frame.copy()
    for result in results:
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            cv.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw the polygon being edited
    for p in points:
        cv.circle(display, p, 5, (0, 0, 255), -1)
    if len(points) > 1:
        cv.polylines(display, [np.array(points, dtype=np.int32)],
                     len(points) >= 3, (0, 255, 255), 2)

    cv.imshow("Court Mask", display)

    key = cv.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):        # pause / resume
        paused = not paused
    elif key == ord("c"):        # clear points
        points.clear()
        rebuild_mask()
    elif key == ord("s"):        # print points so you can hardcode them
        print(points)

cap.release()
cv.destroyAllWindows()