import cv2 as cv
import numpy as np
import json

VIDEO = "feed.mp4"
OUT_FILE = "court_points.json"

# Tennis doubles court in meters (width x length), scaled to pixels for the top-down view
COURT_W, COURT_L = 10.97, 23.77
SCALE = 40  # pixels per meter
W, H = int(COURT_W * SCALE), int(COURT_L * SCALE)

# Destination points, same order you click:
# 1 far-left, 2 far-right, 3 near-right, 4 near-left
dst_points = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float32)

LABELS = ["1: far-left", "2: far-right", "3: near-right", "4: near-left"]

cap = cv.VideoCapture(VIDEO)
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Cannot read video")

points = []


def on_mouse(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
    elif event == cv.EVENT_RBUTTONDOWN and points:
        points.pop()


cv.namedWindow("Mark court corners")
cv.setMouseCallback("Mark court corners", on_mouse)

H_matrix = None

while True:
    display = frame.copy()

    for i, p in enumerate(points):
        cv.circle(display, p, 6, (0, 0, 255), -1)
        cv.putText(display, LABELS[i], (p[0] + 10, p[1] - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    if len(points) > 1:
        cv.polylines(display, [np.array(points, dtype=np.int32)],
                     len(points) == 4, (0, 255, 0), 2)

    msg = (f"Click: {LABELS[len(points)]}" if len(points) < 4
           else "ENTER = compute + save | right-click = undo")
    cv.putText(display, msg, (20, 30), cv.FONT_HERSHEY_SIMPLEX,
               0.8, (255, 255, 255), 2)
    cv.putText(display, "n = next frame | r = reset | q = quit", (20, 60),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv.imshow("Mark court corners", display)

    # Show the top-down preview once homography exists
    if H_matrix is not None:
        warped = cv.warpPerspective(frame, H_matrix, (W, H))
        cv.imshow("Top-down preview", warped)

    key = cv.waitKey(30) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("r"):
        points.clear()
        H_matrix = None
        cv.destroyWindow("Top-down preview")
    elif key == ord("n"):            # skip ahead ~1 second to find a clear frame
        for _ in range(30):
            ret, f = cap.read()
        if ret:
            frame = f
    elif key == 13 and len(points) == 4:   # Enter
        src = np.array(points, dtype=np.float32)
        H_matrix, _ = cv.findHomography(src, dst_points)

        with open(OUT_FILE, "w") as f:
            json.dump({
                "image_points": points,
                "court_points": dst_points.tolist(),
                "homography": H_matrix.tolist(),
                "court_size_px": [W, H],
                "scale_px_per_meter": SCALE,
            }, f, indent=2)
        print(f"Saved to {OUT_FILE}")
        print("Homography:\n", H_matrix)

cap.release()
cv.destroyAllWindows()