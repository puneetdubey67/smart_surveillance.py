import cv2
import numpy as np
from collections import deque

# =================================
# VIDEO LOAD
# =================================
cap = cv2.VideoCapture("surveillance.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 25  # fallback
delay = int(1000 / fps)


ret, prev_frame = cap.read()
if not ret:
    print("Error: Cannot read video")
    exit()

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

# =================================
# PARAMETERS
# =================================
motion_history = deque(maxlen=5)

MAX_MOTION_THRESHOLD = 18.0
VAR_MOTION_THRESHOLD = 9.0

# SIFT (feature persistence)
sift = cv2.SIFT_create()

# =================================
# MAIN LOOP
# =================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ---------------------------------
    # OPTICAL FLOW (Magnitude + Direction)
    # ---------------------------------
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )

    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    max_motion = np.max(magnitude)
    var_motion = np.var(magnitude)

    motion_history.append((max_motion, var_motion))

    avg_max = np.mean([m[0] for m in motion_history])
    avg_var = np.mean([m[1] for m in motion_history])

    # ---------------------------------
    # HARRIS CORNERS (Stable Regions)
    # ---------------------------------
    harris = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)


    # ---------------------------------
    # SIFT FEATURES (Persistent Features)
    # ---------------------------------
    keypoints, descriptors = sift.detectAndCompute(gray, None)


    # ---------------------------------
    # ABNORMAL MOTION LOGIC
    # ---------------------------------
    if avg_max > MAX_MOTION_THRESHOLD or avg_var > VAR_MOTION_THRESHOLD:
        status = "ABNORMAL MOTION"
        color = (0, 0, 255)  # Red
    else:
        status = "NORMAL MOTION"
        color = (0, 255, 0)  # Green

    # ---------------------------------
    # DISPLAY
    # ---------------------------------
    cv2.putText(frame, status, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Smart Surveillance Motion Understanding System", frame)

    prev_gray = gray

    if cv2.waitKey(delay) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()