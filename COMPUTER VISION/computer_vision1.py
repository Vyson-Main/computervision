import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- Cross-platform model path ---
model_path = Path(__file__).parent / 'hand_landmarker.task'
with open(model_path, 'rb') as f:
    model_bytes = f.read()

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_buffer=model_bytes),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

# --- Save directory setup ---
SAVE_DIR = Path(__file__).parent / 'captures'
SAVE_DIR.mkdir(exist_ok=True)

# --- Save state ---
save_triggered = False
save_cooldown = 0          # frames to wait before allowing another save
SAVE_COOLDOWN_FRAMES = 30  # ~1 second at 30fps
save_flash_frames = 0      # frames to show flash overlay
SAVE_FLASH_FRAMES = 10

def is_pinch(tip, other_tip, w, h, threshold=40):
    """Returns True if two fingertips are close together (pinch gesture)."""
    dx = (tip.x - other_tip.x) * w
    dy = (tip.y - other_tip.y) * h
    return (dx ** 2 + dy ** 2) ** 0.5 < threshold

def is_finger_extended_robust(tip, pip, mcp, wrist):
    """
    Robust finger extension check using 3D distances from wrist.
    Works across hand orientations (sideways, inverted, etc.)
    """
    tip_dist = np.linalg.norm(
        np.array([tip.x - wrist.x, tip.y - wrist.y, tip.z - wrist.z])
    )
    pip_dist = np.linalg.norm(
        np.array([pip.x - wrist.x, pip.y - wrist.y, pip.z - wrist.z])
    )
    return tip_dist > pip_dist

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check that a camera is connected.")

print("Controls:")
print("  Pinch both index+thumb tips together → Save snapshot")
print("  'q' → Quit")

# Stable tick-based timestamp (reliable across all platforms/webcam drivers)
start_tick = cv2.getTickCount()

with HandLandmarker.create_from_options(options) as detector:
    frame_count = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # --- Reliable monotonic timestamp ---
        timestamp_ms = int(
            (cv2.getTickCount() - start_tick) / cv2.getTickFrequency() * 1000
        )

        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)
        except Exception as e:
            print(f"[Warning] Detection error at frame {frame_count}: {e}")
            detection_result = None

        points = []
        pinch_detected = False

        if detection_result and detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                index_tip = hand_landmarks[8]
                thumb_tip = hand_landmarks[4]
                wrist = hand_landmarks[0]

                points.append((int(index_tip.x * w), int(index_tip.y * h)))
                points.append((int(thumb_tip.x * w), int(thumb_tip.y * h)))

                # Check pinch for save gesture
                if is_pinch(index_tip, thumb_tip, w, h):
                    pinch_detected = True

                for lm in hand_landmarks:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)

        if len(points) == 4:
            pts = np.array(points, dtype=np.int32)
            pts = pts[np.argsort(pts[:, 0])]
            left_side = pts[:2]
            right_side = pts[2:]
            left_side = left_side[np.argsort(left_side[:, 1])]
            right_side = right_side[np.argsort(right_side[:, 1])]
            ordered_pts = np.array(
                [left_side[0], right_side[0], right_side[1], left_side[1]],
                dtype=np.int32
            )

            mask = np.zeros_like(frame)
            cv2.fillPoly(mask, [ordered_pts], (255, 255, 255))
            inverted_frame = cv2.bitwise_not(frame)
            frame = np.where(mask == 255, inverted_frame, frame)
            cv2.polylines(frame, [ordered_pts], isClosed=True, color=(255, 255, 0), thickness=2)

        # --- Save on pinch (with cooldown) ---
        if save_cooldown > 0:
            save_cooldown -= 1

        if pinch_detected and save_cooldown == 0:
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:22]
            save_path = SAVE_DIR / f'capture_{timestamp_str}.png'
            cv2.imwrite(str(save_path), frame)
            print(f"[Saved] {save_path}")
            save_cooldown = SAVE_COOLDOWN_FRAMES
            save_flash_frames = SAVE_FLASH_FRAMES

        # --- Flash overlay on save ---
        if save_flash_frames > 0:
            alpha = save_flash_frames / SAVE_FLASH_FRAMES
            flash = np.full_like(frame, 255)
            frame = cv2.addWeighted(frame, 1 - alpha * 0.5, flash, alpha * 0.5, 0)
            cv2.putText(frame, "SAVED!", (w // 2 - 60, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 0), 3)
            save_flash_frames -= 1

        # --- HUD ---
        cv2.putText(frame, "Pinch both hands to save | Q to quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow('Finger Portal', frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"Captures saved to: {SAVE_DIR}")