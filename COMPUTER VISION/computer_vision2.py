import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- WINDOWS FIX: Read model as raw binary bytes ---
model_path = r'C:\Users\VYSON\Desktop\COMPUTER VISION\hand_landmarker.task'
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

# --- SAVE DIRECTORY ---
SAVE_DIR = r'C:\Users\VYSON\Desktop\COMPUTER VISION\captures'
os.makedirs(SAVE_DIR, exist_ok=True)

# --- HOLD DURATIONS (frames @ ~30 fps) ---
L_HOLD_REQUIRED     = 60   # ~2 seconds to lock region
PEACE_HOLD_REQUIRED = 60   # ~2 seconds to save

# ──────────────────────────────────────────────
#  STATE
# ──────────────────────────────────────────────
background_snapshot_outside = None
background_snapshot_inside  = None
locked_pts      = None
peace_debounce  = False

l_hold_counter    = 0
l_hold_pts        = None

peace_hold_counter = 0
save_pending       = False   # triggers file save after output_frame is composited
peace_hold_wrist   = None   # pixel position to draw the arc near

# ──────────────────────────────────────────────
#  GESTURE DETECTORS
# ──────────────────────────────────────────────

def is_finger_extended(tip, pip, mcp):
    return tip.y < pip.y and tip.y < mcp.y

def is_finger_curled(tip, pip, mcp):
    return tip.y > pip.y or tip.y > mcp.y

def detect_L_shape(lm):
    index_ext    = is_finger_extended(lm[8],  lm[6],  lm[5])
    middle_curl  = is_finger_curled  (lm[12], lm[10], lm[9])
    ring_curl    = is_finger_curled  (lm[16], lm[14], lm[13])
    pinky_curl   = is_finger_curled  (lm[20], lm[18], lm[17])
    thumb_spread = abs(lm[4].x - lm[5].x) > 0.10
    if index_ext and middle_curl and ring_curl and pinky_curl and thumb_spread:
        return lm[8], lm[4]
    return None

def detect_peace(lm):
    """Index + middle extended, ring + pinky curled."""
    index_ext  = is_finger_extended(lm[8],  lm[6],  lm[5])
    middle_ext = is_finger_extended(lm[12], lm[10], lm[9])
    ring_curl  = is_finger_curled  (lm[16], lm[14], lm[13])
    pinky_curl = is_finger_curled  (lm[20], lm[18], lm[17])
    return index_ext and middle_ext and ring_curl and pinky_curl

def detect_open_hand(lm):
    return (is_finger_extended(lm[8],  lm[6],  lm[5]) and
            is_finger_extended(lm[12], lm[10], lm[9])  and
            is_finger_extended(lm[16], lm[14], lm[13]) and
            is_finger_extended(lm[20], lm[18], lm[17]))

def order_points(points):
    pts = np.array(points, dtype=np.int32)
    pts = pts[np.argsort(pts[:, 0])]
    left_side  = pts[:2][np.argsort(pts[:2, 1])]
    right_side = pts[2:][np.argsort(pts[2:, 1])]
    return np.array([left_side[0], right_side[0], right_side[1], left_side[1]], dtype=np.int32)

def save_capture(frame, locked_pts):
    ts   = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    path = os.path.join(SAVE_DIR, f'capture_{ts}.png')
    cv2.imwrite(path, frame)   # save the entire composited screen
    return path

def draw_hold_arc(frame, center, progress, color=(0, 255, 100), radius=36, thickness=5):
    """Circular progress ring around a point. progress = 0.0 → 1.0"""
    angle = int(360 * progress)
    # Background ring
    cv2.ellipse(frame, center, (radius, radius), 0, 0, 360, (60, 60, 60), thickness, cv2.LINE_AA)
    # Progress arc
    cv2.ellipse(frame, center, (radius, radius), -90, 0, angle, color, thickness, cv2.LINE_AA)

def draw_countdown_label(frame, center, secs_left, color=(0, 255, 100)):
    label = f"{secs_left:.1f}s"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    x = center[0] - tw // 2
    y = center[1] + th // 2
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

# ──────────────────────────────────────────────
#  WINDOW SETUP
# ──────────────────────────────────────────────
WIN_NAME = 'Gesture Control Lens'
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)   # resizable — user can minimize/maximize freely

cap = cv2.VideoCapture(0)
# Request high-res from camera if supported
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Start window at native camera resolution so nothing is zoomed
actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cv2.resizeWindow(WIN_NAME, actual_w, actual_h)

status_message = "L-shape with both hands, hold 2s to lock region"
status_timer   = 120

with HandLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        if timestamp_ms == 0:
            timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result   = detector.detect_for_video(mp_image, timestamp_ms)

        # ── Per-frame gesture flags ──
        L_points_this_frame = []
        peace_detected      = False
        open_hand_detected  = False
        peace_wrist_px      = None   # pixel wrist pos for arc drawing

        if result.hand_landmarks:
            for lm in result.hand_landmarks:
                L = detect_L_shape(lm)
                if L:
                    idx_tip, thb_tip = L
                    L_points_this_frame.append((int(idx_tip.x * w), int(idx_tip.y * h)))
                    L_points_this_frame.append((int(thb_tip.x  * w), int(thb_tip.y  * h)))

                if detect_peace(lm):
                    peace_detected = True
                    peace_wrist_px = (int(lm[0].x * w), int(lm[0].y * h))

                if detect_open_hand(lm):
                    open_hand_detected = True

        # ── GESTURE ENGINE ──

        # RESET
        if open_hand_detected:
            background_snapshot_outside = None
            background_snapshot_inside  = None
            locked_pts          = None
            peace_debounce      = False
            l_hold_counter      = 0
            l_hold_pts          = None
            peace_hold_counter  = 0
            peace_hold_wrist    = None
            save_pending        = False
            status_message      = "Reset. L-shape with both hands and hold 2s."
            status_timer        = 90

        # PHASE 1 → 2: L-shape hold
        elif locked_pts is None:
            if len(L_points_this_frame) == 4:
                l_hold_counter += 1
                l_hold_pts = L_points_this_frame[:]
                if l_hold_counter >= L_HOLD_REQUIRED:
                    locked_pts = order_points(l_hold_pts)
                    background_snapshot_outside = frame.copy()
                    l_hold_counter = 0
                    l_hold_pts     = None
                    status_message = "Region locked! Peace sign ✌ and hold 2s to capture."
                    status_timer   = 100
            else:
                l_hold_counter = 0
                l_hold_pts     = None

        # PHASE 2 → 3: Peace sign hold countdown
        elif background_snapshot_inside is None:
            if peace_detected and not peace_debounce:
                peace_hold_counter += 1
                peace_hold_wrist = peace_wrist_px

                if peace_hold_counter >= PEACE_HOLD_REQUIRED:
                    # Flag the save — actual write happens after output_frame is composited
                    background_snapshot_inside = frame.copy()
                    save_pending       = True
                    peace_debounce     = True
                    peace_hold_counter = 0
                    peace_hold_wrist   = None
            else:
                # Peace broken — reset hold
                if not peace_detected:
                    peace_hold_counter = 0
                    peace_hold_wrist   = None
                if not peace_detected:
                    peace_debounce = False

        else:
            if not peace_detected:
                peace_debounce = False

        # ── RENDERING ENGINE ──
        output_frame = frame.copy()

        if locked_pts is None:
            # Phase 1 preview
            if len(L_points_this_frame) == 4:
                preview_pts = order_points(L_points_this_frame)
                overlay = output_frame.copy()
                cv2.fillPoly(overlay, [preview_pts], (0, 255, 80))
                output_frame = cv2.addWeighted(overlay, 0.12, output_frame, 0.88, 0)

                progress = l_hold_counter / L_HOLD_REQUIRED
                g = int(100 + 155 * progress)
                cv2.polylines(output_frame, [preview_pts],
                              isClosed=True, color=(0, g, 50), thickness=2)

                for pt in L_points_this_frame:
                    draw_hold_arc(output_frame, pt, progress, color=(0, 255, 100))

                cx = int(np.mean([p[0] for p in L_points_this_frame]))
                cy = int(np.mean([p[1] for p in L_points_this_frame]))
                secs_left = max(0.0, (L_HOLD_REQUIRED - l_hold_counter) / 30.0)
                label = f"Hold... {secs_left:.1f}s"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.putText(output_frame, label,
                            (cx - tw // 2, cy + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2, cv2.LINE_AA)

            elif len(L_points_this_frame) == 2:
                for pt in L_points_this_frame:
                    cv2.circle(output_frame, pt, 7, (0, 200, 60), -1)

        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [locked_pts], 255)

            if background_snapshot_inside is None:
                output_frame = np.where(mask[..., None] == 255,
                                        frame,
                                        background_snapshot_outside)
            else:
                output_frame = np.where(mask[..., None] == 255,
                                        background_snapshot_inside,
                                        background_snapshot_outside)

            border_color = (0, 255, 255) if background_snapshot_inside is None else (0, 180, 255)
            cv2.polylines(output_frame, [locked_pts],
                          isClosed=True, color=border_color, thickness=2)

            # Peace-sign hold arc (Phase 2 only)
            if background_snapshot_inside is None and peace_hold_counter > 0 and peace_hold_wrist:
                progress   = peace_hold_counter / PEACE_HOLD_REQUIRED
                secs_left  = max(0.0, (PEACE_HOLD_REQUIRED - peace_hold_counter) / 30.0)
                # Draw arc above the wrist
                arc_center = (peace_hold_wrist[0], peace_hold_wrist[1] - 60)
                draw_hold_arc(output_frame, arc_center, progress,
                              color=(0, 220, 255), radius=40, thickness=5)
                draw_countdown_label(output_frame, arc_center, secs_left, color=(0, 220, 255))
                # Also flash a subtle tint over the frozen rectangle as warning
                overlay2 = output_frame.copy()
                cv2.fillPoly(overlay2, [locked_pts], (0, 180, 255))
                output_frame = cv2.addWeighted(overlay2, 0.08 * progress,
                                               output_frame, 1 - 0.08 * progress, 0)

        # ── STATUS BAR ──
        if status_timer > 0:
            alpha   = min(1.0, status_timer / 30.0)
            overlay = output_frame.copy()
            cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
            output_frame = cv2.addWeighted(overlay, 0.55 * alpha, output_frame, 1 - 0.55 * alpha, 0)
            cv2.putText(output_frame, status_message,
                        (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            status_timer -= 1

        cv2.imshow(WIN_NAME, output_frame)

        # ── DEFERRED SAVE: now output_frame is fully composited ──
        if save_pending:
            saved_path   = save_capture(output_frame, locked_pts)
            save_pending = False
            status_message = f"Saved!  {os.path.basename(saved_path)}"
            status_timer   = 150

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()