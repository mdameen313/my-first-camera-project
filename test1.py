import cv2
from ultralytics import YOLO
import mediapipe as mp
import numpy as np
import time

# ─────────────────────────────────────────────
#  Model & hands setup
# ─────────────────────────────────────────────
# Upgraded to yolov8s-seg for better mask quality (still fast enough for real-time)
model = YOLO('yolov8s-seg.pt')

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# ─────────────────────────────────────────────
#  Mode states
# ─────────────────────────────────────────────
MOVE_MODE = 0
COPY_MODE = 1
current_mode = COPY_MODE

# ─────────────────────────────────────────────
#  Global state
# ─────────────────────────────────────────────
picked_object_img   = None
picked_object_mask  = None
picked_bbox         = None
moving              = False
offset              = (0, 0)
objects_on_screen   = []
background_patches  = {}   # pos_key -> inpainted patch

# Smooth drag state
smooth_x = 0
smooth_y = 0
DRAG_SMOOTHING = 0.35       # 0 = instant, 1 = never moves

# ─────────────────────────────────────────────
#  UI layout
# ─────────────────────────────────────────────
BUTTON_WIDTH  = 150
BUTTON_HEIGHT = 60
MOVE_BUTTON   = (50,  50, 50  + BUTTON_WIDTH, 50  + BUTTON_HEIGHT)
COPY_BUTTON   = (220, 50, 220 + BUTTON_WIDTH, 50  + BUTTON_HEIGHT)

IGNORE_CLASSES = ['person', 'hand', 'handbag', 'backpack', 'suitcase', 'sports ball']

# ─────────────────────────────────────────────
#  Camera init & clean background capture
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Camera resolution: {width}x{height}")
print("Capturing clean background — please step out of frame for 2 seconds...")

# Capture a clean background by averaging the first 60 frames
# (no objects/people ideally — used as the best possible fill source)
bg_frames = []
warmup_count = 0
while warmup_count < 60:
    ret, f = cap.read()
    if ret:
        f = cv2.flip(f, 1)
        bg_frames.append(f.astype(np.float32))
        warmup_count += 1
        if warmup_count % 20 == 0:
            print(f"  Background capture: {warmup_count}/60")

clean_background = np.median(np.stack(bg_frames, axis=0), axis=0).astype(np.uint8)
print("Clean background captured!")

# ─────────────────────────────────────────────
#  ScreenObject
# ─────────────────────────────────────────────
class ScreenObject:
    def __init__(self, img, mask, position, is_moved=False):
        self.img      = img
        self.mask     = mask
        self.position = position
        self.is_moved = is_moved
        self.size     = img.shape[:2]

# ─────────────────────────────────────────────
#  Hand / gesture helpers
# ─────────────────────────────────────────────
def detect_pinch(landmarks, threshold=0.05):
    thumb = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    index = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    dist  = np.sqrt((thumb.x - index.x)**2 + (thumb.y - index.y)**2)
    return dist < threshold, dist

def get_pinch_point(hand_landmarks, w, h):
    thumb = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    px = int(((thumb.x + index.x) / 2) * w)
    py = int(((thumb.y + index.y) / 2) * h)
    return (px, py)

def point_in_box(x, y, box):
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2

def point_near_object_edge(x, y, box, threshold=25):
    x1, y1, x2, y2 = box
    near_left   = abs(x - x1) <= threshold and y1 <= y <= y2
    near_right  = abs(x - x2) <= threshold and y1 <= y <= y2
    near_top    = abs(y - y1) <= threshold and x1 <= x <= x2
    near_bottom = abs(y - y2) <= threshold and x1 <= x <= x2
    return near_left or near_right or near_top or near_bottom

def is_hand_in_box(box, hand_landmarks, w, h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    for lm in hand_landmarks.landmark:
        lx = int(lm.x * w)
        ly = int(lm.y * h)
        if x1 <= lx <= x2 and y1 <= ly <= y2:
            return True
        if np.sqrt((lx - cx)**2 + (ly - cy)**2) < 50:
            return True
    return False

# ─────────────────────────────────────────────
#  Mask creation  (unchanged logic, slightly cleaner)
# ─────────────────────────────────────────────
def create_object_mask(mask, bbox, frame_shape):
    x1, y1, x2, y2 = bbox
    h_m, w_m = mask.shape
    fh, fw   = frame_shape[:2]

    mx1 = max(0, int(x1 * w_m / fw))
    my1 = max(0, int(y1 * h_m / fh))
    mx2 = min(w_m, int(x2 * w_m / fw))
    my2 = min(h_m, int(y2 * h_m / fh))

    if mx2 <= mx1 or my2 <= my1:
        return None

    region = mask[my1:my2, mx1:mx2]
    if region.size == 0:
        return None

    oh, ow = y2 - y1, x2 - x1
    if oh <= 0 or ow <= 0:
        return None

    resized = cv2.resize(region, (ow, oh))
    _, binary = cv2.threshold(resized, 0.3, 1.0, cv2.THRESH_BINARY)
    binary = (binary * 255).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.erode(binary,  kernel, iterations=1)
    binary = cv2.dilate(binary, kernel, iterations=1)
    binary = cv2.GaussianBlur(binary, (5, 5), 0)
    _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    return binary

# ─────────────────────────────────────────────
#  NEW: Inpaint-based background fill
#  Uses OpenCV TELEA inpainting for realistic hole-filling.
#  Falls back to clean_background region if inpainting is poor.
# ─────────────────────────────────────────────
def create_inpainted_background(frame, bbox, seg_mask=None):
    """
    Returns a patch the same size as bbox that realistically fills the
    area where the object was.

    Priority:
      1. Blend: inpainted live frame  +  clean background region
      2. Fallback: clean background region alone
      3. Last resort: basic color fill
    """
    x1, y1, x2, y2 = bbox
    h_obj = y2 - y1
    w_obj = x2 - x1

    if h_obj <= 0 or w_obj <= 0:
        return None

    # ── Strategy 1: OpenCV inpainting on the live frame ──────────────────
    try:
        # Build an inpaint mask: 255 inside object region, 0 outside
        inpaint_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        if seg_mask is not None:
            # Use the precise segmentation mask
            seg_resized = cv2.resize(seg_mask, (w_obj, h_obj))
            _, seg_bin  = cv2.threshold(seg_resized, 127, 255, cv2.THRESH_BINARY)
            # Dilate slightly so inpainting has full coverage
            dil_kernel  = np.ones((7, 7), np.uint8)
            seg_bin     = cv2.dilate(seg_bin, dil_kernel, iterations=1)
            inpaint_mask[y1:y2, x1:x2] = seg_bin
        else:
            inpaint_mask[y1:y2, x1:x2] = 255

        inpainted = cv2.inpaint(frame, inpaint_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        live_patch = inpainted[y1:y2, x1:x2].copy()
    except Exception:
        live_patch = None

    # ── Strategy 2: Clean background region ──────────────────────────────
    try:
        clean_patch = clean_background[y1:y2, x1:x2].copy()
    except Exception:
        clean_patch = None

    # ── Blend both strategies if available ───────────────────────────────
    if live_patch is not None and clean_patch is not None:
        # Weighted blend — live inpainting handles dynamic backgrounds,
        # clean BG adds real texture for static scenes
        patch = cv2.addWeighted(live_patch, 0.6, clean_patch, 0.4, 0)
    elif live_patch is not None:
        patch = live_patch
    elif clean_patch is not None:
        patch = clean_patch
    else:
        # Last resort
        patch = np.full((h_obj, w_obj, 3), (180, 180, 180), dtype=np.uint8)

    # Gentle final blur to hide any seam
    patch = cv2.GaussianBlur(patch, (3, 3), 0.8)
    return patch

# ─────────────────────────────────────────────
#  NEW: Feathered overlay  (soft blended edges)
# ─────────────────────────────────────────────
def overlay_object_feathered(frame, obj_img, mask, position, feather_radius=15):
    """
    Overlays obj_img onto frame with a feathered (soft) edge using the mask.
    Much more realistic than hard binary blending.
    """
    if obj_img is None or mask is None:
        return frame

    x, y   = position
    h_obj, w_obj = obj_img.shape[:2]
    h_fr,  w_fr  = frame.shape[:2]

    x1 = max(x, 0);      y1 = max(y, 0)
    x2 = min(x + w_obj, w_fr); y2 = min(y + h_obj, h_fr)

    if x1 >= x2 or y1 >= y2:
        return frame

    ox1 = x1 - x;  oy1 = y1 - y
    ox2 = ox1 + (x2 - x1);  oy2 = oy1 + (y2 - y1)

    frame_region = frame[y1:y2, x1:x2].astype(np.float32)
    obj_region   = obj_img[oy1:oy2, ox1:ox2].astype(np.float32)

    # Build soft alpha from mask
    mask_crop = mask[oy1:oy2, ox1:ox2]
    if mask_crop.shape[:2] != obj_region.shape[:2]:
        mask_crop = cv2.resize(mask_crop, (obj_region.shape[1], obj_region.shape[0]))

    # Feather: blur the binary mask to get smooth alpha
    alpha = mask_crop.astype(np.float32) / 255.0
    ksize = feather_radius * 2 + 1
    alpha = cv2.GaussianBlur(alpha, (ksize, ksize), feather_radius / 3.0)
    alpha = np.clip(alpha, 0, 1)

    if alpha.ndim == 2:
        alpha = alpha[:, :, np.newaxis]

    blended = obj_region * alpha + frame_region * (1.0 - alpha)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame

# ─────────────────────────────────────────────
#  NEW: Drop shadow
# ─────────────────────────────────────────────
def add_drop_shadow(frame, position, obj_size, mask,
                    shadow_offset=(6, 8), blur_radius=18, opacity=0.45):
    """
    Draws a soft drop shadow beneath the object.
    shadow_offset: (dx, dy) pixels the shadow is shifted
    """
    x, y   = position
    h_obj, w_obj = obj_size
    dx, dy = shadow_offset
    sx, sy = x + dx, y + dy

    h_fr, w_fr = frame.shape[:2]

    # Clamp shadow region to frame
    sx1 = max(sx, 0);       sy1 = max(sy, 0)
    sx2 = min(sx + w_obj, w_fr); sy2 = min(sy + h_obj, h_fr)
    if sx1 >= sx2 or sy1 >= sy2:
        return frame

    mx1 = sx1 - sx;  my1 = sy1 - sy
    mx2 = mx1 + (sx2 - sx1); my2 = my1 + (sy2 - sy1)

    # Shadow shape from mask
    if mask is not None:
        shadow_mask = mask[my1:my2, mx1:mx2].copy()
        if shadow_mask.shape[:2] != (sy2 - sy1, sx2 - sx1):
            shadow_mask = cv2.resize(shadow_mask, (sx2 - sx1, sy2 - sy1))
    else:
        shadow_mask = np.full((sy2 - sy1, sx2 - sx1), 255, dtype=np.uint8)

    # Blur mask to get soft shadow
    ksize = blur_radius * 2 + 1
    shadow_alpha = cv2.GaussianBlur(shadow_mask.astype(np.float32) / 255.0,
                                    (ksize, ksize), blur_radius / 3.0)
    shadow_alpha = np.clip(shadow_alpha * opacity, 0, 1)[:, :, np.newaxis]

    frame_region = frame[sy1:sy2, sx1:sx2].astype(np.float32)
    # Shadow color = black
    shadow_color = np.zeros_like(frame_region)
    blended = frame_region * (1.0 - shadow_alpha) + shadow_color * shadow_alpha
    frame[sy1:sy2, sx1:sx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame

# ─────────────────────────────────────────────
#  NEW: Lighting match
#  Adjusts object brightness/color to match the destination background.
# ─────────────────────────────────────────────
def match_lighting(obj_img, mask, dest_frame, dest_position):
    """
    Shifts the object's LAB lightness and color to better match
    the region of dest_frame it is being placed over.
    """
    if obj_img is None or mask is None:
        return obj_img

    x, y = dest_position
    h_obj, w_obj = obj_img.shape[:2]
    h_fr, w_fr   = dest_frame.shape[:2]

    x1 = max(x, 0);      y1 = max(y, 0)
    x2 = min(x + w_obj, w_fr); y2 = min(y + h_obj, h_fr)
    if x1 >= x2 or y1 >= y2:
        return obj_img

    bg_region = dest_frame[y1:y2, x1:x2]
    if bg_region.size == 0:
        return obj_img

    try:
        # Convert both to LAB
        obj_lab = cv2.cvtColor(obj_img,  cv2.COLOR_BGR2LAB).astype(np.float32)
        bg_lab  = cv2.cvtColor(bg_region, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Only use masked pixels for mean calculation
        mask_bool = mask > 127
        if not np.any(mask_bool):
            return obj_img

        obj_L_mean = np.mean(obj_lab[:, :, 0][mask_bool[:obj_lab.shape[0], :obj_lab.shape[1]]])
        bg_L_mean  = np.mean(bg_lab[:, :, 0])

        # Gentle lightness shift (max ±40 to avoid over-correction)
        L_shift = np.clip(bg_L_mean - obj_L_mean, -40, 40) * 0.5

        obj_lab[:, :, 0] = np.clip(obj_lab[:, :, 0] + L_shift, 0, 255)

        result = cv2.cvtColor(obj_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        return result
    except Exception:
        return obj_img

# ─────────────────────────────────────────────
#  UI draw helpers
# ─────────────────────────────────────────────
def draw_ui(frame, mode):
    h, w = frame.shape[:2]

    mode_text  = "CURRENT MODE: MOVE" if mode == MOVE_MODE else "CURRENT MODE: COPY"
    mode_color = (0, 100, 255) if mode == MOVE_MODE else (255, 100, 0)

    cv2.rectangle(frame, (10, 10), (400, 50), (40, 40, 40), -1)
    cv2.putText(frame, mode_text, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)

    # Move button
    mc = (0, 0, 200) if mode == MOVE_MODE else (80, 80, 80)
    cv2.rectangle(frame, MOVE_BUTTON[:2], MOVE_BUTTON[2:], mc, -1)
    cv2.rectangle(frame, MOVE_BUTTON[:2], MOVE_BUTTON[2:], (255, 255, 255), 2)
    cv2.putText(frame, "MOVE",
                (MOVE_BUTTON[0] + 30, MOVE_BUTTON[1] + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Copy button
    cc = (200, 0, 0) if mode == COPY_MODE else (80, 80, 80)
    cv2.rectangle(frame, COPY_BUTTON[:2], COPY_BUTTON[2:], cc, -1)
    cv2.rectangle(frame, COPY_BUTTON[:2], COPY_BUTTON[2:], (255, 255, 255), 2)
    cv2.putText(frame, "COPY",
                (COPY_BUTTON[0] + 30, COPY_BUTTON[1] + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Instructions
    instructions = [
        "INSTRUCTIONS:",
        "1. Click MOVE or COPY button first",
        "2. Pinch near object edge to grab",
        "3. Drag while pinching to move/copy",
        "4. Release pinch to drop   |   R = reset",
    ]
    for i, txt in enumerate(instructions):
        size  = 0.7 if i == 0 else 0.55
        color = (255, 255, 255) if i == 0 else (200, 200, 200)
        cv2.putText(frame, txt, (20, h - 130 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, size, color, 1 + (i == 0))

    return frame

def check_button_click(x, y):
    global current_mode
    if point_in_box(x, y, MOVE_BUTTON):
        current_mode = MOVE_MODE
        print("Mode → MOVE")
        return True
    if point_in_box(x, y, COPY_BUTTON):
        current_mode = COPY_MODE
        print("Mode → COPY")
        return True
    return False

# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
print("Press ESC to exit | R to reset")

last_click_time = 0
click_cooldown  = 30
frame_count     = 0

# Cache previous detection results (reused on non-detection frames)
boxes   = []
masks_d = []
classes = []

# FPS tracking
fps_timer = time.time()
fps_display = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame_count += 1
    frame = cv2.flip(frame, 1)
    display_frame = frame.copy()
    display_frame = draw_ui(display_frame, current_mode)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ── YOLO detection every 3rd frame ──────────────────────────────────
    if frame_count % 3 == 0:
        results  = model(rgb, verbose=False)[0]
        boxes    = results.boxes.xyxy.cpu().numpy()  if results.boxes  else []
        masks_d  = results.masks.data.cpu().numpy()  if results.masks  else []
        classes  = results.boxes.cls.cpu().numpy()   if results.boxes  else []

    # ── Hand detection every frame ──────────────────────────────────────
    results_hands = hands.process(rgb)

    pinch_point  = None
    is_pinching  = False

    # Build list of selectable objects in this frame
    current_frame_objects = []
    for i, (box, cls_id) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = map(int, box)
        class_name = model.names[int(cls_id)]
        if class_name.lower() in [c.lower() for c in IGNORE_CLASSES]:
            continue
        if (x2 - x1) * (y2 - y1) < 500:
            continue
        current_frame_objects.append((i, box, class_name))
        pos_key = f"{x1},{y1},{x2},{y2}"
        if pos_key not in background_patches:
            cv2.rectangle(display_frame, (x1 - 25, y1 - 25), (x2 + 25, y2 + 25),
                          (255, 255, 255), 1)

    # ── Hand landmark + pinch detection ─────────────────────────────────
    if results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            mp_draw.draw_landmarks(display_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            is_pinch, _ = detect_pinch(hand_landmarks.landmark)
            if is_pinch:
                is_pinching = True
                pinch_point = get_pinch_point(hand_landmarks, width, height)
                cv2.circle(display_frame, pinch_point, 15, (0, 0, 255), cv2.FILLED)
                cv2.circle(display_frame, pinch_point, 20, (0, 0, 255), 2)

    # ── Pinch interaction ────────────────────────────────────────────────
    if is_pinching and pinch_point is not None:

        # Button check
        if not moving and frame_count - last_click_time > click_cooldown:
            if check_button_click(pinch_point[0], pinch_point[1]):
                last_click_time = frame_count
                cv2.circle(display_frame, pinch_point, 25, (255, 255, 0), 3)

        if not moving:
            # Find best object to pick up
            best_object   = None
            best_distance = float('inf')

            for obj_idx, box, class_name in current_frame_objects:
                x1, y1, x2, y2 = map(int, box)
                if point_near_object_edge(pinch_point[0], pinch_point[1], (x1, y1, x2, y2)):
                    cx = (x1 + x2) // 2;  cy = (y1 + y2) // 2
                    dist = np.hypot(pinch_point[0] - cx, pinch_point[1] - cy)
                    hand_inside = False
                    if results_hands.multi_hand_landmarks:
                        for hl in results_hands.multi_hand_landmarks:
                            if is_hand_in_box((x1, y1, x2, y2), hl, width, height):
                                hand_inside = True
                                break
                    if not hand_inside and dist < best_distance:
                        best_distance = dist
                        best_object   = (obj_idx, box, class_name)

            if best_object is not None:
                obj_idx, box, class_name = best_object
                x1, y1, x2, y2 = map(int, box)

                if masks_d is not None and obj_idx < len(masks_d):
                    obj_mask = create_object_mask(masks_d[obj_idx], (x1, y1, x2, y2), frame.shape)

                    if obj_mask is not None:
                        obj_img = frame[y1:y2, x1:x2].copy()

                        picked_object_img  = obj_img
                        picked_object_mask = obj_mask
                        picked_bbox        = [x1, y1, x2, y2]
                        offset             = (pinch_point[0] - x1, pinch_point[1] - y1)
                        smooth_x           = float(x1)
                        smooth_y           = float(y1)

                        print(f"{'Copying' if current_mode == COPY_MODE else 'Moving'} {class_name}")

                        # ── MOVE MODE: inpaint background immediately ──
                        if current_mode == MOVE_MODE:
                            seg_mask_raw = masks_d[obj_idx] if obj_idx < len(masks_d) else None
                            patch = create_inpainted_background(
                                frame, (x1, y1, x2, y2),
                                seg_mask=obj_mask
                            )
                            if patch is not None:
                                pos_key = f"{x1},{y1},{x2},{y2}"
                                background_patches[pos_key] = patch
                                print("Inpainted background stored")

                        moving = True

        else:
            # ── Dragging (smooth interpolation) ─────────────────────────
            target_x = pinch_point[0] - offset[0]
            target_y = pinch_point[1] - offset[1]

            smooth_x = smooth_x + DRAG_SMOOTHING * (target_x - smooth_x)
            smooth_y = smooth_y + DRAG_SMOOTHING * (target_y - smooth_y)

            if picked_object_img is not None:
                obj_h, obj_w = picked_object_img.shape[:2]
                margin = 20

                new_x = int(np.clip(smooth_x, margin, width  - obj_w - margin))
                new_y = int(np.clip(smooth_y, margin + 100, height - obj_h - margin))

                picked_bbox[0] = new_x
                picked_bbox[1] = new_y
                picked_bbox[2] = new_x + obj_w
                picked_bbox[3] = new_y + obj_h

                # Apply lighting match for live preview
                preview_img = match_lighting(
                    picked_object_img, picked_object_mask,
                    display_frame, (new_x, new_y)
                )

                # Draw shadow then object
                display_frame = add_drop_shadow(
                    display_frame, (new_x, new_y), (obj_h, obj_w),
                    picked_object_mask
                )
                display_frame = overlay_object_feathered(
                    display_frame, preview_img, picked_object_mask, (new_x, new_y)
                )

                # Subtle dashed bounding box during drag
                cv2.rectangle(display_frame, (new_x, new_y),
                              (new_x + obj_w, new_y + obj_h),
                              (0, 255, 255), 1)

    else:
        # ── Release: drop object ─────────────────────────────────────────
        if moving:
            print("Object dropped")
            if (picked_object_img  is not None and
                picked_object_mask is not None and
                picked_bbox        is not None):

                nx, ny = picked_bbox[0], picked_bbox[1]

                # Final lighting-matched object
                final_img = match_lighting(
                    picked_object_img, picked_object_mask,
                    frame, (nx, ny)
                )

                moved_obj = ScreenObject(
                    final_img,
                    picked_object_mask.copy(),
                    (nx, ny),
                    is_moved=(current_mode == MOVE_MODE)
                )
                objects_on_screen.append(moved_obj)
                mode_text = "moved" if current_mode == MOVE_MODE else "copied"
                print(f"Object {mode_text} to ({nx}, {ny})")

            picked_object_img  = None
            picked_object_mask = None
            picked_bbox        = None
            moving             = False

    # ── Apply stored background patches (inpainted holes) ───────────────
    for pos_key, patch in background_patches.items():
        coords = list(map(int, pos_key.split(',')))
        if len(coords) == 4:
            bx1, by1, bx2, by2 = coords
            ph, pw = patch.shape[:2]
            if bx2 - bx1 == pw and by2 - by1 == ph:
                display_frame[by1:by2, bx1:bx2] = patch

    # ── Render permanent objects (shadow → object) ───────────────────────
    for obj in objects_on_screen:
        ox, oy = obj.position
        oh, ow = obj.img.shape[:2]

        display_frame = add_drop_shadow(
            display_frame, (ox, oy), (oh, ow), obj.mask
        )
        display_frame = overlay_object_feathered(
            display_frame, obj.img, obj.mask, (ox, oy)
        )

        # Subtle label (no box clutter)
        label = "MOVED" if obj.is_moved else "COPIED"
        color = (50, 200, 50) if not obj.is_moved else (50, 100, 255)
        cv2.putText(display_frame, label, (ox, oy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # ── HUD: status & FPS ───────────────────────────────────────────────
    fps_now = time.time()
    if fps_now - fps_timer >= 0.5:
        fps_display = frame_count / (fps_now - fps_timer + 1e-6)
        fps_timer   = fps_now
        frame_count = 0  # reset counter every half-second window

    status = (f"{'DRAGGING' if moving else 'READY'} | "
              f"Objects: {len(objects_on_screen)} | "
              f"FPS: {fps_display:.1f}")
    cv2.putText(display_frame, status, (width - 430, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    cv2.imshow("AI Object Manipulation", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key in (ord('r'), ord('R')):
        objects_on_screen  = []
        background_patches = {}
        print("Reset — all objects cleared")
    elif key in (ord('b'), ord('B')):
        # Recapture clean background on demand
        print("Recapturing background — clear the scene...")
        bg_frames = []
        for _ in range(60):
            ret2, f2 = cap.read()
            if ret2:
                bg_frames.append(cv2.flip(f2, 1).astype(np.float32))
        if bg_frames:
            clean_background = np.median(np.stack(bg_frames), axis=0).astype(np.uint8)
            print("Background updated!")

cap.release()
cv2.destroyAllWindows()