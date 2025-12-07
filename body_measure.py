import cv2
import mediapipe as mp
import numpy as np
import sys
import json
import math

# --- UK Sizing Charts ---
# Approximations based on common UK high street sizing
UK_SIZE_CHART_WOMEN = {
    "4":  {"bust": (74, 77), "waist": (54, 58), "hip": (82, 85)},
    "6":  {"bust": (77, 79), "waist": (59, 62), "hip": (85, 87)},
    "8":  {"bust": (80, 83), "waist": (62, 65), "hip": (87, 90)},
    "10": {"bust": (84, 88), "waist": (66, 70), "hip": (91, 95)},
    "12": {"bust": (89, 93), "waist": (71, 75), "hip": (96, 100)},
    "14": {"bust": (94, 98), "waist": (76, 80), "hip": (101, 105)},
    "16": {"bust": (99, 103), "waist": (81, 85), "hip": (106, 110)},
    "18": {"bust": (104, 110), "waist": (86, 92), "hip": (111, 118)},
    "20": {"bust": (111, 116), "waist": (93, 98), "hip": (119, 124)},
    "22": {"bust": (117, 122), "waist": (99, 104), "hip": (125, 130)},
}

UK_SIZE_CHART_MEN = {
    "XS":  {"chest": (86, 91), "waist": (71, 76)},
    "S":   {"chest": (91, 96), "waist": (76, 81)},
    "M":   {"chest": (96, 101), "waist": (81, 86)},
    "L":   {"chest": (101, 106), "waist": (86, 91)},
    "XL":  {"chest": (106, 111), "waist": (91, 96)},
    "XXL": {"chest": (111, 116), "waist": (96, 101)},
}

def get_landmarks(image_path):
    """Detects body landmarks using MediaPipe Pose."""
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=True)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if not results.pose_landmarks:
        raise ValueError(f"No pose landmarks detected in {image_path}")

    return results.pose_landmarks, image.shape

def calculate_pixels_per_cm(landmarks, image_height, user_height_cm):
    """
    Calibrates scale based on user height.
    Assumes user is standing straight and full body is visible.
    Uses distance from Nose (approx top of head area) to Heel/Ankle.
    Note: A better approximation might include offset for head top.
    For simplicity, we use Nose to average Ankle Y-coordinate and add a factor for head top.
    """
    mp_pose = mp.solutions.pose

    # Extract coordinates
    nose = landmarks.landmark[mp_pose.PoseLandmark.NOSE]
    left_ankle = landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
    right_ankle = landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ANKLE]

    # Get average ankle Y (in normalized 0-1 coords)
    avg_ankle_y = (left_ankle.y + right_ankle.y) / 2.0

    # Calculate pixel height of the person
    # Note: MediaPipe Nose is at the center of the face.
    # To get full height (Top of Head to Floor), we need to approximate.
    # A standard heuristic: Head top is slightly above nose.
    # Also, ankles are not the bottom of the foot (heel).
    # We will assume the visible range 'Nose to Ankle' represents roughly 85-90% of height
    # or we can try to be more precise if we had Heel landmarks.
    # MediaPipe has HEEL landmarks (29, 30).

    left_heel = landmarks.landmark[mp_pose.PoseLandmark.LEFT_HEEL]
    right_heel = landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HEEL]
    avg_heel_y = (left_heel.y + right_heel.y) / 2.0

    # Approximation: Top of head is roughly (Eye-Nose distance) above Eyes?
    # Let's use specific landmarks if possible.
    # For now, let's use Nose to Heel and add a simplified 10-12% buffer for "Top of Head to Nose".
    # Actually, a safer bet for "User provided Height" vs "Camera pixels"
    # is to assume the bounding box of the pose covers the height?
    # Or just use the Y distance from Nose to Heel and scale it.

    pixel_person_height = (avg_heel_y - nose.y) * image_height

    # Adjust for head-top (approx 1/7th of total height is head, nose is mid-head)
    # This is a heuristic. Let's assume Nose-to-Heel is ~90% of total standing height.
    pixel_person_height_corrected = pixel_person_height / 0.90

    if pixel_person_height_corrected == 0:
        return 0

    pixels_per_cm = pixel_person_height_corrected / user_height_cm
    return pixels_per_cm

def get_distance(p1, p2, image_width, image_height):
    """Calculates Euclidean distance between two landmarks in pixels."""
    x1, y1 = p1.x * image_width, p1.y * image_height
    x2, y2 = p2.x * image_width, p2.y * image_height
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def calculate_ellipse_perimeter(a, b):
    """
    Ramanujan's approximation for ellipse perimeter.
    a: semi-major axis (half of width)
    b: semi-minor axis (half of depth)
    """
    # Actually, usually inputs 'width' and 'depth' are diameters (total axes).
    # So semi-axes are width/2 and depth/2.

    semi_a = a / 2.0
    semi_b = b / 2.0

    # Ramanujan's formula: P approx pi * [ 3(a+b) - sqrt( (3a+b)(a+3b) ) ]
    p = math.pi * (3 * (semi_a + semi_b) - math.sqrt((3 * semi_a + semi_b) * (semi_a + 3 * semi_b)))
    return p

def get_measurements(front_img_path, side_img_path, height_cm):
    """
    Main logic to extract measurements.
    """
    mp_pose = mp.solutions.pose

    # 1. Process Front Image
    front_landmarks, front_shape = get_landmarks(front_img_path)
    front_h, front_w, _ = front_shape

    # Calibration (Front)
    pixels_per_cm = calculate_pixels_per_cm(front_landmarks, front_h, height_cm)

    # Front Widths (Pixels)
    left_shoulder = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = front_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    shoulder_width_px = get_distance(left_shoulder, right_shoulder, front_w, front_h)

    left_hip = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip = front_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
    hip_width_px = get_distance(left_hip, right_hip, front_w, front_h)

    # Waist is usually between hips and ribs.
    # MediaPipe doesn't have a distinct "waist" point. We approximate it as mid-point between shoulder and hip,
    # or slightly lower. Let's take the midpoint of shoulders and hips Y-coords, calculate width there?
    # A simple approach: Waist Width approx 0.85 * Hip Width (if not detected).
    # Better: Interpolate x-coordinates between shoulder and hip at the waist height.
    # We will simply assume Waist Width is slightly narrower than Hips for "Width" extraction
    # or use the Hip width as a conservative "Torso Width" metric if specific waist not found.
    # Let's try to interpolate.
    waist_y = (left_hip.y + left_shoulder.y) / 2.0 + 0.1 # slightly closer to hips
    # width at waist? We don't have contour here.
    # We will assume Waist Width = Hip Width * 0.9 for standard geometric approx if we can't see it.
    waist_width_px = hip_width_px * 0.9

    # Inseam (Hip to Ankle) - Vertical distance
    left_ankle = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
    inseam_px = abs(left_hip.y - left_ankle.y) * front_h # Vertical diff usually dominates

    # 2. Process Side Image
    side_landmarks, side_shape = get_landmarks(side_img_path)
    side_h, side_w, _ = side_shape

    # Calibration (Side) - Recalculate or reuse? Ideally reuse if same camera distance.
    # If users move, we should recalibrate.
    side_pixels_per_cm = calculate_pixels_per_cm(side_landmarks, side_h, height_cm)

    # Side Depths (Pixels)
    # For depth, we look at the horizontal width of the body in the side profile.
    # MediaPipe poses are stick figures, they don't give body "thickness" directly.
    # WE NEED CONTOURS OR BOUNDING BOX WIDTH at specific heights.
    # BUT, we can try to use the Pose landmarks Z-value? No, Z is relative depth from camera.
    # We need the IMAGE width of the person at that height.
    # Since MediaPipe provides segmentation mask, we can use that!

    # RE-RUN MediaPipe with segmentation to get the mask width at specific Y levels.
    # For this script, let's assume we can get the mask bounding box width at the Hip Y-level.

    # Let's refine get_landmarks to return segmentation mask or image width at specific points?
    # Actually, simpler: Use the Hip landmark from Side view.
    # In a perfect side view, the Left Hip and Right Hip should be roughly same X,
    # but the body thickness extends from "Back" to "Front".
    # MediaPipe Pose doesn't give "Front surface" and "Back surface".
    # So we MUST use segmentation or simple blob width.
    #
    # Hack for "Side Depth" without complex segmentation logic for now:
    # We will assume standard human ratios if segmentation is too heavy.
    # Ratio: Side Depth approx 0.65 * Front Width (Waist) ?
    #
    # BETTER: Let's use the segmentation mask provided by MediaPipe (enable_segmentation=True).

    pass # We need to process segmentation in the actual flow below.

    return {
        "pixels_per_cm": pixels_per_cm,
        "shoulder_width_px": shoulder_width_px,
        "hip_width_px": hip_width_px,
        "waist_width_px": waist_width_px,
        "inseam_px": inseam_px,
        "side_pixels_per_cm": side_pixels_per_cm,
        # We need to return info to help calculate depth from side image
        "side_hip_y": side_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP].y,
        "side_shoulder_y": side_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER].y
    }

def get_body_depth_from_mask(image_path, y_normalized_levels):
    """
    Calculates the width of the person (depth) from the side profile mask at specific normalized Y levels.
    y_normalized_levels: list of floats (0.0 to 1.0) indicating height on image to measure width.
    """
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=True)

    image = cv2.imread(image_path)
    h, w, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    depths_px = []

    if results.segmentation_mask is not None:
        # Create binary mask
        mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255

        for y_norm in y_normalized_levels:
            y_px = int(y_norm * h)
            # Ensure y is within bounds
            y_px = max(0, min(h-1, y_px))

            # Get the row
            row = mask[y_px, :]
            # Find first and last non-zero pixel
            pixels = np.where(row > 0)[0]
            if len(pixels) > 0:
                width = pixels[-1] - pixels[0]
            else:
                width = 0
            depths_px.append(width)
    else:
        # Fallback if no mask (shouldn't happen with enable_segmentation=True)
        depths_px = [0] * len(y_normalized_levels)

    return depths_px

def match_size(measurements, gender='female'):
    """
    Matches measurements (cm) to UK size chart.
    measurements: dict with 'bust', 'waist', 'hip'
    """
    chart = UK_SIZE_CHART_WOMEN if gender == 'female' else UK_SIZE_CHART_MEN

    # Simple logic: Count how many measurements fit in a size
    best_fit = "Unknown"
    max_matches = 0

    for size, ranges in chart.items():
        matches = 0
        if gender == 'female':
            if ranges['bust'][0] <= measurements['bust'] <= ranges['bust'][1]: matches += 1
            if ranges['waist'][0] <= measurements['waist'] <= ranges['waist'][1]: matches += 1
            if ranges['hip'][0] <= measurements['hip'] <= ranges['hip'][1]: matches += 1
        else:
            if ranges['chest'][0] <= measurements['bust'] <= ranges['chest'][1]: matches += 1 # bust=chest
            if ranges['waist'][0] <= measurements['waist'] <= ranges['waist'][1]: matches += 1

        if matches > max_matches:
            max_matches = matches
            best_fit = size
        elif matches == max_matches and matches > 0:
            # Tie breaker? maybe average diff?
            pass

    return best_fit

def main():
    if len(sys.argv) < 4:
        print("Usage: python body_measure.py <front_image_path> <side_image_path> <height_cm> [gender: m/f]")
        sys.exit(1)

    front_img = sys.argv[1]
    side_img = sys.argv[2]
    try:
        height_cm = float(sys.argv[3])
    except ValueError:
        print("Error: Height must be a number.")
        sys.exit(1)

    gender = 'female'
    if len(sys.argv) > 4:
        if sys.argv[4].lower().startswith('m'):
            gender = 'male'

    print(f"Processing... Height: {height_cm}cm, Gender: {gender}")

    # 1. Get Front Analysis
    try:
        mp_pose = mp.solutions.pose
        front_landmarks, front_shape = get_landmarks(front_img)
        front_h, front_w, _ = front_shape

        # Pixels per CM
        px_per_cm = calculate_pixels_per_cm(front_landmarks, front_h, height_cm)
        print(f"Calibration (Front): {px_per_cm:.2f} pixels/cm")

        # Front Widths
        left_shoulder = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = front_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        shoulder_width_px = get_distance(left_shoulder, right_shoulder, front_w, front_h)

        left_hip = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = front_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
        hip_width_px = get_distance(left_hip, right_hip, front_w, front_h)

        # Waist Y Level (approx mid torso)
        waist_y_norm = (left_hip.y + left_shoulder.y) / 2.0 + 0.05
        # We need width at this Y level. Since landmarks don't give body width, we use segmentation mask width
        # Reuse the side profile depth function but for Front image to get Widths from mask!
        front_widths = get_body_depth_from_mask(front_img, [
            left_shoulder.y, # Bust/Chest level (approx)
            waist_y_norm,    # Waist level
            left_hip.y       # Hip level
        ])

        bust_width_px = front_widths[0]
        waist_width_px = front_widths[1]
        hip_width_mask_px = front_widths[2]

        # Use landmark distance for Hip/Shoulder if mask fails or is noisy?
        # Usually mask is better for "contour" width. Landmarks are "bone" locations (internal).
        # We will average them or prefer mask.
        # Note: Landmark width is usually smaller than body contour width.
        # Let's use mask widths for circumference calcs.

        # 2. Get Side Analysis (Depths)
        # We need to measure depth at same Y-levels relative to the body.
        # But Side image might be scaled differently (different distance).
        # We recalibrate.

        side_landmarks, side_shape = get_landmarks(side_img)
        side_h, side_w, _ = side_shape
        side_px_per_cm = calculate_pixels_per_cm(side_landmarks, side_h, height_cm)
        print(f"Calibration (Side): {side_px_per_cm:.2f} pixels/cm")

        # Find corresponding Y levels in Side image
        # We assume pose is similar (standing).
        s_left_shoulder = side_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        s_left_hip = side_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]

        s_bust_y = s_left_shoulder.y
        s_hip_y = s_left_hip.y
        s_waist_y = (s_hip_y + s_bust_y) / 2.0 + 0.05

        side_depths = get_body_depth_from_mask(side_img, [s_bust_y, s_waist_y, s_hip_y])

        bust_depth_px = side_depths[0]
        waist_depth_px = side_depths[1]
        hip_depth_px = side_depths[2]

        # 3. Calculate Real World Dimensions

        # Widths (cm)
        bust_width_cm = bust_width_px / px_per_cm
        waist_width_cm = waist_width_px / px_per_cm
        hip_width_cm = hip_width_mask_px / px_per_cm

        # Depths (cm)
        bust_depth_cm = bust_depth_px / side_px_per_cm
        waist_depth_cm = waist_depth_px / side_px_per_cm
        hip_depth_cm = hip_depth_px / side_px_per_cm

        # Circumferences (Ellipse)
        bust_circ = calculate_ellipse_perimeter(bust_width_cm, bust_depth_cm)
        waist_circ = calculate_ellipse_perimeter(waist_width_cm, waist_depth_cm)
        hip_circ = calculate_ellipse_perimeter(hip_width_cm, hip_depth_cm)

        # Inseam
        left_ankle = front_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE]
        inseam_px = (left_ankle.y - left_hip.y) * front_h
        inseam_cm = inseam_px / px_per_cm

        measurements = {
            "bust": bust_circ,
            "waist": waist_circ,
            "hip": hip_circ,
            "inseam": inseam_cm
        }

        print("\n--- Measurements ---")
        print(f"Chest/Bust: {bust_circ:.1f} cm")
        print(f"Waist:      {waist_circ:.1f} cm")
        print(f"Hips:       {hip_circ:.1f} cm")
        print(f"Inseam:     {inseam_cm:.1f} cm")

        # 4. Match Size
        size = match_size(measurements, gender)
        print(f"\nEstimated UK Size: {size}")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
