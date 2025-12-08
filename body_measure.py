import cv2
import mediapipe as mp
import numpy as np
import argparse
import math

class BodyMeasurer:
    def __init__(self, static_image_mode=True):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.5
        )

    def calculate_distance(self, p1, p2):
        """Calculates Euclidean distance between two points (x, y)."""
        return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

    def get_body_width_at_y(self, mask, y, center_x, threshold=0.5):
        """
        Calculates the width of the body mask at a specific Y-coordinate.
        Starts from the center_x and expands outwards to find the edges.
        """
        height, width = mask.shape
        y = int(y)
        center_x = int(center_x)

        if y < 0 or y >= height or center_x < 0 or center_x >= width:
            return 0

        row = mask[y, :]

        # Check if center is within the body (mask > threshold)
        if row[center_x] < threshold:
            # Try to find the nearest "on" pixel nearby
            search_range = 50
            found = False
            for offset in range(1, search_range):
                if center_x + offset < width and row[center_x + offset] > threshold:
                    center_x += offset
                    found = True
                    break
                if center_x - offset >= 0 and row[center_x - offset] > threshold:
                    center_x -= offset
                    found = True
                    break
            if not found:
                return 0

        # Scan Left
        left_edge = center_x
        while left_edge > 0 and row[left_edge] > threshold:
            left_edge -= 1

        # Scan Right
        right_edge = center_x
        while right_edge < width - 1 and row[right_edge] > threshold:
            right_edge += 1

        return right_edge - left_edge

    def process_frame(self, image, user_height_cm):
        """
        Processes a single frame (image) and returns the measurements and the annotated image.
        """
        image_height, image_width, _ = image.shape
        annotated_image = image.copy()

        # Run MediaPipe Pose
        results = self.pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if not results.pose_landmarks:
            return None, annotated_image

        # Draw landmarks
        self.mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style())

        landmarks = results.pose_landmarks.landmark

        # Helper to get pixel coordinates
        def get_coords(landmark_idx):
            lm = landmarks[landmark_idx]
            return (lm.x * image_width, lm.y * image_height)

        # --- Calibration (Height) ---
        nose = get_coords(self.mp_pose.PoseLandmark.NOSE)
        left_eye = get_coords(self.mp_pose.PoseLandmark.LEFT_EYE)
        right_eye = get_coords(self.mp_pose.PoseLandmark.RIGHT_EYE)

        eye_midpoint = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)

        nose_eye_dist = self.calculate_distance(nose, eye_midpoint)

        if nose_eye_dist > 0:
            dx = eye_midpoint[0] - nose[0]
            dy = eye_midpoint[1] - nose[1]
            dx /= nose_eye_dist
            dy /= nose_eye_dist

            top_of_head = (eye_midpoint[0] + dx * nose_eye_dist * 3.0,
                           eye_midpoint[1] + dy * nose_eye_dist * 3.0)
        else:
            top_of_head = eye_midpoint

        l_heel = get_coords(self.mp_pose.PoseLandmark.LEFT_HEEL)
        r_heel = get_coords(self.mp_pose.PoseLandmark.RIGHT_HEEL)
        l_foot_index = get_coords(self.mp_pose.PoseLandmark.LEFT_FOOT_INDEX)
        r_foot_index = get_coords(self.mp_pose.PoseLandmark.RIGHT_FOOT_INDEX)

        lowest_y = max(l_heel[1], r_heel[1], l_foot_index[1], r_foot_index[1])
        feet_mid_x = (l_heel[0] + r_heel[0]) / 2
        bottom_point = (feet_mid_x, lowest_y)

        pixel_height = abs(bottom_point[1] - top_of_head[1])

        if pixel_height == 0:
            return None, annotated_image

        cm_per_pixel = user_height_cm / pixel_height

        # --- Measurements ---
        l_shoulder = get_coords(self.mp_pose.PoseLandmark.LEFT_SHOULDER)
        r_shoulder = get_coords(self.mp_pose.PoseLandmark.RIGHT_SHOULDER)
        l_hip = get_coords(self.mp_pose.PoseLandmark.LEFT_HIP)
        r_hip = get_coords(self.mp_pose.PoseLandmark.RIGHT_HIP)

        # Center Line (Spine approximation)
        shoulder_center = ((l_shoulder[0] + r_shoulder[0])/2, (l_shoulder[1] + r_shoulder[1])/2)
        hip_center = ((l_hip[0] + r_hip[0])/2, (l_hip[1] + r_hip[1])/2)

        # Calculate Widths using Mask and Center Line
        waist_width_cm = 0
        hip_width_cm = 0
        chest_width_cm = 0

        if results.segmentation_mask is not None:
            mask = results.segmentation_mask

            # Chest (at Shoulder level)
            chest_width_px = self.get_body_width_at_y(mask, shoulder_center[1], shoulder_center[0])
            chest_width_cm = chest_width_px * cm_per_pixel

            # Waist (Midpoint between Shoulder and Hip)
            waist_y = (shoulder_center[1] + hip_center[1]) / 2
            # Interpolate center x at waist
            waist_center_x = (shoulder_center[0] + hip_center[0]) / 2

            waist_width_px = self.get_body_width_at_y(mask, waist_y, waist_center_x)
            waist_width_cm = waist_width_px * cm_per_pixel

            # Hip (at Hip level)
            hip_width_px = self.get_body_width_at_y(mask, hip_center[1], hip_center[0])
            hip_width_cm = hip_width_px * cm_per_pixel

        # Fallbacks
        shoulder_width_px = self.calculate_distance(l_shoulder, r_shoulder)
        shoulder_width_cm = shoulder_width_px * cm_per_pixel

        if chest_width_cm == 0: chest_width_cm = shoulder_width_cm
        if hip_width_cm == 0: hip_width_cm = self.calculate_distance(l_hip, r_hip) * cm_per_pixel
        if waist_width_cm == 0: waist_width_cm = hip_width_cm * 0.85

        # Leg Length
        l_leg = self.calculate_distance(l_hip, get_coords(self.mp_pose.PoseLandmark.LEFT_KNEE)) + \
                self.calculate_distance(get_coords(self.mp_pose.PoseLandmark.LEFT_KNEE), get_coords(self.mp_pose.PoseLandmark.LEFT_ANKLE))
        r_leg = self.calculate_distance(r_hip, get_coords(self.mp_pose.PoseLandmark.RIGHT_KNEE)) + \
                self.calculate_distance(get_coords(self.mp_pose.PoseLandmark.RIGHT_KNEE), get_coords(self.mp_pose.PoseLandmark.RIGHT_ANKLE))

        leg_length_px = (l_leg + r_leg) / 2
        leg_length_cm = leg_length_px * cm_per_pixel

        measurements = {
            "shoulder_width_cm": shoulder_width_cm,
            "chest_width_cm": chest_width_cm,
            "waist_width_cm": waist_width_cm,
            "hip_width_cm": hip_width_cm,
            "leg_length_cm": leg_length_cm
        }

        # Draw measurement lines (Simple visualization)
        # Waist Line
        waist_y = int((shoulder_center[1] + hip_center[1]) / 2)
        cv2.line(annotated_image, (0, waist_y), (image_width, waist_y), (255, 0, 0), 1)

        return measurements, annotated_image

    def close(self):
        self.pose.close()

def main():
    parser = argparse.ArgumentParser(description="Estimate body measurements.")
    parser.add_argument("source", help="Path to image file OR 'webcam' for live feed")
    parser.add_argument("height_cm", type=float, help="Height of the person in cm")

    args = parser.parse_args()

    if args.source.lower() in ['webcam', '0']:
        # Live Feed Mode
        measurer = BodyMeasurer(static_image_mode=False)

        # Check if source is digit (camera index) or string
        src = 0 if args.source.lower() in ['0', 'webcam'] else args.source
        cap = cv2.VideoCapture(src)

        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        print("Starting Live Feed. Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                measurements, annotated_frame = measurer.process_frame(frame, args.height_cm)

                # Display measurements on frame
                if measurements:
                    y_pos = 30
                    for key, val in measurements.items():
                        text = f"{key.replace('_cm', '').replace('_', ' ').title()}: {val:.1f} cm"
                        cv2.putText(annotated_frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        y_pos += 25

                cv2.imshow('Body Measurements (Live)', annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            measurer.close()

    else:
        # Static Image Mode
        measurer = BodyMeasurer(static_image_mode=True)
        image = cv2.imread(args.source)
        if image is None:
            print(f"Error: Could not load image {args.source}")
            return

        try:
            measurements, annotated_image = measurer.process_frame(image, args.height_cm)

            if measurements:
                print("-" * 30)
                print(f"Measurements Report")
                print(f"(Based on Height: {args.height_cm} cm)")
                print("-" * 30)
                print(f"Shoulder Width : {measurements['shoulder_width_cm']:.2f} cm")
                print(f"Chest Width    : {measurements['chest_width_cm']:.2f} cm (Est. Circ: {measurements['chest_width_cm']*2.5:.2f} cm)")
                print(f"Waist Width    : {measurements['waist_width_cm']:.2f} cm (Est. Circ: {measurements['waist_width_cm']*2.5:.2f} cm)")
                print(f"Hip Width      : {measurements['hip_width_cm']:.2f} cm (Est. Circ: {measurements['hip_width_cm']*2.5:.2f} cm)")
                print(f"Leg Length     : {measurements['leg_length_cm']:.2f} cm")
                print("-" * 30)

                # Save debug image
                output_filename = "debug_output.jpg"
                cv2.imwrite(output_filename, annotated_image)
                print(f"Debug image saved to '{output_filename}'")
            else:
                print("Could not detect pose/measurements.")
        finally:
            measurer.close()

if __name__ == "__main__":
    main()
