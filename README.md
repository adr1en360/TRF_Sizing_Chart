# Body Measurement Script

This Python script estimates body measurements (shoulder, chest, waist, hip widths, and leg length) from a 2D image or a live webcam feed. It uses **Google MediaPipe Pose** for keypoint detection and segmentation.

## Requirements

*   Python 3.7+
*   `mediapipe`
*   `opencv-python`
*   `numpy`

Install dependencies:
```bash
pip install mediapipe opencv-python numpy
```

## Usage

### 1. Static Image Mode
Provide the path to an image and the person's height in centimeters.

```bash
python body_measure.py path/to/image.jpg 180
```
*   `180` is the height in cm.
*   The script will print the measurements to the console and save a `debug_output.jpg` with the visualized landmarks.

### 2. Live Webcam Mode
Use `webcam` or `0` as the source argument.

```bash
python body_measure.py webcam 180
```
*   A window will open showing the live feed with real-time measurements overlayed.
*   Press `q` to quit the live feed.

## How it Works

1.  **Pose Estimation:** MediaPipe detects 33 body landmarks (shoulders, hips, knees, ankles, etc.).
2.  **Calibration:** The script calculates the person's pixel height (from estimated top-of-head to bottom-of-feet) and compares it to the provided real-world height (e.g., 180cm) to establish a `cm_per_pixel` ratio.
3.  **Smart Width Measurement:** Instead of just measuring distance between joints (which ignores body fat/muscle), the script uses the **segmentation mask**. It starts from the center of the body (spine) and scans left/right until it hits the edge of the person's silhouette. This provides a much more accurate "width" measurement for Chest, Waist, and Hips.
4.  **Circumference Estimation:** Since a 2D image cannot measure depth, circumferences are *estimated* by multiplying the width by a factor (default 2.5x).

## Limitations

*   **2D vs 3D:** This is a 2D approximation. It assumes the person is facing the camera directly (A-pose or T-pose). Side views or twisted poses will yield incorrect results.
*   **Calibration:** The accuracy depends heavily on the person standing fully upright and the entire body (head to toe) being visible in the frame.
*   **Clothing:** Loose clothing will inflate the width measurements. Tight-fitting clothes or swimwear yield the best results.

## Performance Note
The script is optimized for live feeds by initializing the Machine Learning model once and processing frames in a loop. It runs smoothly on standard CPUs.
