# Body Measurement & Sizing Tool

This tool estimates body measurements (Chest, Waist, Hip, Inseam) and UK Clothing Size using two photos (Front and Side) and the user's height.

It uses **Computer Vision (MediaPipe)** to detect body landmarks and **Geometry** to calculate dimensions.

## Prerequisites

- Python 3.7+
- A camera (smartphone is fine)

## Installation

1. Clone this repository.
2. Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Take Photos

For the best results, follow these guidelines:

1.  **Clothing:** Wear **tight-fitting clothes** (e.g., activewear) or tuck in your shirt. Baggy clothes will result in incorrect (too large) measurements.
2.  **Camera Position:** Place the camera at **waist height**, holding it vertically. Do not tilt the phone up or down.
3.  **Distance:** Stand far enough back so your **full body** (from head to feet) is visible in the frame.
4.  **Poses:**
    *   **Front:** Stand straight, feet shoulder-width apart, arms slightly away from the body (A-pose).
    *   **Side:** Turn 90 degrees. Stand straight, arms relaxed by your side (but clearly visible).
5.  **Height:** Know your exact height in centimeters (cm).

## Usage

Run the script from the command line:

```bash
python body_measure.py <front_image_path> <side_image_path> <height_in_cm> [gender]
```

**Arguments:**
*   `front_image_path`: Path to the front-facing photo.
*   `side_image_path`: Path to the side-facing photo.
*   `height_in_cm`: The person's height in cm (e.g., 180).
*   `gender` (Optional): `male` or `female`. Defaults to `female`.

**Example:**

```bash
python body_measure.py my_front.jpg my_side.jpg 175 female
```

## Output

The script will print:
1.  **Calibration:** Pixels per cm ratio.
2.  **Measurements:** Estimated Chest, Waist, Hips, and Inseam in cm.
3.  **UK Size:** The estimated UK clothing size based on standard charts.

## Testing

### Unit Tests
You can run the included unit tests to verify the mathematical logic (geometry formulas and sizing charts) without needing images:

```bash
python test_calculations.py
```

### Manual Testing with Images
1. Take a front and side photo as described above.
2. Run the `body_measure.py` script with your photos and height.
3. Compare the output measurements with your known real-world measurements.
