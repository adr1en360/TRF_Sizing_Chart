import unittest
import math
from types import SimpleNamespace
import numpy as np
import body_measure

class TestBodyMeasure(unittest.TestCase):

    def test_calculate_ellipse_perimeter(self):
        # Case 1: Circle (a=b=10) -> Perimeter = 2*pi*r = 31.4159
        p = body_measure.calculate_ellipse_perimeter(10, 10)
        self.assertAlmostEqual(p, 31.4159, places=2)

        # Case 2: Ellipse (a=10, b=5)
        # Ramanujan approx
        p = body_measure.calculate_ellipse_perimeter(10, 5)
        # Expected value approx: 24.22
        self.assertTrue(23 < p < 25)

    def test_calculate_pixels_per_cm(self):
        # Mock Landmarks
        # Nose at 0.1, Heel at 0.9. Height diff = 0.8
        # Image height = 1000px. Pixel diff = 800px.
        # User height = 180cm.
        # Logic:
        # pixel_person_height = (0.9 - 0.1) * 1000 = 800
        # corrected_height = 800 / 0.90 = 888.88
        # px_per_cm = 888.88 / 180 = 4.938

        landmarks = SimpleNamespace(landmark=[SimpleNamespace(x=0, y=0)]*33)
        landmarks.landmark[0] = SimpleNamespace(x=0.5, y=0.1) # Nose
        landmarks.landmark[29] = SimpleNamespace(x=0.5, y=0.9) # Left Heel
        landmarks.landmark[30] = SimpleNamespace(x=0.5, y=0.9) # Right Heel
        landmarks.landmark[27] = SimpleNamespace(x=0.5, y=0.8) # Left Ankle (unused in heuristic mostly, but let's set it)
        landmarks.landmark[28] = SimpleNamespace(x=0.5, y=0.8) # Right Ankle

        # Mock mp.solutions.pose enums
        # We need to monkeypatch or just rely on the fact that the function uses hardcoded indices or attributes if we pass the real object?
        # The function imports mp inside. We should mock the ENUMS.
        # But wait, the function accesses `mp_pose.PoseLandmark.NOSE`.
        # I need to mock mediapipe module or the landmark object behavior.

        # Easier way: The function takes `landmarks` object.
        # But it accesses `mp.solutions.pose.PoseLandmark.NOSE`.
        # We can just manually check the math if we extract the logic,
        # but to test the function, we need `mp` to be available or mocked.
        # `body_measure.mp` is the module.

        # Let's simple-mock the attributes in body_measure.mp
        class MockLandmark:
            NOSE = 0
            LEFT_SHOULDER = 11
            RIGHT_SHOULDER = 12
            LEFT_HIP = 23
            RIGHT_HIP = 24
            LEFT_ANKLE = 27
            RIGHT_ANKLE = 28
            LEFT_HEEL = 29
            RIGHT_HEEL = 30

        class MockPose:
            PoseLandmark = MockLandmark

        class MockSolutions:
            pose = MockPose

        original_mp = body_measure.mp
        body_measure.mp = SimpleNamespace(solutions=MockSolutions)

        try:
            px_per_cm = body_measure.calculate_pixels_per_cm(landmarks, 1000, 180)
            # Expected: (0.8 * 1000 / 0.9) / 180 = 888.88 / 180 = 4.938
            self.assertAlmostEqual(px_per_cm, 4.938, places=2)
        finally:
            body_measure.mp = original_mp

    def test_match_size_women(self):
        # Size 10: Bust 84-88, Waist 66-70, Hip 91-95
        measurements = {"bust": 86, "waist": 68, "hip": 93}
        size = body_measure.match_size(measurements, 'female')
        self.assertEqual(size, "10")

        # Size 12: Bust 89-93, Waist 71-75
        measurements = {"bust": 91, "waist": 73, "hip": 98}
        size = body_measure.match_size(measurements, 'female')
        self.assertEqual(size, "12")

    def test_match_size_men(self):
        # Size M: Chest 96-101, Waist 81-86
        measurements = {"bust": 98, "waist": 83, "hip": 100} # Hip ignored for men
        size = body_measure.match_size(measurements, 'male')
        self.assertEqual(size, "M")

if __name__ == '__main__':
    unittest.main()
