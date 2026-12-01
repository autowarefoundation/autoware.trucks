"""Physical left/right checks and consistency of the generated H/C pair."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


GENERATOR = Path(__file__).resolve().parents[1] / "scripts/generate_truck_homography.py"
SPEC = importlib.util.spec_from_file_location("truck_projection", GENERATOR)
PROJECTION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROJECTION)


class TruckProjectionTest(unittest.TestCase):
    def test_pixels_left_of_center_are_vehicle_left(self):
        point = PROJECTION.apply_homography(
            PROJECTION.image_to_world_homography(), np.array([[760.0, 1000.0]])
        )[0]
        np.testing.assert_allclose(point, [11.86666059, 1.16637867], atol=1e-6)

    def test_pixels_right_of_center_are_vehicle_right(self):
        point = PROJECTION.apply_homography(
            PROJECTION.image_to_world_homography(), np.array([[1160.0, 1000.0]])
        )[0]
        np.testing.assert_allclose(point, [11.86666059, -1.16637867], atol=1e-6)

    def test_left_ground_point_projects_left_of_optical_center(self):
        pixels = PROJECTION.apply_homography(
            np.linalg.inv(PROJECTION.image_to_world_homography()),
            np.array([[12.0, 1.0], [12.0, -1.0]]),
        )
        self.assertLess(pixels[0, 0], 960.0)
        self.assertGreater(pixels[1, 0], 960.0)
        self.assertAlmostEqual(pixels[0, 1], pixels[1, 1])

    def test_generated_bev_and_raw_projection_agree(self):
        with tempfile.TemporaryDirectory() as output:
            subprocess.run([sys.executable, str(GENERATOR), "--out-dir", output],
                           check=True, capture_output=True)
            def read(name):
                text = (Path(output) / name).read_text()
                data = text.split("data: [", 1)[1].split("]", 1)[0]
                return np.fromstring(data, sep=",").reshape(3, 3)
            h = read("H_truck.yaml")
            c = read("homography_C_matrix_truck.yaml")
            points = np.array([[760., 1000.], [1160., 1000.], [960., 800.]])
            via_bev = PROJECTION.apply_homography(
                PROJECTION.MODEL_BEV_TO_WORLD,
                PROJECTION.apply_homography(c, points),
            )
            np.testing.assert_allclose(
                via_bev, PROJECTION.apply_homography(h, points), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
