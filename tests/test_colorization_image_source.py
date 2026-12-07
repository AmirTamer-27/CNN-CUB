"""Colorization analysis must prepare validation images like the run it analyzes."""
import unittest

from src.training.colorization.analyzeValidation import restore_image_source


class RestoreImageSourceTests(unittest.TestCase):
    def test_segmentation_run_overrides_bbox_yaml(self):
        config = {"use_bounding_boxes": True, "use_segmentation": False}
        params = {"use_bounding_boxes": "False", "use_segmentation": "True",
                  "segmentation_fill": "[128, 128, 128]"}
        restored = restore_image_source(config, params)
        self.assertFalse(restored["use_bounding_boxes"])
        self.assertTrue(restored["use_segmentation"])
        self.assertEqual(restored["segmentation_fill"], [128, 128, 128])
        self.assertTrue(config["use_bounding_boxes"])  # input config untouched

    def test_old_bbox_run_without_segmentation_param(self):
        config = {"use_bounding_boxes": False, "use_segmentation": True}
        restored = restore_image_source(config, {"use_bounding_boxes": "True"})
        self.assertTrue(restored["use_bounding_boxes"])
        self.assertFalse(restored["use_segmentation"])

    def test_invalid_value_is_rejected(self):
        with self.assertRaises(ValueError):
            restore_image_source({}, {"use_segmentation": "maybe"})


if __name__ == "__main__":
    unittest.main()
