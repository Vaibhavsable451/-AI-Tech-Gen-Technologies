import unittest

import numpy as np
import torch

from vision import ObjectDetector, resize_frame


class FakeBoxes:
    def __init__(self, track_ids):
        self.id = track_ids

    def __len__(self):
        return 0 if self.id is None else len(self.id)


class FakeResult:
    def __init__(self, track_ids, annotated_frame):
        self.boxes = FakeBoxes(track_ids)
        self.annotated_frame = annotated_frame

    def plot(self):
        return self.annotated_frame


class FakeModel:
    def __init__(self, track_ids):
        self.result = None
        self.track_ids = track_ids
        self.arguments = None

    def track(self, frame, **kwargs):
        self.arguments = kwargs
        self.result = FakeResult(self.track_ids, frame.copy())
        return [self.result]


class VisionTests(unittest.TestCase):
    def test_detector_uses_bytetrack_and_returns_ids(self):
        model = FakeModel(torch.tensor([3, 8]))
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        detector = ObjectDetector(confidence=0.5, model=model)

        annotated, count, track_ids = detector.process_frame(frame)

        self.assertEqual(count, 2)
        self.assertEqual(track_ids, [3, 8])
        self.assertEqual(model.arguments["tracker"], "bytetrack.yaml")
        self.assertTrue(model.arguments["persist"])
        self.assertEqual(annotated.shape, frame.shape)

    def test_resize_preserves_aspect_ratio_and_skips_small_frames(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        self.assertIs(resize_frame(frame), frame)
        resized = resize_frame(np.zeros((720, 1280, 3), dtype=np.uint8), max_width=640)
        self.assertEqual(resized.shape, (360, 640, 3))


if __name__ == "__main__":
    unittest.main()
