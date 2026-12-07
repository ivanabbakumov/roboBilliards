import unittest

import cv2
import numpy as np

from robobilliards_vision_test_v02 import DEFAULTS, detect_mask, outside_card


class OrangeDetectionTest(unittest.TestCase):
    def detect(self, mask, centers):
        field = np.full_like(mask, 255)
        hough = np.float32([[(*center, 20) for center in centers]])
        balls, _ = detect_mask(mask, field, DEFAULTS, 16, 24, hough, orange_shape=True)
        return [(ball["x"], ball["y"]) for ball in balls]

    def test_round_ball_survives(self):
        mask = np.zeros((120, 120), np.uint8)
        cv2.circle(mask, (55, 60), 20, 255, -1)
        self.assertEqual(self.detect(mask, [(55, 60)]), [(55, 60)])

    def test_rectangular_parts_do_not_pass_as_hough_circles(self):
        for half_width, half_height in ((14, 14), (20, 20), (20, 9)):
            with self.subTest(width=half_width, height=half_height):
                mask = np.zeros((120, 120), np.uint8)
                cv2.rectangle(mask, (60-half_width, 60-half_height), (60+half_width, 60+half_height), 255, -1)
                self.assertEqual(self.detect(mask, [(60, 60)]), [])

    def test_two_touching_balls_can_use_partial_circular_edges(self):
        mask = np.zeros((125, 125), np.uint8)
        centers = [(55, 60), (91, 60)]
        for center in centers:
            cv2.circle(mask, center, 20, 255, -1)
        self.assertEqual(self.detect(mask, centers), centers)

    def test_robot_detail_follows_card_rotation_and_preserves_a_nearby_ball(self):
        origin = np.array([120., 150.])
        axis_u, axis_v = np.array([0., 40.]), np.array([-40., 0.])
        card = np.float32([origin + u*axis_u + v*axis_v
                           for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
        detail = (.52, -1.25, .30)
        x, y = origin + detail[0]*axis_u + detail[1]*axis_v
        part = dict(x=x, y=y, radius=18)
        ball = dict(x=x+25, y=y, radius=18)
        self.assertEqual(outside_card([part, ball], card), [part, ball])
        self.assertEqual(outside_card([part, ball], card, orange_robot_detail=detail), [ball])
        self.assertEqual(outside_card([part, ball], None, orange_robot_detail=detail), [part, ball])


if __name__ == '__main__':
    unittest.main()
