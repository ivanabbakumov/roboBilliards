import unittest

import numpy as np

from pocket_scoring import PocketCounter, find_pockets


class PocketCalibrationTest(unittest.TestCase):
    def test_uses_saved_pockets_when_rims_are_unavailable_at_calibrated_size(self):
        frame = np.zeros((300, 400, 3), dtype=np.uint8)
        field = [(0, 0), (399, 0), (399, 299), (0, 299)]
        centers = [(48, 48), (352, 48), (352, 252), (48, 252)]
        config = {
            'frame_width': 400,
            'frame_height': 300,
            'pockets': [[list(center), 20] for center in centers],
        }
        self.assertEqual(find_pockets(frame, field, config), [(center, 20) for center in centers])
        self.assertEqual(find_pockets(frame[:, :390], field, config), [])
        self.assertEqual(find_pockets(frame, field), [])


class PocketCounterTest(unittest.TestCase):
    def score(self, frames, cards=None, *, finish=True, step=.1):
        pockets = [((0, 0), 50), ((300, 0), 50), ((300, 300), 50), ((0, 300), 50)]
        counter = PocketCounter(pockets)
        goals = []
        cards = cards or {}
        if finish:
            frames = frames + [{}] * 6
        for index, frame in enumerate(frames):
            points = {'white': [], 'orange': []} | frame
            goals.extend(counter.update(points, index * step, cards.get(index)))
        return goals

    def test_following_ball_of_other_color_does_not_cancel_first(self):
        frames = [
            {'white': [(-90, 0)], 'orange': [(95, 0)]},
            {'white': [(-20, 0)], 'orange': [(60, 0)]},
            {'orange': [(10, 0)]},
        ]
        self.assertEqual(self.score(frames), [('white', 0), ('orange', 0)])

    def test_two_white_balls_following_the_same_path(self):
        frames = [
            {'white': [(-150, 0), (-70, 0)]},
            {'white': [(-125, 0), (-35, 0)]},
            {'white': [(-80, 0), (0, 0)]},
            {'white': [(-42, 0)]},
            {'white': [(-15, 0)]},
        ]
        self.assertEqual(self.score(frames), [('white', 0), ('white', 0)])

    def test_three_balls_enter_with_overlapping_confirmation_windows(self):
        frames = [
            {'white': [(-150, 0), (-70, 0)], 'orange': [(100, 0)]},
            {'white': [(-125, 0), (-35, 0)], 'orange': [(85, 0)]},
            {'white': [(-80, 0), (0, 0)], 'orange': [(60, 0)]},
            {'white': [(-42, 0)], 'orange': [(10, 0)]},
            {'white': [(-15, 0)]},
        ]
        self.assertEqual(self.score(frames), [('white', 0), ('orange', 0), ('white', 0)])

    def test_untracked_replacement_still_cancels_candidate(self):
        frames = [
            {'white': [(-90, 0)]},
            {'white': [(-20, 0)]},
            {'orange': [(-20, 0)]},
        ]
        self.assertEqual(self.score(frames), [])

    def test_robot_cover_still_cancels_candidate(self):
        frames = [{'white': [(-90, 0)]}, {'white': [(-20, 0)]}]
        card = np.float32([(-45, -20), (10, -20), (10, 20), (-45, 20)])
        self.assertEqual(self.score(frames, cards={2: card}), [])

    def test_two_visible_balls_in_the_same_pocket_count_only_once_each(self):
        frames = [
            {'orange': [(-90, 0), (95, 0)]},
            {'orange': [(-22, 0), (60, 0)]},
            {'orange': [(-22, 0), (22, 0)]},
        ]
        frames += [{'orange': [(-22, 0), (22, 0)]}] * 20
        self.assertEqual(self.score(frames, finish=False), [('orange', 0), ('orange', 0)])
        self.assertEqual(self.score(frames), [('orange', 0), ('orange', 0)])

    def test_ball_already_in_pocket_does_not_count(self):
        self.assertEqual(self.score([{'orange': [(0, 0)]}] * 10), [])

    def test_new_visible_ball_counts_next_to_a_ball_already_in_pocket(self):
        frames = [
            {'orange': [(22, 0), (-90, 0)]},
            {'orange': [(22, 0), (-22, 0)]},
        ]
        frames += [{'orange': [(22, 0), (-22, 0)]}] * 12
        self.assertEqual(self.score(frames, finish=False), [('orange', 0)])

    def test_two_visible_balls_can_shift_inside_the_same_pocket(self):
        frames = [
            {'orange': [(-75, 0, 18), (75, 0, 18)]},
            {'orange': [(-45, 0, 18), (45, 0, 18)]},
        ]
        frames += [
            {'orange': [(-28, y, 18), (28, -y, 18)]}
            for y in [0, -10, 10, -10, 10, -10, 10, 0] * 2
        ]
        self.assertEqual(self.score(frames, finish=False), [('orange', 0), ('orange', 0)])

    def test_visible_ball_uses_its_detected_radius(self):
        approach = {'white': [(65, 0, 18)]}
        small_ball = [approach] + [{'white': [(32, 0, 18)]}] * 10
        large_ball = [approach] + [{'white': [(28, 0, 24)]}] * 10
        self.assertEqual(self.score(small_ball, finish=False), [('white', 0)])
        self.assertEqual(self.score(large_ball, finish=False), [])

    def test_known_resident_does_not_cancel_disappearing_ball(self):
        frames = [
            {'orange': [(15, 0, 20)], 'white': [(65, 0, 20)]},
            {'orange': [(15, 0, 20)], 'white': [(20, 0, 20)]},
        ] + [{'orange': [(15, 0, 20)]}] * 6
        self.assertEqual(self.score(frames, finish=False), [('white', 0)])

    def test_scored_track_does_not_absorb_next_approach_when_occluded(self):
        resting = {'orange': [(25, 0, 20)]}
        frames = [{'orange': [(65, 0, 20)]}] + [resting] * 8
        frames += [{'orange': [(51, 0, 20)]}] + [resting] * 8
        self.assertEqual(self.score(frames, finish=False), [('orange', 0), ('orange', 0)])

    def test_field_count_keeps_balls_overlapping_the_rim(self):
        counter = PocketCounter([((0, 0), 50), ((300, 0), 50)])
        detections = {'white': [(32, 0, 18), (33, 0, 18), (120, 0, 18)],
                      'orange': [(272, 0, 20), (300, 0, 20)]}
        self.assertEqual(counter.field_counts(detections), {'white': 2, 'orange': 0})

    def test_fast_ball_reconnects_inside_a_busy_pocket_after_detection_gap(self):
        resting = (12, -10, 18)
        frames = [
            {'orange': [resting, (175, -17, 18)]},
            {'orange': [resting, (115, -17, 18)]},
            {'orange': [resting]},
            {'orange': [(-23, -10, 18)]},
        ]
        frames += [{'orange': [resting]}] * 10
        self.assertEqual(self.score(frames, finish=False, step=.07), [('orange', 0)])

    def test_fast_ball_that_misses_the_pocket_does_not_count(self):
        frames = [
            {'orange': [(170, -120, 18)]},
            {'orange': [(120, -120, 18)]},
            {},
            {'orange': [(-20, -120, 18)]},
        ]
        frames += [{'orange': [(-20, -120, 18)]}] * 10
        self.assertEqual(self.score(frames, step=.07), [])

    def test_short_detection_gaps_inside_do_not_restart_confirmation(self):
        contact = {'orange': [(-20, 0, 18)]}
        frames = [{'orange': [(-65, 0, 18)]}] + [contact, {}] * 5 + [contact]
        self.assertEqual(self.score(frames, finish=False, step=.08), [('orange', 0)])

    def test_ball_can_rest_on_rim_and_roll_back_out(self):
        frames = [{'white': [(65, 0)]}] + [{'white': [(37, 0)]}] * 10
        frames += [{'white': [(65, 0)]}]
        self.assertEqual(self.score(frames), [])

    def test_brief_entry_followed_by_exit_does_not_count(self):
        frames = [{'white': [(65, 0)]}] + [{'white': [(20, 0)]}] * 3
        frames += [{'white': [(65, 0)]}]
        self.assertEqual(self.score(frames), [])

    def test_settling_does_not_confirm_while_robot_covers_pocket(self):
        frames = [{'white': [(-90, 0)]}] + [{'white': [(-20, 0)]}] * 10
        card = np.float32([(-45, -20), (10, -20), (10, 20), (-45, 20)])
        self.assertEqual(self.score(frames, cards=dict.fromkeys(range(1, 17), card)), [])
