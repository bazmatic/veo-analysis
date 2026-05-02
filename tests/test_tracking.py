"""Boundary tests for sports.common.tracking.TrackSmoother.

Run with stdlib unittest (no pytest dependency):

    python -m unittest tests.test_tracking
"""
from __future__ import annotations

import unittest

import numpy as np

from sports.common.tracking import LiveTrack, SmootherConfig, TrackSmoother


def _cfg(**overrides) -> SmootherConfig:
    base = dict(
        pos_history=8,
        vote_history=15,
        persist_frames=15,
        gc_multiplier=6,
        max_step=0.5,
        outlier_threshold=5.0,
    )
    base.update(overrides)
    return SmootherConfig(**base)


class TestSmootherBasics(unittest.TestCase):

    def test_first_observation_seeds_track_at_measurement(self):
        s = TrackSmoother(_cfg())
        s.update(0, [42], np.array([[1.0, 2.0]]), [0], [1])
        live = list(s.live)
        self.assertEqual(len(live), 1)
        np.testing.assert_array_almost_equal(live[0].position, [1.0, 2.0])
        self.assertEqual(live[0].tracker_id, 42)
        self.assertEqual(live[0].team_id, 1)

    def test_step_clamp_caps_per_frame_displacement(self):
        s = TrackSmoother(_cfg(max_step=0.5, outlier_threshold=100.0))
        s.update(0, [1], np.array([[0.0, 0.0]]), [0], [0])
        # Big jump well within outlier threshold; smoother must clamp it.
        s.update(1, [1], np.array([[10.0, 0.0]]), [0], [0])
        live = list(s.live)
        self.assertAlmostEqual(float(live[0].position[0]), 0.5, places=6)

    def test_outlier_is_rejected_against_prediction(self):
        # Build a steady trajectory then deliver one wild measurement.
        s = TrackSmoother(_cfg(max_step=10.0, outlier_threshold=2.0))
        for i in range(5):
            s.update(
                i,
                [1],
                np.array([[float(i), 0.0]]),
                [0],
                [0],
            )
        before = list(s.live)[0].position.copy()
        # Velocity ~ +1 per frame → predicted next x ≈ 5. A jump to 99 is
        # well beyond outlier_threshold and must be rejected: smoothed
        # position advances along prediction, not toward 99.
        s.update(5, [1], np.array([[99.0, 0.0]]), [0], [0])
        after = list(s.live)[0].position
        # Smoothed should have advanced roughly one velocity-step (~+1),
        # NOT toward 99 (which would clamp to before+max_step=before+10).
        self.assertLess(float(after[0] - before[0]), 2.0)

    def test_majority_vote_class_and_team(self):
        s = TrackSmoother(_cfg(vote_history=15))
        # 4 frames as class=2/team=0, then 1 frame as class=1/team=1.
        # Majority must remain class=2/team=0.
        for i in range(4):
            s.update(i, [1], np.array([[0.0, 0.0]]), [2], [0])
        s.update(4, [1], np.array([[0.0, 0.0]]), [1], [1])
        live = list(s.live)[0]
        self.assertEqual(live.class_id, 2)
        self.assertEqual(live.team_id, 0)

    def test_persist_window_keeps_then_drops_track_for_render(self):
        s = TrackSmoother(_cfg(persist_frames=3, gc_multiplier=10))
        s.update(0, [1], np.array([[0.0, 0.0]]), [0], [0])
        # Frames 1..3: no observations for tid=1 — still within persist window.
        for f in range(1, 4):
            s.update(f, [], np.zeros((0, 2)), [], [])
            self.assertEqual(len(list(s.live)), 1)
        # Frame 4: now beyond persist_frames — should not appear in `live`.
        s.update(4, [], np.zeros((0, 2)), [], [])
        self.assertEqual(len(list(s.live)), 0)

    def test_gc_drops_track_after_gc_window(self):
        s = TrackSmoother(_cfg(persist_frames=2, gc_multiplier=3))
        s.update(0, [1], np.array([[0.0, 0.0]]), [0], [0])
        # gc cutoff = persist_frames * gc_multiplier = 6.
        # Frame 7 is > 6 frames past last_seen=0 → track is GC'd entirely.
        for f in range(1, 8):
            s.update(f, [], np.zeros((0, 2)), [], [])
        self.assertEqual(len(s), 0)

    def test_invalid_tracker_ids_are_skipped(self):
        s = TrackSmoother(_cfg())
        # tracker_id=-1 is the supervision sentinel for "not assigned".
        s.update(
            0,
            [-1, 5],
            np.array([[0.0, 0.0], [3.0, 4.0]]),
            [0, 0],
            [0, 1],
        )
        ids = sorted(t.tracker_id for t in s.live)
        self.assertEqual(ids, [5])

    def test_nan_positions_are_skipped(self):
        s = TrackSmoother(_cfg())
        s.update(
            0,
            [1, 2],
            np.array([[np.nan, np.nan], [1.0, 2.0]]),
            [0, 0],
            [0, 0],
        )
        ids = sorted(t.tracker_id for t in s.live)
        self.assertEqual(ids, [2])

    def test_per_track_isolation(self):
        # A bad measurement on one track does not perturb another.
        # Use a generous max_step so the well-behaved track can keep up
        # with its true velocity; the outlier track must still be rejected.
        s = TrackSmoother(_cfg(max_step=10.0, outlier_threshold=2.0))
        for f in range(5):
            s.update(
                f,
                [1, 2],
                np.array([[float(f), 0.0], [0.0, float(f)]]),
                [0, 0],
                [0, 0],
            )
        before_t1 = next(t for t in s.live if t.tracker_id == 1).position.copy()
        s.update(
            5,
            [1, 2],
            np.array([[999.0, 999.0], [0.0, 5.0]]),
            [0, 0],
            [0, 0],
        )
        by_id = {t.tracker_id: t for t in s.live}
        # Track 2 saw a clean measurement and should land at (0, 5).
        np.testing.assert_array_almost_equal(by_id[2].position, [0.0, 5.0], decimal=1)
        # Track 1's outlier was rejected: smoothed advanced ~one velocity-step
        # along its prediction, NOT toward (999, 999).
        delta = by_id[1].position - before_t1
        self.assertLess(float(np.linalg.norm(delta)), 2.0)


class TestUnitAgnostic(unittest.TestCase):
    """The same algorithm should behave identically modulo a unit scale."""

    def _run(self, cfg: SmootherConfig, scale: float) -> np.ndarray:
        s = TrackSmoother(cfg)
        for f in range(10):
            s.update(
                f,
                [1],
                np.array([[float(f) * scale, 0.0]]),
                [0],
                [0],
            )
        return list(s.live)[0].position

    def test_metres_vs_centimetres_match_when_thresholds_scale(self):
        cfg_m = SmootherConfig(
            pos_history=8, vote_history=15,
            persist_frames=15, gc_multiplier=6,
            max_step=0.5, outlier_threshold=5.0,
        )
        cfg_cm = SmootherConfig(
            pos_history=8, vote_history=15,
            persist_frames=15, gc_multiplier=6,
            max_step=50.0, outlier_threshold=500.0,
        )
        pos_m = self._run(cfg_m, scale=1.0)
        pos_cm = self._run(cfg_cm, scale=100.0)
        np.testing.assert_array_almost_equal(pos_m * 100.0, pos_cm)


class TestLiveTrackImmutability(unittest.TestCase):

    def test_position_array_is_readonly(self):
        s = TrackSmoother(_cfg())
        s.update(0, [1], np.array([[1.0, 2.0]]), [0], [0])
        live = list(s.live)[0]
        with self.assertRaises(ValueError):
            live.position[0] = 999.0


class TestConfigFactories(unittest.TestCase):

    def test_metres_defaults(self):
        cfg = SmootherConfig.metres(fps=30.0)
        self.assertAlmostEqual(cfg.max_step, 15.0 / 30.0)
        self.assertEqual(cfg.outlier_threshold, 5.0)
        self.assertEqual(cfg.persist_frames, 15)

    def test_centimetres_defaults(self):
        cfg = SmootherConfig.centimetres(fps=30.0)
        self.assertAlmostEqual(cfg.max_step, (15.0 / 30.0) * 100.0)
        self.assertEqual(cfg.outlier_threshold, 500.0)

    def test_overrides_supersede_factory_defaults(self):
        cfg = SmootherConfig.metres(fps=30.0, outlier_threshold=2.5)
        self.assertEqual(cfg.outlier_threshold, 2.5)


if __name__ == "__main__":
    unittest.main()
