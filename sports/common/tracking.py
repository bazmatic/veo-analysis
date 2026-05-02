"""Track smoothing and stabilisation for per-frame detections with tracker IDs.

Consumes per-frame observations (one row per detection: tracker_id, position,
class_id, team_id) and maintains a stable set of `LiveTrack` records with:

  - smoothed positions via median-velocity prediction + clamped step,
  - majority-vote categorical attributes (class_id, team_id) over recent history,
  - automatic GC of tracks that have not been seen for a configurable window.

The module is unit-agnostic: thresholds and step caps are scalars in whatever
units the caller's positions are expressed in (metres, centimetres, pixels).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator, Optional, Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SmootherConfig:
    """Knobs for `TrackSmoother`. All thresholds are in caller-chosen units.

    Construct via `SmootherConfig.metres(fps=...)` /
    `SmootherConfig.centimetres(fps=...)` for the common defaults, or pass
    every field explicitly.
    """

    pos_history: int = 8
    vote_history: int = 15
    persist_frames: int = 15
    gc_multiplier: int = 6
    max_step: float = 0.5
    outlier_threshold: float = 5.0

    @classmethod
    def metres(cls, *, fps: float, **overrides) -> "SmootherConfig":
        defaults = dict(
            pos_history=8,
            vote_history=15,
            persist_frames=int(round(fps * 0.5)),
            gc_multiplier=6,
            max_step=15.0 / fps,
            outlier_threshold=5.0,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def centimetres(cls, *, fps: float, **overrides) -> "SmootherConfig":
        defaults = dict(
            pos_history=8,
            vote_history=15,
            persist_frames=int(round(fps * 0.5)),
            gc_multiplier=6,
            max_step=(15.0 / fps) * 100.0,
            outlier_threshold=500.0,
        )
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class LiveTrack:
    tracker_id: int
    position: NDArray[np.float64]
    class_id: int
    team_id: int
    age: int
    last_seen_frame: int


@dataclass
class _TrackState:
    smoothed: NDArray[np.float64]
    raw_history: list[NDArray[np.float64]]
    class_history: list[int]
    team_history: list[int]
    first_seen_frame: int
    last_seen_frame: int


class TrackSmoother:
    """Frame-by-frame smoother for tracked detections.

    Per-track state (raw position history, class/team vote history, last_seen
    bookkeeping) is held internally. Callers feed observations via `update()`
    and read smoothed live tracks via `live`.
    """

    def __init__(self, config: SmootherConfig) -> None:
        self._config = config
        self._tracks: dict[int, _TrackState] = {}
        self._last_frame_index: int = -1

    @property
    def config(self) -> SmootherConfig:
        return self._config

    def update(
        self,
        frame_index: int,
        tracker_ids: Sequence[Optional[int]] | NDArray,
        positions: NDArray,
        class_ids: Sequence[int] | NDArray,
        team_ids: Optional[Sequence[int] | NDArray] = None,
    ) -> None:
        """Ingest one frame of observations.

        tracker_ids: shape (N,). Entries that are None or < 0 are skipped.
        positions:   shape (N, D). D is arbitrary (typically 2). Rows
                     containing NaN are skipped.
        class_ids:   shape (N,).
        team_ids:    shape (N,) or None. None means "no team info"; tracks
                     keep their last voted team_id (or 0 for fresh tracks).
        """
        n = len(tracker_ids) if tracker_ids is not None else 0
        positions = np.asarray(positions, dtype=np.float64)
        if n == 0:
            self._last_frame_index = frame_index
            self._gc(frame_index)
            return

        if positions.ndim != 2 or positions.shape[0] != n:
            raise ValueError(
                f"positions must be shape (N, D); got {positions.shape} for N={n}"
            )

        class_ids_arr = np.asarray(class_ids, dtype=int)
        if team_ids is None:
            team_ids_arr = np.zeros(n, dtype=int)
        else:
            team_ids_arr = np.asarray(team_ids, dtype=int)

        cfg = self._config
        for i in range(n):
            tid = tracker_ids[i]
            if tid is None:
                continue
            try:
                tid_int = int(tid)
            except (TypeError, ValueError):
                continue
            if tid_int < 0:
                continue
            pos = positions[i]
            if np.any(np.isnan(pos)):
                continue
            cls = int(class_ids_arr[i])
            team = int(team_ids_arr[i])

            t = self._tracks.get(tid_int)
            if t is None:
                self._tracks[tid_int] = _TrackState(
                    smoothed=pos.copy(),
                    raw_history=[pos.copy()],
                    class_history=[cls],
                    team_history=[team],
                    first_seen_frame=frame_index,
                    last_seen_frame=frame_index,
                )
                continue

            # Predict where the track should be using median frame-to-frame
            # velocity over recent raw history. Robust to one-off jumps.
            raw = t.raw_history
            if len(raw) >= 3:
                deltas = np.array(
                    [raw[k] - raw[k - 1] for k in range(1, len(raw))]
                )
                velocity = np.median(deltas, axis=0)
            else:
                velocity = np.zeros_like(pos)
            predicted = t.smoothed + velocity

            disagreement = float(np.linalg.norm(pos - predicted))
            if disagreement > cfg.outlier_threshold:
                target = predicted
            else:
                target = 0.5 * predicted + 0.5 * pos

            step = target - t.smoothed
            step_norm = float(np.linalg.norm(step))
            if step_norm > cfg.max_step:
                step = step * (cfg.max_step / step_norm)
            t.smoothed = t.smoothed + step

            raw.append(pos.copy())
            if len(raw) > cfg.pos_history:
                raw.pop(0)

            t.class_history.append(cls)
            t.team_history.append(team)
            if len(t.class_history) > cfg.vote_history:
                t.class_history.pop(0)
                t.team_history.pop(0)

            t.last_seen_frame = frame_index

        self._last_frame_index = frame_index
        self._gc(frame_index)

    def _gc(self, frame_index: int) -> None:
        cfg = self._config
        cutoff = cfg.persist_frames * cfg.gc_multiplier
        for tid in list(self._tracks.keys()):
            if frame_index - self._tracks[tid].last_seen_frame > cutoff:
                del self._tracks[tid]

    @property
    def live(self) -> Iterator[LiveTrack]:
        """Iterate live tracks at the most recently observed frame.

        A track is "live" if it was seen within `persist_frames` of the
        last `update()` call.
        """
        if self._last_frame_index < 0:
            return iter(())
        return self._iter_live(self._last_frame_index)

    def live_at(self, frame_index: int) -> Iterator[LiveTrack]:
        """Iterate live tracks as of a given frame index.

        Useful when the caller's render path runs slightly out-of-step with
        the smoother's update path.
        """
        return self._iter_live(frame_index)

    def _iter_live(self, frame_index: int) -> Iterator[LiveTrack]:
        cfg = self._config
        for tid, t in self._tracks.items():
            if frame_index - t.last_seen_frame > cfg.persist_frames:
                continue
            cls = max(set(t.class_history), key=t.class_history.count)
            team = max(set(t.team_history), key=t.team_history.count)
            pos = t.smoothed.copy()
            pos.flags.writeable = False
            yield LiveTrack(
                tracker_id=tid,
                position=pos,
                class_id=int(cls),
                team_id=int(team),
                age=frame_index - t.first_seen_frame,
                last_seen_frame=t.last_seen_frame,
            )

    def __len__(self) -> int:
        """Number of tracks currently retained (live + persisting in GC window)."""
        return len(self._tracks)
