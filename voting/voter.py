"""
voting.py
Temporal voting algorithm described in Section IV-D of the paper.

For each tracked person (identified by track ID), a sliding window
buffer of length N stores per-frame (class_id, confidence) pairs.
A weighted vote is computed once T_min frames have been accumulated.
Hysteresis prevents flickering when the consensus is already locked.
"""

from collections import deque


class TemporalVoter:
    def __init__(self, window_size: int = 30, t_min: int = 10, hysteresis_weight: float = 1.5):
        """
        window_size       : N — sliding buffer length per track (paper uses 30 frames)
        t_min             : minimum frames before emitting a consensus label
        hysteresis_weight : extra weight given to the currently locked label to
                            resist flickering (the 'overwhelming evidence' criterion)
        """
        self.N = window_size
        self.T_min = t_min
        self.hysteresis_weight = hysteresis_weight

        # Per-track state
        self._buffers: dict[int, deque] = {}   # track_id -> deque of (class_id, confidence)
        self._consensus: dict[int, int] = {}   # track_id -> locked class_id (0=Mask, 1=NoMask)

    def update(self, track_id: int, class_id: int | None, confidence: float | None) -> int | None:
        """
        Feed one frame's observation for a given track.

        class_id / confidence may be None when the detector loses the face
        but the tracker keeps the track alive via kinematic prediction —
        matching step 3 of the paper algorithm.

        Returns the current consensus label (int) or None if not yet decided.
        """
        if track_id not in self._buffers:
            self._buffers[track_id] = deque(maxlen=self.N)

        # Step 3 — null frame: detector lost this face temporarily
        if class_id is None or confidence is None:
            self._buffers[track_id].append(None)
            return self._consensus.get(track_id)

        self._buffers[track_id].append((class_id, confidence))

        buf = self._buffers[track_id]
        valid = [(c, s) for entry in buf if entry is not None for c, s in [entry]]

        # Step 4 — need at least T_min valid frames before deciding
        if len(valid) < self.T_min:
            return self._consensus.get(track_id)

        # Weighted vote: sum confidence scores per class
        vote = {0: 0.0, 1: 0.0}
        for c, s in valid:
            vote[c] += s

        # Step 5 — hysteresis: boost the currently locked label
        locked = self._consensus.get(track_id)
        if locked is not None:
            vote[locked] *= self.hysteresis_weight

        new_consensus = max(vote, key=vote.__getitem__)
        self._consensus[track_id] = new_consensus
        return new_consensus

    def get_consensus(self, track_id: int) -> int | None:
        return self._consensus.get(track_id)

    def remove_track(self, track_id: int):
        """Clean up state for a track that has been dropped."""
        self._buffers.pop(track_id, None)
        self._consensus.pop(track_id, None)
