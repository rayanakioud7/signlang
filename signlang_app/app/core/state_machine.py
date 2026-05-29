# ══════════════════════════════════════════════════════════════
# app/core/state_machine.py
# Robust sign emission with hand-presence gating and
# anti-re-fire protection
# ══════════════════════════════════════════════════════════════

from typing import Optional

from app.config import (
    CONFIDENCE_THRESHOLD,
    COOLDOWN_FRAMES,
    MIN_STABLE_FRAMES,
    MIN_EMISSION_GAP,
)

HIGH_CONFIDENCE = 0.70


class StateMachine:
    """
    Robust sign emission with three key protective mechanisms:

    1. Hand-presence gating
       No hands detected by MediaPipe → suppress ALL predictions.
       This eliminates rest-pose false positives (e.g. 'girl' at 82%
       when the user is sitting still).

    2. Stability requirement (ALL tiers)
       Every sign must be the top prediction for MIN_STABLE_FRAMES
       consecutive inference windows before it can emit. This kills
       transition noise (brief 1-2 frame spikes of wrong signs).

    3. Anti-re-fire (must-drop)
       After emitting a sign, it is added to a 'must_drop' set.
       The sign cannot emit again until its confidence drops below
       threshold OR a different sign becomes the candidate. This
       prevents 'think think think think' loops.

    Cooldowns are per-sign so signing HELLO then WATER quickly works.
    A global emission gap prevents rapid-fire noise during transitions.
    """

    def __init__(self):
        self._candidate: Optional[str] = None
        self._stable_count: int = 0
        self._cooldowns: dict[str, int] = {}
        self._must_drop: set[str] = set()
        self._global_gap: int = 0

    # ── Public API ─────────────────────────────────────────

    def update(
        self,
        sign_name: str,
        confidence: float,
        hands_detected: bool = True,
    ) -> Optional[str]:
        """
        Process one inference result.

        Args:
            sign_name:      Top-1 predicted sign
            confidence:     Probability (0-1)
            hands_detected: Whether MediaPipe detected any hands

        Returns:
            Emitted sign name, or None if suppressed.
        """
        # ── Tick cooldowns ─────────────────────────────────
        expired = [s for s, c in self._cooldowns.items() if c <= 1]
        for s in expired:
            del self._cooldowns[s]
        for s in self._cooldowns:
            self._cooldowns[s] -= 1

        if self._global_gap > 0:
            self._global_gap -= 1

        low_threshold = CONFIDENCE_THRESHOLD

        # ── GATE 1: No hands → full suppression ───────────
        if not hands_detected:
            self._candidate = None
            self._stable_count = 0
            # Hands left frame — allow all signs to fire when
            # hands come back (natural signing pause)
            self._must_drop.clear()
            return None

        # ── GATE 2: Low confidence → suppress ─────────────
        if confidence < low_threshold:
            # Confidence dropped — release the current sign
            # from must_drop so it can fire again later
            if self._candidate and self._candidate in self._must_drop:
                self._must_drop.discard(self._candidate)
            self._candidate = None
            self._stable_count = 0
            return None

        # ── Track candidate stability ─────────────────────
        if sign_name == self._candidate:
            self._stable_count += 1
        else:
            # Candidate changed — the old sign is no longer
            # being predicted, release it from must_drop
            if self._candidate and self._candidate in self._must_drop:
                self._must_drop.discard(self._candidate)
            self._candidate = sign_name
            self._stable_count = 1

        # ── GATE 3: Stability requirement (ALL tiers) ─────
        if self._stable_count < MIN_STABLE_FRAMES:
            return None

        # ── GATE 4: Per-sign cooldown ─────────────────────
        if sign_name in self._cooldowns:
            return None

        # ── GATE 5: Must-drop (anti-re-fire) ─────────────
        if sign_name in self._must_drop:
            return None

        # ── GATE 6: Global emission gap ───────────────────
        if self._global_gap > 0:
            return None

        # ── All gates passed → emit ───────────────────────
        return self._emit(sign_name)

    def clear_last(self):
        """Called after sentence boundary.
        Only clears must_drop so signs can start a new sentence.
        Does NOT clear cooldowns — they expire naturally."""
        self._must_drop.clear()

    def reset(self):
        """Full reset of all state."""
        self._candidate = None
        self._stable_count = 0
        self._cooldowns = {}
        self._must_drop = set()
        self._global_gap = 0

    # ── Internal ───────────────────────────────────────────

    def _emit(self, sign_name: str) -> str:
        """Emit a sign and engage all protective mechanisms."""
        self._cooldowns[sign_name] = COOLDOWN_FRAMES
        self._must_drop.add(sign_name)
        self._global_gap = MIN_EMISSION_GAP
        self._candidate = None
        self._stable_count = 0
        return sign_name