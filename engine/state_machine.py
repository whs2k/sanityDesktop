"""Deterministic Commercial Mute/Unmute Dual-Horizon Hysteresis Finite State Machine.

Decouples noisy frame-level commercial probabilities from audio speaker actuation.
100% logic-identical to hardware/portable_core/src/sanity_fsm.c for macOS & ESP32-S3 parity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

MACRO_HISTORY_HOPS = 8
MACRO_EVAL_HOPS = 6


class MuteState(IntEnum):
    """Canonical Sanity finite state machine states (matches C enum sanity_mute_state_t)."""

    CONTENT_AUDIBLE = 0
    SUSPECTED_COMMERCIAL = 1
    COMMERCIAL_MUTED = 2
    SUSPECTED_CONTENT = 3
    MANUAL_OVERRIDE_COOLDOWN = 4
    PAUSED = 5


@dataclass(frozen=True)
class FSMConfig:
    """Configuration parameters for asymmetric commercial mute/unmute hysteresis."""

    hop_duration_s: float = 0.48
    t_mute: float = 0.70
    t_unmute: float = 0.34
    n_mute: int = 2                      # 2 overlapping 0.975s hops (~1.44s-1.92s onset)
    n_unmute: int = 2                    # 2 hops (~0.96s) fast content recovery
    rolling_window_hops: int = 2         # 2-hop fast rolling mean suppresses 1-hop spikes
    min_mute_hold_s: float = 2.40        # Minimum hold after mute onset to bridge intra-ad dips
    override_cooldown_s: float = 15.0    # Cooldown duration after user clicks Manual Override
    silence_threshold_dbfs: float = -50.0
    max_playback_stop_silence_s: float = 5.0  # Auto-unmute if muted stream goes silent >= 5s
    digital_zero_warning_hops: int = 10  # ~4.8s of exact 0.0 PCM triggers macOS permission warning


@dataclass(frozen=True)
class FSMDecision:
    """Output decision emitted at every inference hop or manual control action."""

    state: MuteState
    previous_state: MuteState
    should_mute: bool
    transitioned: bool
    raw_prob: float
    smoothed_prob: float
    rms_dbfs: float
    consecutive_mute_hops: int
    consecutive_unmute_hops: int
    mute_elapsed_s: float
    cooldown_remaining_s: float
    permission_warning: bool
    reason: str


class SanityStateMachine:
    """Dual-horizon asymmetric hysteresis state machine with inter-ad silence bridging."""

    def __init__(self, config: FSMConfig | None = None) -> None:
        self.config: FSMConfig = config or FSMConfig()
        self._fast_window: int = min(
            MACRO_HISTORY_HOPS, max(1, int(self.config.rolling_window_hops))
        )
        self._state: MuteState = MuteState.CONTENT_AUDIBLE
        self._prob_history: deque[float] = deque(maxlen=MACRO_HISTORY_HOPS)
        self._consecutive_mute_hops: int = 0
        self._consecutive_unmute_hops: int = 0
        self._consecutive_silence_hops: int = 0
        self._consecutive_zero_hops: int = 0
        self._mute_started_time_s: float = 0.0
        self._cooldown_until_time_s: float = 0.0
        self._current_time_s: float = 0.0
        self._last_rms_dbfs: float = -100.0
        self._last_raw_prob: float = 0.0
        self._last_smoothed_prob: float = 0.0

    @property
    def state(self) -> MuteState:
        return self._state

    @property
    def should_mute(self) -> bool:
        return self._state in (MuteState.COMMERCIAL_MUTED, MuteState.SUSPECTED_CONTENT)

    @property
    def permission_warning(self) -> bool:
        return self._consecutive_zero_hops >= self.config.digital_zero_warning_hops

    def _mean_recent(self, max_hops: int) -> float:
        if not self._prob_history:
            return 0.0
        items = list(self._prob_history)
        sub = items[-max_hops:]
        return float(sum(sub) / len(sub))

    def _max_recent(self, max_hops: int) -> float:
        if not self._prob_history:
            return 0.0
        items = list(self._prob_history)
        sub = items[-max_hops:]
        return float(max(sub))

    def reset(self) -> None:
        """Reset all state machine counters back to initial CONTENT_AUDIBLE state."""
        self._state = MuteState.CONTENT_AUDIBLE
        self._prob_history.clear()
        self._consecutive_mute_hops = 0
        self._consecutive_unmute_hops = 0
        self._consecutive_silence_hops = 0
        self._consecutive_zero_hops = 0
        self._mute_started_time_s = 0.0
        self._cooldown_until_time_s = 0.0
        self._current_time_s = 0.0
        self._last_rms_dbfs = -100.0
        self._last_raw_prob = 0.0
        self._last_smoothed_prob = 0.0

    def trigger_manual_override(
        self,
        cooldown_s: float | None = None,
        timestamp_s: float | None = None,
    ) -> FSMDecision:
        """Force-unmute immediately and suppress automatic muting during cooldown (US-03)."""
        prev = self._state
        if timestamp_s is not None:
            self._current_time_s = float(timestamp_s)
        duration = (
            float(cooldown_s)
            if cooldown_s is not None
            else float(self.config.override_cooldown_s)
        )
        self._state = MuteState.MANUAL_OVERRIDE_COOLDOWN
        self._cooldown_until_time_s = self._current_time_s + max(0.0, duration)
        self._consecutive_mute_hops = 0
        self._consecutive_unmute_hops = 0
        self._prob_history.clear()
        return self._build_decision(prev, "manual_override_activated")

    def set_paused(self, paused: bool, timestamp_s: float | None = None) -> FSMDecision:
        """Toggle global kill-switch pause state (US-03)."""
        prev = self._state
        if timestamp_s is not None:
            self._current_time_s = float(timestamp_s)
        self._consecutive_mute_hops = 0
        self._consecutive_unmute_hops = 0
        self._prob_history.clear()
        if paused:
            self._state = MuteState.PAUSED
            return self._build_decision(prev, "paused_by_user")
        self._state = MuteState.CONTENT_AUDIBLE
        return self._build_decision(prev, "resumed_by_user")

    def step(
        self,
        commercial_prob: float,
        rms_dbfs: float = -20.0,
        is_digital_zero: bool = False,
        timestamp_s: float | None = None,
    ) -> FSMDecision:
        """Process one inference hop and return the updated mute decision."""
        prev = self._state
        if timestamp_s is not None:
            self._current_time_s = float(timestamp_s)
        else:
            self._current_time_s += self.config.hop_duration_s

        prob = float(min(1.0, max(0.0, commercial_prob)))
        self._last_raw_prob = prob
        self._last_rms_dbfs = float(rms_dbfs)

        if is_digital_zero:
            self._consecutive_zero_hops += 1
        else:
            self._consecutive_zero_hops = 0

        is_silent = is_digital_zero or (rms_dbfs < self.config.silence_threshold_dbfs)
        if is_silent:
            self._consecutive_silence_hops += 1
        else:
            self._consecutive_silence_hops = 0

        if self._state == MuteState.PAUSED:
            self._last_smoothed_prob = prob
            return self._build_decision(prev, "paused")

        if self._state == MuteState.MANUAL_OVERRIDE_COOLDOWN:
            if self._current_time_s + 1e-5 < self._cooldown_until_time_s:
                self._last_smoothed_prob = prob
                return self._build_decision(prev, "override_cooldown_active")
            self._state = MuteState.CONTENT_AUDIBLE
            self._prob_history.clear()
            self._consecutive_mute_hops = 0
            self._consecutive_unmute_hops = 0

        if not is_silent:
            self._prob_history.append(prob)

        smoothed = self._mean_recent(self._fast_window)
        macro_mean = self._mean_recent(MACRO_EVAL_HOPS)
        macro_max = self._max_recent(MACRO_EVAL_HOPS)
        self._last_smoothed_prob = smoothed

        reason = "steady"

        if self._state in (MuteState.CONTENT_AUDIBLE, MuteState.SUSPECTED_COMMERCIAL):
            if is_silent:
                self._consecutive_mute_hops = 0
                self._prob_history.clear()
                if self._state == MuteState.SUSPECTED_COMMERCIAL:
                    self._state = MuteState.CONTENT_AUDIBLE
                    reason = "silence_reset_suspected_commercial"
            elif smoothed >= self.config.t_mute and prob >= (self.config.t_mute - 0.10):
                self._consecutive_mute_hops += 1
                if self._consecutive_mute_hops >= self.config.n_mute:
                    self._state = MuteState.COMMERCIAL_MUTED
                    self._mute_started_time_s = self._current_time_s
                    self._consecutive_unmute_hops = 0
                    reason = "commercial_onset_confirmed"
                else:
                    self._state = MuteState.SUSPECTED_COMMERCIAL
                    reason = "commercial_onset_accumulating"
            else:
                self._consecutive_mute_hops = 0
                if self._state == MuteState.SUSPECTED_COMMERCIAL:
                    self._state = MuteState.CONTENT_AUDIBLE
                    reason = "commercial_spike_rejected"

        elif self._state in (MuteState.COMMERCIAL_MUTED, MuteState.SUSPECTED_CONTENT):
            mute_elapsed = max(0.0, self._current_time_s - self._mute_started_time_s)
            silence_duration = self._consecutive_silence_hops * self.config.hop_duration_s

            if is_silent and silence_duration + 1e-5 >= self.config.max_playback_stop_silence_s:
                self._state = MuteState.CONTENT_AUDIBLE
                self._consecutive_mute_hops = 0
                self._consecutive_unmute_hops = 0
                self._prob_history.clear()
                reason = "prolonged_silence_auto_unmute"
            elif is_silent:
                reason = "inter_ad_silence_bridge"
            elif mute_elapsed + 1e-5 < self.config.min_mute_hold_s:
                if prob <= 0.20 and smoothed <= 0.28:
                    self._state = MuteState.CONTENT_AUDIBLE
                    self._consecutive_mute_hops = 0
                    self._consecutive_unmute_hops = 0
                    self._prob_history.clear()
                    self._prob_history.append(prob)
                    reason = "transient_spike_rollback"
                else:
                    self._consecutive_unmute_hops = 0
                    self._state = MuteState.COMMERCIAL_MUTED
                    reason = "min_mute_hold_active"
            else:
                if prob <= self.config.t_unmute:
                    self._consecutive_unmute_hops += 1
                    req_unmute = (
                        self.config.n_unmute + 1
                        if (prob > 0.25 and len(self._prob_history) >= 4 and macro_mean >= 0.5625)
                        else self.config.n_unmute
                    )
                    if self._consecutive_unmute_hops >= req_unmute:
                        self._state = MuteState.CONTENT_AUDIBLE
                        self._consecutive_mute_hops = 0
                        self._consecutive_unmute_hops = 0
                        self._prob_history.clear()
                        self._prob_history.append(prob)
                        reason = "content_resumed_unmute"
                    else:
                        self._state = MuteState.SUSPECTED_CONTENT
                        reason = "content_recovery_accumulating"
                elif len(self._prob_history) >= 6 and (
                    macro_max < 0.625 or (macro_mean < 0.50 and smoothed < 0.46875)
                ):
                    # Dual-horizon unlatch: prevents latching onto music/drama hovering at 0.35-0.44
                    self._state = MuteState.CONTENT_AUDIBLE
                    self._consecutive_mute_hops = 0
                    self._consecutive_unmute_hops = 0
                    self._prob_history.clear()
                    self._prob_history.append(prob)
                    reason = "macro_content_drift_unmute"
                else:
                    self._consecutive_unmute_hops = 0
                    if self._state == MuteState.SUSPECTED_CONTENT:
                        self._state = MuteState.COMMERCIAL_MUTED
                        reason = "ad_continued_stay_muted"

        return self._build_decision(prev, reason)

    def _build_decision(self, prev_state: MuteState, reason: str) -> FSMDecision:
        mute_elapsed = (
            max(0.0, self._current_time_s - self._mute_started_time_s)
            if self.should_mute
            else 0.0
        )
        cooldown_rem = (
            max(0.0, self._cooldown_until_time_s - self._current_time_s)
            if self._state == MuteState.MANUAL_OVERRIDE_COOLDOWN
            else 0.0
        )
        return FSMDecision(
            state=self._state,
            previous_state=prev_state,
            should_mute=self.should_mute,
            transitioned=(self._state != prev_state),
            raw_prob=self._last_raw_prob,
            smoothed_prob=self._last_smoothed_prob,
            rms_dbfs=self._last_rms_dbfs,
            consecutive_mute_hops=self._consecutive_mute_hops,
            consecutive_unmute_hops=self._consecutive_unmute_hops,
            mute_elapsed_s=mute_elapsed,
            cooldown_remaining_s=cooldown_rem,
            permission_warning=self.permission_warning,
            reason=reason,
        )
