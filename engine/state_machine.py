"""Deterministic Commercial Mute/Unmute CFAR Dual-Horizon Hysteresis Finite State Machine.

Decouples noisy frame-level commercial probabilities from audio speaker actuation using:
1. Causal CFAR (Constant False Alarm Rate) calm-dialogue vs. high-energy baseline adaptation.
2. Single-breath tolerance during commercial onset confirmation + room-hiss floor gating.
3. Pod-sustained commercial hold + fast (< 0.5s) content restoration.
100% logic-identical to hardware/portable_core/src/sanity_fsm.c for macOS & ESP32-S3 parity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

MACRO_HISTORY_HOPS = 8
MACRO_EVAL_HOPS = 6

# Exact dyadic IEEE-754 binary float constants (zero float32/float64 rounding drift)
CALM_FLOOR_PROB = 0.21875       # 7 / 32
CALM_TM_DELTA = 0.078125        # 10 / 128
CALM_PMIN_DELTA = 0.1796875     # 23 / 128
ENERGETIC_PMIN_DELTA = 0.140625 # 18 / 128
BREATH_FLOOR_PROB = 0.4375      # 7 / 16
STARTUP_BYPASS_PROB = 0.8984375 # 115 / 128
ROLLBACK_RAW_PROB = 0.140625    # 9 / 64
ROLLBACK_SM_PROB = 0.203125     # 13 / 64
MACRO_UNLATCH_PROB = 0.375      # 24 / 64
FAST_UNLATCH_PROB = 0.40625     # 26 / 64
ONSET_MIN_RMS_DBFS = -35.0
STARTUP_WARMUP_S = 5.28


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
    t_mute: float = 0.8203125            # 105/128 strict energetic threshold (0.742 calm CFAR)
    t_unmute: float = 0.203125           # 13/64 instant true-content recovery (<0.5s TTU)
    n_mute: int = 3                      # 3 commercial hops required (<0.6% FMR, >97% Precision)
    n_unmute: int = 1                    # 1 confirmed content hop after pod hold
    rolling_window_hops: int = 2         # 2-hop fast smoothing window
    min_mute_hold_s: float = 3.84        # Pod-sustained hold across intra-commercial phrasing
    override_cooldown_s: float = 15.0    # Cooldown duration after user clicks Manual Override
    silence_threshold_dbfs: float = -50.0
    max_playback_stop_silence_s: float = 1.44  # Bridges 0.48s-0.96s inter-ad gaps; unmutes >=1.44s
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
    """CFAR dual-horizon asymmetric hysteresis state machine with inter-ad silence bridging."""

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
        self._calm_streak: int = 0
        self._breath_used: int = 0
        self._calm_ready: bool = False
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

    def reset(self) -> None:
        """Reset all state machine counters back to initial CONTENT_AUDIBLE state."""
        self._state = MuteState.CONTENT_AUDIBLE
        self._prob_history.clear()
        self._consecutive_mute_hops = 0
        self._consecutive_unmute_hops = 0
        self._consecutive_silence_hops = 0
        self._consecutive_zero_hops = 0
        self._calm_streak = 0
        self._breath_used = 0
        self._calm_ready = False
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
        self._calm_streak = 0
        self._breath_used = 0
        self._calm_ready = False
        self._prob_history.clear()
        return self._build_decision(prev, "manual_override_activated")

    def set_paused(self, paused: bool, timestamp_s: float | None = None) -> FSMDecision:
        """Toggle global kill-switch pause state (US-03)."""
        prev = self._state
        if timestamp_s is not None:
            self._current_time_s = float(timestamp_s)
        self._consecutive_mute_hops = 0
        self._consecutive_unmute_hops = 0
        self._calm_streak = 0
        self._breath_used = 0
        self._calm_ready = False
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
            self._calm_streak = 0
            self._breath_used = 0
            self._calm_ready = False

        reason = "steady"

        if self._state in (MuteState.CONTENT_AUDIBLE, MuteState.SUSPECTED_COMMERCIAL):
            if is_silent:
                self._consecutive_mute_hops = 0
                self._breath_used = 0
                self._prob_history.clear()
                if self._state == MuteState.SUSPECTED_COMMERCIAL:
                    self._state = MuteState.CONTENT_AUDIBLE
                    reason = "silence_reset_suspected_commercial"
            elif prob <= CALM_FLOOR_PROB:
                if rms_dbfs >= ONSET_MIN_RMS_DBFS:
                    self._calm_streak += 1
                    if self._calm_streak >= 2:
                        self._calm_ready = True
                        self._prob_history.clear()
                    else:
                        self._prob_history.append(prob)
                self._consecutive_mute_hops = 0
                self._breath_used = 0
                if self._state == MuteState.SUSPECTED_COMMERCIAL:
                    self._state = MuteState.CONTENT_AUDIBLE
                    reason = "commercial_spike_rejected"
            elif rms_dbfs < ONSET_MIN_RMS_DBFS or (
                self._current_time_s <= STARTUP_WARMUP_S
                and not self._calm_ready
                and prob < STARTUP_BYPASS_PROB
            ):
                self._consecutive_mute_hops = 0
                self._breath_used = 0
                if self._state == MuteState.SUSPECTED_COMMERCIAL:
                    self._state = MuteState.CONTENT_AUDIBLE
                    reason = "commercial_spike_rejected"
            else:
                eff_tm = (
                    (self.config.t_mute - CALM_TM_DELTA)
                    if self._calm_ready
                    else self.config.t_mute
                )
                eff_pmin = (
                    (self.config.t_mute - CALM_PMIN_DELTA)
                    if self._calm_ready
                    else (self.config.t_mute - ENERGETIC_PMIN_DELTA)
                )
                if (
                    self._state == MuteState.SUSPECTED_COMMERCIAL
                    and self._breath_used == 0
                    and prob < eff_pmin
                    and prob >= BREATH_FLOOR_PROB
                ):
                    self._breath_used = 1
                    reason = "commercial_onset_breath_hold"
                elif prob >= eff_pmin:
                    self._prob_history.append(prob)
                    smoothed = self._mean_recent(self._fast_window)
                    if self._calm_ready or smoothed >= eff_pmin:
                        self._consecutive_mute_hops += 1
                        if self._consecutive_mute_hops >= self.config.n_mute and smoothed >= eff_tm:
                            self._state = MuteState.COMMERCIAL_MUTED
                            self._mute_started_time_s = self._current_time_s
                            self._consecutive_unmute_hops = 0
                            self._breath_used = 0
                            self._calm_streak = 0
                            self._calm_ready = False
                            reason = "commercial_onset_confirmed"
                        else:
                            self._state = MuteState.SUSPECTED_COMMERCIAL
                            reason = "commercial_onset_accumulating"
                    else:
                        self._consecutive_mute_hops = 0
                        self._breath_used = 0
                        if self._state == MuteState.SUSPECTED_COMMERCIAL:
                            self._state = MuteState.CONTENT_AUDIBLE
                            reason = "commercial_spike_rejected"
                else:
                    self._calm_streak = 0
                    self._calm_ready = False
                    self._consecutive_mute_hops = 0
                    self._breath_used = 0
                    self._prob_history.clear()
                    if self._state == MuteState.SUSPECTED_COMMERCIAL:
                        self._state = MuteState.CONTENT_AUDIBLE
                        reason = "commercial_spike_rejected"

        elif self._state in (MuteState.COMMERCIAL_MUTED, MuteState.SUSPECTED_CONTENT):
            if not is_silent:
                self._prob_history.append(prob)
            smoothed = self._mean_recent(self._fast_window)
            macro_mean = self._mean_recent(MACRO_EVAL_HOPS)
            mute_elapsed = max(0.0, self._current_time_s - self._mute_started_time_s)
            silence_duration = self._consecutive_silence_hops * self.config.hop_duration_s

            if is_silent and silence_duration + 1e-5 >= self.config.max_playback_stop_silence_s:
                self._state = MuteState.CONTENT_AUDIBLE
                self._consecutive_mute_hops = 0
                self._consecutive_unmute_hops = 0
                self._calm_streak = 0
                self._calm_ready = False
                self._prob_history.clear()
                reason = "prolonged_silence_auto_unmute"
            elif is_silent:
                reason = "inter_ad_silence_bridge"
            elif mute_elapsed + 1e-5 < self.config.min_mute_hold_s:
                if prob <= ROLLBACK_RAW_PROB and smoothed <= ROLLBACK_SM_PROB:
                    self._state = MuteState.CONTENT_AUDIBLE
                    self._consecutive_mute_hops = 0
                    self._consecutive_unmute_hops = 0
                    self._prob_history.clear()
                    self._prob_history.append(prob)
                    self._calm_streak = 1
                    self._calm_ready = False
                    reason = "transient_spike_rollback"
                else:
                    self._consecutive_unmute_hops = 0
                    self._state = MuteState.COMMERCIAL_MUTED
                    reason = "min_mute_hold_active"
            else:
                if prob <= self.config.t_unmute:
                    self._consecutive_unmute_hops += 1
                    if self._consecutive_unmute_hops >= self.config.n_unmute:
                        self._state = MuteState.CONTENT_AUDIBLE
                        self._consecutive_mute_hops = 0
                        self._consecutive_unmute_hops = 0
                        self._prob_history.clear()
                        self._prob_history.append(prob)
                        self._calm_streak = 1
                        self._calm_ready = False
                        reason = "content_resumed_unmute"
                    else:
                        self._state = MuteState.SUSPECTED_CONTENT
                        reason = "content_recovery_accumulating"
                elif (
                    len(self._prob_history) >= MACRO_EVAL_HOPS
                    and macro_mean < MACRO_UNLATCH_PROB
                    and smoothed < FAST_UNLATCH_PROB
                ):
                    self._state = MuteState.CONTENT_AUDIBLE
                    self._consecutive_mute_hops = 0
                    self._consecutive_unmute_hops = 0
                    self._prob_history.clear()
                    self._prob_history.append(prob)
                    self._calm_streak = 0
                    self._calm_ready = False
                    reason = "macro_content_drift_unmute"
                else:
                    self._consecutive_unmute_hops = 0
                    if self._state == MuteState.SUSPECTED_CONTENT:
                        self._state = MuteState.COMMERCIAL_MUTED
                        reason = "ad_continued_stay_muted"

        self._last_smoothed_prob = (
            self._mean_recent(self._fast_window) if self._prob_history else prob
        )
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
