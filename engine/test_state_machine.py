"""Unit tests for the Commercial Mute/Unmute Hysteresis Finite State Machine."""

from __future__ import annotations

import pytest

from engine.state_machine import FSMConfig, MuteState, SanityStateMachine


def test_single_spike_does_not_false_mute() -> None:
    """A brief upbeat music spike inside a TV show must not trigger a false mute."""
    fsm = SanityStateMachine(FSMConfig(t_mute=0.75, n_mute=3, rolling_window_hops=2))

    # Normal show dialogue
    for _ in range(4):
        d = fsm.step(0.15, rms_dbfs=-22.0)
        assert d.state == MuteState.CONTENT_AUDIBLE
        assert not d.should_mute

    # 2 brief high-probability hops (0.96s), then back to content -> must NOT mute!
    d1 = fsm.step(0.95, rms_dbfs=-16.0)
    assert not d1.should_mute
    d2 = fsm.step(0.88, rms_dbfs=-16.0)
    assert d2.state == MuteState.SUSPECTED_COMMERCIAL
    assert not d2.should_mute

    d3 = fsm.step(0.20, rms_dbfs=-21.0)
    assert d3.state == MuteState.CONTENT_AUDIBLE
    assert not d3.should_mute


def test_commercial_onset_mutes_within_2_seconds() -> None:
    """Sustained commercial probabilities >= T_mute must mute within N_mute=3 hops (1.44s)."""
    cfg = FSMConfig(hop_duration_s=0.48, t_mute=0.72, n_mute=3, rolling_window_hops=2)
    fsm = SanityStateMachine(cfg)

    fsm.step(0.10, rms_dbfs=-24.0, timestamp_s=0.48)
    # Commercial starts at t=0.48s; next 3 hops at 0.96, 1.44, 1.92
    d1 = fsm.step(0.92, rms_dbfs=-14.0, timestamp_s=0.96)
    # Rolling mean of [0.10, 0.92] = 0.51 < 0.72 on very first overlapping boundary hop
    assert not d1.should_mute

    d2 = fsm.step(0.94, rms_dbfs=-14.0, timestamp_s=1.44)
    assert d2.state == MuteState.SUSPECTED_COMMERCIAL
    assert not d2.should_mute

    d3 = fsm.step(0.95, rms_dbfs=-14.0, timestamp_s=1.92)
    assert d3.state == MuteState.SUSPECTED_COMMERCIAL
    assert not d3.should_mute

    d4 = fsm.step(0.96, rms_dbfs=-14.0, timestamp_s=2.40)
    assert d4.state == MuteState.COMMERCIAL_MUTED
    assert d4.should_mute
    assert (2.40 - 0.48) == pytest.approx(1.92)  # < 2.0s P0/P2 target!


def test_inter_commercial_silence_gap_stays_muted() -> None:
    """A 0.5s-1.0s silent black frame between Ad 1 and Ad 2 must NOT unmute playback."""
    cfg = FSMConfig(
        hop_duration_s=0.48,
        t_mute=0.72,
        t_unmute=0.38,
        n_mute=3,
        n_unmute=2,
        min_mute_hold_s=2.0,
    )
    fsm = SanityStateMachine(cfg)

    # Enter COMMERCIAL_MUTED and pass min_mute_hold_s
    for _ in range(10):
        d = fsm.step(0.92, rms_dbfs=-15.0)
    assert d.state == MuteState.COMMERCIAL_MUTED
    assert d.should_mute

    # 2 hops (0.96s) of black-frame silence between Ad 1 and Ad 2 (even if model outputs p=0.05!)
    s1 = fsm.step(0.05, rms_dbfs=-65.0)
    s2 = fsm.step(0.05, rms_dbfs=-65.0)
    assert s1.should_mute
    assert s2.should_mute
    assert s2.reason == "inter_ad_silence_bridge"

    # Ad 2 begins immediately after silence
    a2 = fsm.step(0.90, rms_dbfs=-14.0)
    assert a2.state == MuteState.COMMERCIAL_MUTED
    assert a2.should_mute


def test_fast_unmute_when_content_resumes() -> None:
    """When real non-silent content returns after min_mute_hold_s, unmute in 2 hops (0.96s < 1.5s)."""
    cfg = FSMConfig(
        hop_duration_s=0.48,
        t_mute=0.72,
        t_unmute=0.38,
        n_mute=3,
        n_unmute=2,
        min_mute_hold_s=2.40,
    )
    fsm = SanityStateMachine(cfg)

    # Commercial plays for 15 seconds
    for _ in range(32):
        d = fsm.step(0.93, rms_dbfs=-14.0)
    assert d.should_mute

    # Show dialogue resumes
    u1 = fsm.step(0.18, rms_dbfs=-22.0)
    assert u1.state == MuteState.SUSPECTED_CONTENT
    assert u1.should_mute  # 1st hop

    u2 = fsm.step(0.12, rms_dbfs=-21.0)
    assert u2.state == MuteState.CONTENT_AUDIBLE
    assert not u2.should_mute  # Restored at 2 hops = 0.96s (< 1.5s target)!


def test_manual_override_and_cooldown() -> None:
    """US-03: Manual override force-unmutes immediately and blocks re-muting during cooldown."""
    cfg = FSMConfig(hop_duration_s=0.5, t_mute=0.70, n_mute=3, override_cooldown_s=5.0)
    fsm = SanityStateMachine(cfg)

    for i in range(1, 6):
        d = fsm.step(0.95, rms_dbfs=-14.0, timestamp_s=i * 0.5)
    assert d.should_mute

    # User clicks Manual Override at t=2.5s
    ov = fsm.trigger_manual_override(timestamp_s=2.5)
    assert ov.state == MuteState.MANUAL_OVERRIDE_COOLDOWN
    assert not ov.should_mute
    assert ov.cooldown_remaining_s == pytest.approx(5.0)

    # High ad probability continues during 5.0s cooldown -> must stay unmuted!
    for t in [3.0, 4.5, 7.0]:
        c = fsm.step(0.99, rms_dbfs=-13.0, timestamp_s=t)
        assert not c.should_mute
        assert c.state == MuteState.MANUAL_OVERRIDE_COOLDOWN

    # After t=7.5s cooldown expires; requires fresh N_mute=3 hops to mute again
    e1 = fsm.step(0.95, rms_dbfs=-13.0, timestamp_s=7.5)
    assert not e1.should_mute
    e2 = fsm.step(0.95, rms_dbfs=-13.0, timestamp_s=8.0)
    assert not e2.should_mute
    e3 = fsm.step(0.95, rms_dbfs=-13.0, timestamp_s=8.5)
    assert e3.should_mute


def test_prolonged_silence_auto_unmutes_and_digital_zero_warns() -> None:
    """Stopping playback while muted auto-unmutes after 5s; sustained 0.0 PCM raises permission warning."""
    cfg = FSMConfig(
        hop_duration_s=0.5,
        max_playback_stop_silence_s=5.0,
        digital_zero_warning_hops=10,
    )
    fsm = SanityStateMachine(cfg)

    for _ in range(5):
        d = fsm.step(0.95, rms_dbfs=-14.0)
    assert d.should_mute

    # 10 hops (5.0s) of digital zero PCM
    for i in range(10):
        d = fsm.step(0.01, rms_dbfs=-240.0, is_digital_zero=True)
        if i < 9:
            assert not d.permission_warning
    assert not d.should_mute
    assert d.reason == "prolonged_silence_auto_unmute"
    assert d.permission_warning
