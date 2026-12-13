/*
 * sanity_fsm.c — Portable C11 Commercial Mute/Unmute Dual-Horizon Hysteresis State Machine
 *
 * 100% logic-identical to engine/state_machine.py for macOS Swift & ESP32-S3 parity.
 */

#include "sanity_core.h"

#include <string.h>

#define SANITY_FSM_MACRO_HISTORY 8
#define SANITY_FSM_MACRO_EVAL    6

sanity_fsm_config_t sanity_fsm_default_config(void) {
    sanity_fsm_config_t cfg;
    cfg.hop_duration_s = 0.48f;
    cfg.t_mute = 0.70f;
    cfg.t_unmute = 0.34f;
    cfg.n_mute = 2;
    cfg.n_unmute = 2;
    cfg.rolling_window_hops = 2;
    cfg.min_mute_hold_s = 2.40f;
    cfg.override_cooldown_s = 15.0f;
    cfg.silence_threshold_dbfs = -50.0f;
    cfg.max_playback_stop_silence_s = 5.0f;
    cfg.digital_zero_warning_hops = 10;
    return cfg;
}

static bool fsm_should_mute(sanity_mute_state_t s) {
    return (s == SANITY_STATE_COMMERCIAL_MUTED) || (s == SANITY_STATE_SUSPECTED_CONTENT);
}

static sanity_fsm_decision_t fsm_build_decision(
    const sanity_fsm_t *fsm,
    sanity_mute_state_t prev_state,
    const char *reason
) {
    sanity_fsm_decision_t d;
    d.state = fsm->state;
    d.previous_state = prev_state;
    d.should_mute = fsm_should_mute(fsm->state);
    d.transitioned = (fsm->state != prev_state);
    d.raw_prob = fsm->last_raw_prob;
    d.smoothed_prob = fsm->last_smoothed_prob;
    d.rms_dbfs = fsm->last_rms_dbfs;
    d.consecutive_mute_hops = fsm->consecutive_mute_hops;
    d.consecutive_unmute_hops = fsm->consecutive_unmute_hops;

    if (d.should_mute && fsm->current_time_s > fsm->mute_started_time_s) {
        d.mute_elapsed_s = (float)(fsm->current_time_s - fsm->mute_started_time_s);
    } else {
        d.mute_elapsed_s = 0.0f;
    }

    if (fsm->state == SANITY_STATE_MANUAL_OVERRIDE_COOLDOWN &&
        fsm->cooldown_until_time_s > fsm->current_time_s) {
        d.cooldown_remaining_s = (float)(fsm->cooldown_until_time_s - fsm->current_time_s);
    } else {
        d.cooldown_remaining_s = 0.0f;
    }

    d.permission_warning = (fsm->consecutive_zero_hops >= fsm->config.digital_zero_warning_hops);
    d.reason = reason;
    return d;
}

void sanity_fsm_init(sanity_fsm_t *fsm, const sanity_fsm_config_t *cfg) {
    if (!fsm) return;
    memset(fsm, 0, sizeof(*fsm));
    fsm->config = cfg ? *cfg : sanity_fsm_default_config();
    if (fsm->config.rolling_window_hops < 1) {
        fsm->config.rolling_window_hops = 1;
    }
    if (fsm->config.rolling_window_hops > SANITY_FSM_MACRO_HISTORY) {
        fsm->config.rolling_window_hops = SANITY_FSM_MACRO_HISTORY;
    }
    sanity_fsm_reset(fsm);
}

void sanity_fsm_reset(sanity_fsm_t *fsm) {
    if (!fsm) return;
    fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
    memset(fsm->prob_history, 0, sizeof(fsm->prob_history));
    fsm->hist_count = 0;
    fsm->hist_head = 0;
    fsm->consecutive_mute_hops = 0;
    fsm->consecutive_unmute_hops = 0;
    fsm->consecutive_silence_hops = 0;
    fsm->consecutive_zero_hops = 0;
    fsm->mute_started_time_s = 0.0;
    fsm->cooldown_until_time_s = 0.0;
    fsm->current_time_s = 0.0;
    fsm->last_rms_dbfs = -100.0f;
    fsm->last_raw_prob = 0.0f;
    fsm->last_smoothed_prob = 0.0f;
}

static void fsm_clear_history(sanity_fsm_t *fsm) {
    fsm->hist_count = 0;
    fsm->hist_head = 0;
}

static void fsm_push_prob(sanity_fsm_t *fsm, float prob) {
    fsm->prob_history[fsm->hist_head] = prob;
    fsm->hist_head = (fsm->hist_head + 1) % SANITY_FSM_MACRO_HISTORY;
    if (fsm->hist_count < SANITY_FSM_MACRO_HISTORY) {
        fsm->hist_count++;
    }
}

static float fsm_mean_recent(const sanity_fsm_t *fsm, int32_t max_hops) {
    if (fsm->hist_count <= 0 || max_hops <= 0) return 0.0f;
    int32_t n = (fsm->hist_count < max_hops) ? fsm->hist_count : max_hops;
    int32_t start = (fsm->hist_head - n + SANITY_FSM_MACRO_HISTORY) % SANITY_FSM_MACRO_HISTORY;
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        int32_t idx = (start + i) % SANITY_FSM_MACRO_HISTORY;
        sum += (double)fsm->prob_history[idx];
    }
    return (float)(sum / (double)n);
}

static float fsm_max_recent(const sanity_fsm_t *fsm, int32_t max_hops) {
    if (fsm->hist_count <= 0 || max_hops <= 0) return 0.0f;
    int32_t n = (fsm->hist_count < max_hops) ? fsm->hist_count : max_hops;
    int32_t start = (fsm->hist_head - n + SANITY_FSM_MACRO_HISTORY) % SANITY_FSM_MACRO_HISTORY;
    float mx = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        int32_t idx = (start + i) % SANITY_FSM_MACRO_HISTORY;
        if (fsm->prob_history[idx] > mx) {
            mx = fsm->prob_history[idx];
        }
    }
    return mx;
}

sanity_fsm_decision_t sanity_fsm_trigger_override(
    sanity_fsm_t *fsm,
    float cooldown_s,
    double timestamp_s
) {
    sanity_mute_state_t prev = fsm->state;
    if (timestamp_s >= 0.0) {
        fsm->current_time_s = timestamp_s;
    }
    float duration = (cooldown_s >= 0.0f) ? cooldown_s : fsm->config.override_cooldown_s;
    if (duration < 0.0f) duration = 0.0f;
    fsm->state = SANITY_STATE_MANUAL_OVERRIDE_COOLDOWN;
    fsm->cooldown_until_time_s = fsm->current_time_s + (double)duration;
    fsm->consecutive_mute_hops = 0;
    fsm->consecutive_unmute_hops = 0;
    fsm_clear_history(fsm);
    return fsm_build_decision(fsm, prev, "manual_override_activated");
}

sanity_fsm_decision_t sanity_fsm_set_paused(
    sanity_fsm_t *fsm,
    bool paused,
    double timestamp_s
) {
    sanity_mute_state_t prev = fsm->state;
    if (timestamp_s >= 0.0) {
        fsm->current_time_s = timestamp_s;
    }
    fsm->consecutive_mute_hops = 0;
    fsm->consecutive_unmute_hops = 0;
    fsm_clear_history(fsm);
    if (paused) {
        fsm->state = SANITY_STATE_PAUSED;
        return fsm_build_decision(fsm, prev, "paused_by_user");
    }
    fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
    return fsm_build_decision(fsm, prev, "resumed_by_user");
}

sanity_fsm_decision_t sanity_fsm_step(
    sanity_fsm_t *fsm,
    float commercial_prob,
    float rms_dbfs,
    bool is_digital_zero,
    double timestamp_s
) {
    sanity_mute_state_t prev = fsm->state;
    if (timestamp_s >= 0.0) {
        fsm->current_time_s = timestamp_s;
    } else {
        fsm->current_time_s += (double)fsm->config.hop_duration_s;
    }

    float prob = commercial_prob;
    if (prob < 0.0f) prob = 0.0f;
    if (prob > 1.0f) prob = 1.0f;

    fsm->last_raw_prob = prob;
    fsm->last_rms_dbfs = rms_dbfs;

    if (is_digital_zero) {
        fsm->consecutive_zero_hops++;
    } else {
        fsm->consecutive_zero_hops = 0;
    }

    bool is_silent = is_digital_zero || (rms_dbfs < fsm->config.silence_threshold_dbfs);
    if (is_silent) {
        fsm->consecutive_silence_hops++;
    } else {
        fsm->consecutive_silence_hops = 0;
    }

    if (fsm->state == SANITY_STATE_PAUSED) {
        fsm->last_smoothed_prob = prob;
        return fsm_build_decision(fsm, prev, "paused");
    }

    if (fsm->state == SANITY_STATE_MANUAL_OVERRIDE_COOLDOWN) {
        if (fsm->current_time_s + 1.0e-5 < fsm->cooldown_until_time_s) {
            fsm->last_smoothed_prob = prob;
            return fsm_build_decision(fsm, prev, "override_cooldown_active");
        }
        fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
        fsm_clear_history(fsm);
        fsm->consecutive_mute_hops = 0;
        fsm->consecutive_unmute_hops = 0;
    }

    if (!is_silent) {
        fsm_push_prob(fsm, prob);
    }

    float smoothed = fsm_mean_recent(fsm, fsm->config.rolling_window_hops);
    float macro_mean = fsm_mean_recent(fsm, SANITY_FSM_MACRO_EVAL);
    float macro_max = fsm_max_recent(fsm, SANITY_FSM_MACRO_EVAL);
    fsm->last_smoothed_prob = smoothed;

    const char *reason = "steady";

    if (fsm->state == SANITY_STATE_CONTENT_AUDIBLE ||
        fsm->state == SANITY_STATE_SUSPECTED_COMMERCIAL) {
        if (is_silent) {
            fsm->consecutive_mute_hops = 0;
            fsm_clear_history(fsm);
            if (fsm->state == SANITY_STATE_SUSPECTED_COMMERCIAL) {
                fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
                reason = "silence_reset_suspected_commercial";
            }
        } else if (smoothed >= fsm->config.t_mute &&
                   prob >= (fsm->config.t_mute - 0.10f)) {
            fsm->consecutive_mute_hops++;
            if (fsm->consecutive_mute_hops >= fsm->config.n_mute) {
                fsm->state = SANITY_STATE_COMMERCIAL_MUTED;
                fsm->mute_started_time_s = fsm->current_time_s;
                fsm->consecutive_unmute_hops = 0;
                reason = "commercial_onset_confirmed";
            } else {
                fsm->state = SANITY_STATE_SUSPECTED_COMMERCIAL;
                reason = "commercial_onset_accumulating";
            }
        } else {
            fsm->consecutive_mute_hops = 0;
            if (fsm->state == SANITY_STATE_SUSPECTED_COMMERCIAL) {
                fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
                reason = "commercial_spike_rejected";
            }
        }
    } else if (fsm->state == SANITY_STATE_COMMERCIAL_MUTED ||
               fsm->state == SANITY_STATE_SUSPECTED_CONTENT) {
        double mute_elapsed = fsm->current_time_s - fsm->mute_started_time_s;
        if (mute_elapsed < 0.0) mute_elapsed = 0.0;
        double silence_duration = (double)fsm->consecutive_silence_hops * (double)fsm->config.hop_duration_s;

        if (is_silent && silence_duration + 1.0e-5 >= (double)fsm->config.max_playback_stop_silence_s) {
            fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
            fsm->consecutive_mute_hops = 0;
            fsm->consecutive_unmute_hops = 0;
            fsm_clear_history(fsm);
            reason = "prolonged_silence_auto_unmute";
        } else if (is_silent) {
            reason = "inter_ad_silence_bridge";
        } else if (mute_elapsed + 1.0e-5 < (double)fsm->config.min_mute_hold_s) {
            if (prob <= 0.20f && smoothed <= 0.28f) {
                fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
                fsm->consecutive_mute_hops = 0;
                fsm->consecutive_unmute_hops = 0;
                fsm_clear_history(fsm);
                fsm_push_prob(fsm, prob);
                reason = "transient_spike_rollback";
            } else {
                fsm->consecutive_unmute_hops = 0;
                fsm->state = SANITY_STATE_COMMERCIAL_MUTED;
                reason = "min_mute_hold_active";
            }
        } else {
            if (prob <= fsm->config.t_unmute) {
                fsm->consecutive_unmute_hops++;
                int32_t req_unmute =
                    (prob > 0.25f && fsm->hist_count >= 4 && macro_mean >= 0.5625f)
                        ? (fsm->config.n_unmute + 1)
                        : fsm->config.n_unmute;
                if (fsm->consecutive_unmute_hops >= req_unmute) {
                    fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
                    fsm->consecutive_mute_hops = 0;
                    fsm->consecutive_unmute_hops = 0;
                    fsm_clear_history(fsm);
                    fsm_push_prob(fsm, prob);
                    reason = "content_resumed_unmute";
                } else {
                    fsm->state = SANITY_STATE_SUSPECTED_CONTENT;
                    reason = "content_recovery_accumulating";
                }
            } else if (fsm->hist_count >= 6 &&
                       (macro_max < 0.625f || (macro_mean < 0.50f && smoothed < 0.46875f))) {
                fsm->state = SANITY_STATE_CONTENT_AUDIBLE;
                fsm->consecutive_mute_hops = 0;
                fsm->consecutive_unmute_hops = 0;
                fsm_clear_history(fsm);
                fsm_push_prob(fsm, prob);
                reason = "macro_content_drift_unmute";
            } else {
                fsm->consecutive_unmute_hops = 0;
                if (fsm->state == SANITY_STATE_SUSPECTED_CONTENT) {
                    fsm->state = SANITY_STATE_COMMERCIAL_MUTED;
                    reason = "ad_continued_stay_muted";
                }
            }
        }
    }

    return fsm_build_decision(fsm, prev, reason);
}
