#ifndef SANITY_CORE_H
#define SANITY_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Canonical DSP Constants (Frozen Contract v1.0.0 - docs/DSP_SPEC.md)
 * ============================================================================ */
#define SANITY_SAMPLE_RATE        16000
#define SANITY_FRAME_LENGTH       400
#define SANITY_FRAME_HOP          160
#define SANITY_FFT_LENGTH         512
#define SANITY_SPECTRUM_BINS      257
#define SANITY_MEL_BANDS          64
#define SANITY_MEL_MIN_HZ         125.0f
#define SANITY_MEL_MAX_HZ         7500.0f
#define SANITY_LOG_OFFSET         1.0e-6f

#define SANITY_PATCH_FRAMES       96
#define SANITY_PATCH_HOP_FRAMES   48
#define SANITY_PATCH_SAMPLES      15600  /* (96 - 1) * 160 + 400 */
#define SANITY_PATCH_HOP_SAMPLES  7680   /* 48 * 160 */
#define SANITY_PATCH_ELEMENTS     6144   /* 96 * 64 */

typedef struct {
    float rms_dbfs;
    float peak_dbfs;
    float crest_db;
    bool is_digital_zero;
} sanity_acoustic_stats_t;

typedef struct {
    float hann_window[SANITY_FRAME_LENGTH];
    float twiddle_cos[SANITY_FFT_LENGTH / 2];
    float twiddle_sin[SANITY_FFT_LENGTH / 2];
    uint16_t bitrev[SANITY_FFT_LENGTH];
    /* Sparse representation of (257 x 64) HTK Mel matrix for 32x faster MACs */
    uint16_t mel_bin_start[SANITY_MEL_BANDS];
    uint16_t mel_bin_count[SANITY_MEL_BANDS];
    float mel_weights[SANITY_SPECTRUM_BINS * SANITY_MEL_BANDS];
    bool initialized;
} sanity_dsp_ctx_t;

void sanity_dsp_init(sanity_dsp_ctx_t *ctx);

/* Extract (T x 64) row-major log-mel frames from N >= 400 samples @ 16 kHz.
 * Returns number of frames written into out_frames (caller allocates >= (1+(N-400)/160)*64 floats). */
size_t sanity_dsp_extract_frames(
    const sanity_dsp_ctx_t *ctx,
    const float *pcm_16k,
    size_t num_samples,
    float *out_frames
);

/* Extract canonical (96 x 64) float32 log-mel patch + macro-acoustic telemetry from 15,600 samples. */
int sanity_dsp_extract_patch(
    const sanity_dsp_ctx_t *ctx,
    const float *pcm_15600,
    float *out_patch_96x64,
    sanity_acoustic_stats_t *out_stats
);

void sanity_dsp_compute_stats(
    const float *pcm,
    size_t num_samples,
    sanity_acoustic_stats_t *out_stats
);

/* Stateful Anti-Aliased Downsampler (48 kHz / 44.1 kHz / arbitrary -> 16 kHz mono) */
#define SANITY_RESAMPLER_TAPS 32
#define SANITY_RESAMPLER_HIST 64

typedef struct {
    uint32_t input_rate;
    uint32_t channels;
    double step;          /* input_rate / 16000.0 */
    double phase;
    float fir_taps[SANITY_RESAMPLER_TAPS];
    float history[SANITY_RESAMPLER_HIST];
    uint32_t hist_pos;
    uint32_t primed;
} sanity_resampler_t;

void sanity_resampler_init(sanity_resampler_t *rs, uint32_t input_rate, uint32_t channels);

/* Process interleaved float32 input frames (num_in_frames * channels floats)
 * into mono 16 kHz output buffer. Returns number of 16 kHz mono samples produced. */
size_t sanity_resampler_process_interleaved(
    sanity_resampler_t *rs,
    const float *in_pcm,
    size_t num_in_frames,
    float *out_16k_mono,
    size_t max_out_samples
);

/* ============================================================================
 * 2. Hysteresis Finite State Machine (matches engine/state_machine.py)
 * ============================================================================ */
typedef enum {
    SANITY_STATE_CONTENT_AUDIBLE          = 0,
    SANITY_STATE_SUSPECTED_COMMERCIAL     = 1,
    SANITY_STATE_COMMERCIAL_MUTED         = 2,
    SANITY_STATE_SUSPECTED_CONTENT        = 3,
    SANITY_STATE_MANUAL_OVERRIDE_COOLDOWN = 4,
    SANITY_STATE_PAUSED                   = 5
} sanity_mute_state_t;

typedef struct {
    float hop_duration_s;
    float t_mute;
    float t_unmute;
    int32_t n_mute;
    int32_t n_unmute;
    int32_t rolling_window_hops;
    float min_mute_hold_s;
    float override_cooldown_s;
    float silence_threshold_dbfs;
    float max_playback_stop_silence_s;
    int32_t digital_zero_warning_hops;
} sanity_fsm_config_t;

typedef struct {
    sanity_mute_state_t state;
    sanity_mute_state_t previous_state;
    bool should_mute;
    bool transitioned;
    float raw_prob;
    float smoothed_prob;
    float rms_dbfs;
    int32_t consecutive_mute_hops;
    int32_t consecutive_unmute_hops;
    float mute_elapsed_s;
    float cooldown_remaining_s;
    bool permission_warning;
    const char *reason;
} sanity_fsm_decision_t;

#define SANITY_FSM_MAX_WINDOW 16

typedef struct {
    sanity_fsm_config_t config;
    sanity_mute_state_t state;
    float prob_history[SANITY_FSM_MAX_WINDOW];
    int32_t hist_count;
    int32_t hist_head;
    int32_t consecutive_mute_hops;
    int32_t consecutive_unmute_hops;
    int32_t consecutive_silence_hops;
    int32_t consecutive_zero_hops;
    int32_t calm_streak;
    int32_t breath_used;
    bool calm_ready;
    double mute_started_time_s;
    double cooldown_until_time_s;
    double current_time_s;
    float last_rms_dbfs;
    float last_raw_prob;
    float last_smoothed_prob;
} sanity_fsm_t;

sanity_fsm_config_t sanity_fsm_default_config(void);
void sanity_fsm_init(sanity_fsm_t *fsm, const sanity_fsm_config_t *cfg);
void sanity_fsm_reset(sanity_fsm_t *fsm);

sanity_fsm_decision_t sanity_fsm_step(
    sanity_fsm_t *fsm,
    float commercial_prob,
    float rms_dbfs,
    bool is_digital_zero,
    double timestamp_s /* pass < 0.0 to auto-increment by hop_duration_s */
);

sanity_fsm_decision_t sanity_fsm_trigger_override(
    sanity_fsm_t *fsm,
    float cooldown_s,  /* pass < 0.0 to use config.override_cooldown_s */
    double timestamp_s /* pass < 0.0 to keep current_time_s */
);

sanity_fsm_decision_t sanity_fsm_set_paused(
    sanity_fsm_t *fsm,
    bool paused,
    double timestamp_s /* pass < 0.0 to keep current_time_s */
);

/* ============================================================================
 * 3. Portable TFLite Micro INT8 FlatBuffer Executor
 * ============================================================================ */
#define SANITY_TFLM_MAX_TENSORS   384
#define SANITY_TFLM_MAX_OPS       256
#define SANITY_TFLM_ERROR_LEN     256

typedef struct sanity_tflm_model sanity_tflm_model_t;

/* Load and validate an INT8 .tflite FlatBuffer from memory or file path.
 * Rejects any model containing Flex/non-whitelisted ops or non-INT8 execution tensors.
 * Caller provides arena_bytes (e.g., <= 1,200,000 bytes for ESP32-S3 parity). */
sanity_tflm_model_t *sanity_tflm_load_file(
    const char *tflite_path,
    size_t max_arena_bytes,
    char *err_buf,
    size_t err_buf_len
);

sanity_tflm_model_t *sanity_tflm_load_buffer(
    const uint8_t *flatbuffer_data,
    size_t flatbuffer_len,
    size_t max_arena_bytes,
    char *err_buf,
    size_t err_buf_len
);

void sanity_tflm_free(sanity_tflm_model_t *model);

/* Run full-integer INT8 inference on a (96 x 64) float32 log-mel patch:
 * quantizes input float32 -> int8 using input tensor scale/zp, executes INT8 graph,
 * and dequantizes commercial probability in [0.0, 1.0]. Returns 0 on success. */
int sanity_tflm_invoke_patch(
    sanity_tflm_model_t *model,
    const float *patch_96x64,
    float *out_commercial_prob
);

size_t sanity_tflm_arena_used_bytes(const sanity_tflm_model_t *model);
size_t sanity_tflm_num_operators(const sanity_tflm_model_t *model);

#ifdef __cplusplus
}
#endif

#endif /* SANITY_CORE_H */
