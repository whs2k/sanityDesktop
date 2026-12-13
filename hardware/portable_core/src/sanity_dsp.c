/*
 * sanity_dsp.c — Portable C11 16 kHz -> 96x64 Log-Mel Spectrogram & Anti-Aliased Resampler
 *
 * Exact mathematical parity (< 1e-5 max abs diff) with ml/features/log_mel.py
 * and docs/DSP_SPEC.md. Zero external dependencies; ready for macOS Swift & ESP32-S3.
 */

#include "sanity_core.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double hz_to_htk_mel(double hz) {
    return 1127.0 * log(1.0 + hz / 700.0);
}

static uint16_t bit_reverse_9(uint16_t x) {
    /* 512 = 2^9 -> 9-bit reversal */
    uint16_t r = 0;
    for (int i = 0; i < 9; ++i) {
        r = (uint16_t)((r << 1) | (x & 1));
        x >>= 1;
    }
    return r;
}

void sanity_dsp_init(sanity_dsp_ctx_t *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));

    /* 1. Periodic Hann window: 0.5 - 0.5 * cos(2*pi*n / 400) */
    for (int n = 0; n < SANITY_FRAME_LENGTH; ++n) {
        double w = 0.5 - 0.5 * cos((2.0 * M_PI * (double)n) / (double)SANITY_FRAME_LENGTH);
        ctx->hann_window[n] = (float)w;
    }

    /* 2. 512-point FFT bit-reversal table and twiddle factors */
    for (uint16_t i = 0; i < SANITY_FFT_LENGTH; ++i) {
        ctx->bitrev[i] = bit_reverse_9(i);
    }
    for (int k = 0; k < SANITY_FFT_LENGTH / 2; ++k) {
        double angle = -2.0 * M_PI * (double)k / (double)SANITY_FFT_LENGTH;
        ctx->twiddle_cos[k] = (float)cos(angle);
        ctx->twiddle_sin[k] = (float)sin(angle);
    }

    /* 3. Exact 64-band HTK Mel filterbank (257 x 64) matching docs/DSP_SPEC.md Section 3.4 */
    double mel_min = hz_to_htk_mel((double)SANITY_MEL_MIN_HZ);
    double mel_max = hz_to_htk_mel((double)SANITY_MEL_MAX_HZ);
    double mel_edges[SANITY_MEL_BANDS + 2];
    for (int i = 0; i < SANITY_MEL_BANDS + 2; ++i) {
        mel_edges[i] = mel_min + ((double)i / (double)(SANITY_MEL_BANDS + 1)) * (mel_max - mel_min);
    }

    double bin_mels[SANITY_SPECTRUM_BINS];
    bin_mels[0] = 0.0;
    double nyquist = (double)SANITY_SAMPLE_RATE / 2.0;
    for (int k = 1; k < SANITY_SPECTRUM_BINS; ++k) {
        double freq_hz = ((double)k / (double)(SANITY_SPECTRUM_BINS - 1)) * nyquist;
        bin_mels[k] = hz_to_htk_mel(freq_hz);
    }

    for (int b = 0; b < SANITY_MEL_BANDS; ++b) {
        double lower = mel_edges[b];
        double center = mel_edges[b + 1];
        double upper = mel_edges[b + 2];

        int first_nonzero = -1;
        int last_nonzero = -1;

        /* DC bin k=0 is explicitly zeroed per spec */
        ctx->mel_weights[0 * SANITY_MEL_BANDS + b] = 0.0f;

        for (int k = 1; k < SANITY_SPECTRUM_BINS; ++k) {
            double lower_slope = (bin_mels[k] - lower) / (center - lower);
            double upper_slope = (upper - bin_mels[k]) / (upper - center);
            double w = lower_slope < upper_slope ? lower_slope : upper_slope;
            if (w < 0.0) w = 0.0;
            float wf = (float)w;
            ctx->mel_weights[k * SANITY_MEL_BANDS + b] = wf;
            if (wf > 0.0f) {
                if (first_nonzero < 0) first_nonzero = k;
                last_nonzero = k;
            }
        }

        if (first_nonzero >= 0) {
            ctx->mel_bin_start[b] = (uint16_t)first_nonzero;
            ctx->mel_bin_count[b] = (uint16_t)(last_nonzero - first_nonzero + 1);
        } else {
            ctx->mel_bin_start[b] = 0;
            ctx->mel_bin_count[b] = 0;
        }
    }

    ctx->initialized = true;
}

static void fft_512_real_magnitude(
    const sanity_dsp_ctx_t *ctx,
    const float *frame_400,
    float *out_mag_257
) {
    double re[SANITY_FFT_LENGTH];
    double im[SANITY_FFT_LENGTH];

    /* Window & bit-reversed load into 512-pt buffer (zero-padded for n >= 400) */
    for (int i = 0; i < SANITY_FFT_LENGTH; ++i) {
        uint16_t src = ctx->bitrev[i];
        re[i] = (src < SANITY_FRAME_LENGTH)
            ? ((double)frame_400[src] * (double)ctx->hann_window[src])
            : 0.0;
        im[i] = 0.0;
    }

    /* Iterative Radix-2 Cooley-Tukey 512-pt FFT (9 stages) */
    for (int stage = 1; stage <= 9; ++stage) {
        int m = 1 << stage;
        int half_m = m >> 1;
        int twiddle_step = SANITY_FFT_LENGTH / m;

        for (int k = 0; k < SANITY_FFT_LENGTH; k += m) {
            int tw_idx = 0;
            for (int j = 0; j < half_m; ++j) {
                double wr = cos(-2.0 * M_PI * (double)tw_idx / (double)SANITY_FFT_LENGTH);
                double wi = sin(-2.0 * M_PI * (double)tw_idx / (double)SANITY_FFT_LENGTH);
                tw_idx += twiddle_step;

                int u = k + j;
                int v = u + half_m;

                double tr = wr * re[v] - wi * im[v];
                double ti = wr * im[v] + wi * re[v];

                double ur = re[u];
                double ui = im[u];

                re[u] = ur + tr;
                im[u] = ui + ti;
                re[v] = ur - tr;
                im[v] = ui - ti;
            }
        }
    }

    for (int k = 0; k < SANITY_SPECTRUM_BINS; ++k) {
        out_mag_257[k] = (float)sqrt(re[k] * re[k] + im[k] * im[k]);
    }
}

size_t sanity_dsp_extract_frames(
    const sanity_dsp_ctx_t *ctx,
    const float *pcm_16k,
    size_t num_samples,
    float *out_frames
) {
    if (!ctx || !ctx->initialized || !pcm_16k || !out_frames) return 0;
    if (num_samples < SANITY_FRAME_LENGTH) return 0;

    size_t num_frames = 1 + (num_samples - SANITY_FRAME_LENGTH) / SANITY_FRAME_HOP;
    float mag[SANITY_SPECTRUM_BINS];

    for (size_t t = 0; t < num_frames; ++t) {
        const float *frame_ptr = pcm_16k + t * SANITY_FRAME_HOP;
        fft_512_real_magnitude(ctx, frame_ptr, mag);

        float *out_row = out_frames + t * SANITY_MEL_BANDS;
        for (int b = 0; b < SANITY_MEL_BANDS; ++b) {
            uint16_t start = ctx->mel_bin_start[b];
            uint16_t count = ctx->mel_bin_count[b];
            float acc = 0.0f;
            for (uint16_t offset = 0; offset < count; ++offset) {
                uint16_t k = start + offset;
                acc += mag[k] * ctx->mel_weights[k * SANITY_MEL_BANDS + b];
            }
            out_row[b] = logf(acc + SANITY_LOG_OFFSET);
        }
    }

    return num_frames;
}

void sanity_dsp_compute_stats(
    const float *pcm,
    size_t num_samples,
    sanity_acoustic_stats_t *out_stats
) {
    if (!out_stats) return;
    if (!pcm || num_samples == 0) {
        out_stats->rms_dbfs = -240.0f;
        out_stats->peak_dbfs = -240.0f;
        out_stats->crest_db = 0.0f;
        out_stats->is_digital_zero = true;
        return;
    }

    double sum_sq = 0.0;
    float abs_max = 0.0f;
    for (size_t i = 0; i < num_samples; ++i) {
        float v = pcm[i];
        float av = fabsf(v);
        if (av > abs_max) abs_max = av;
        sum_sq += (double)v * (double)v;
    }

    double rms = sqrt(sum_sq / (double)num_samples);
    float rms_db = (float)(20.0 * log10(rms + 1.0e-12));
    float peak_db = (float)(20.0 * log10((double)abs_max + 1.0e-12));
    float crest = peak_db - rms_db;

    out_stats->rms_dbfs = rms_db;
    out_stats->peak_dbfs = peak_db;
    out_stats->crest_db = (crest > 0.0f) ? crest : 0.0f;
    out_stats->is_digital_zero = (abs_max == 0.0f);
}

int sanity_dsp_extract_patch(
    const sanity_dsp_ctx_t *ctx,
    const float *pcm_15600,
    float *out_patch_96x64,
    sanity_acoustic_stats_t *out_stats
) {
    if (!ctx || !ctx->initialized || !pcm_15600 || !out_patch_96x64) return -1;
    size_t frames = sanity_dsp_extract_frames(
        ctx, pcm_15600, SANITY_PATCH_SAMPLES, out_patch_96x64
    );
    if (frames != SANITY_PATCH_FRAMES) return -2;
    if (out_stats) {
        sanity_dsp_compute_stats(pcm_15600, SANITY_PATCH_SAMPLES, out_stats);
    }
    return 0;
}

/* ============================================================================
 * Real-Time Lock-Free-Safe Anti-Aliased Downsampler (Core Audio -> 16 kHz Mono)
 * ============================================================================ */
void sanity_resampler_init(sanity_resampler_t *rs, uint32_t input_rate, uint32_t channels) {
    if (!rs) return;
    memset(rs, 0, sizeof(*rs));
    rs->input_rate = (input_rate > 0) ? input_rate : SANITY_SAMPLE_RATE;
    rs->channels = (channels > 0) ? channels : 1;
    rs->step = (double)rs->input_rate / (double)SANITY_SAMPLE_RATE;
    rs->phase = 0.0;

    /* Design 32-tap Blackman-windowed low-pass FIR at f_c = min(7600 Hz, 0.475 * input_rate) */
    double fc_hz = 7600.0;
    if (0.475 * (double)rs->input_rate < fc_hz) {
        fc_hz = 0.475 * (double)rs->input_rate;
    }
    double fc_norm = fc_hz / (double)rs->input_rate; /* cycles per input sample */
    double center = 0.5 * (double)(SANITY_RESAMPLER_TAPS - 1);
    double sum = 0.0;

    for (int i = 0; i < SANITY_RESAMPLER_TAPS; ++i) {
        double x = (double)i - center;
        double sinc = (fabs(x) < 1.0e-9)
            ? (2.0 * fc_norm)
            : (sin(2.0 * M_PI * fc_norm * x) / (M_PI * x));
        double w = 0.42
            - 0.50 * cos((2.0 * M_PI * (double)i) / (double)(SANITY_RESAMPLER_TAPS - 1))
            + 0.08 * cos((4.0 * M_PI * (double)i) / (double)(SANITY_RESAMPLER_TAPS - 1));
        double h = sinc * w;
        rs->fir_taps[i] = (float)h;
        sum += h;
    }
    if (sum > 0.0) {
        for (int i = 0; i < SANITY_RESAMPLER_TAPS; ++i) {
            rs->fir_taps[i] = (float)((double)rs->fir_taps[i] / sum);
        }
    }
}

size_t sanity_resampler_process_interleaved(
    sanity_resampler_t *rs,
    const float *in_pcm,
    size_t num_in_frames,
    float *out_16k_mono,
    size_t max_out_samples
) {
    if (!rs || !in_pcm || !out_16k_mono || num_in_frames == 0 || max_out_samples == 0) {
        return 0;
    }

    const uint32_t ch = rs->channels;
    const float inv_ch = 1.0f / (float)ch;

    /* Fast path: exact 16 kHz input */
    if (rs->input_rate == SANITY_SAMPLE_RATE) {
        size_t n = (num_in_frames < max_out_samples) ? num_in_frames : max_out_samples;
        for (size_t i = 0; i < n; ++i) {
            float mono = 0.0f;
            const float *frame = in_pcm + i * ch;
            for (uint32_t c = 0; c < ch; ++c) mono += frame[c];
            mono *= inv_ch;
            if (mono > 1.0f) mono = 1.0f;
            if (mono < -1.0f) mono = -1.0f;
            out_16k_mono[i] = mono;
        }
        return n;
    }

    size_t out_count = 0;
    for (size_t i = 0; i < num_in_frames; ++i) {
        /* Downmix frame to mono and push into circular FIR history */
        float mono = 0.0f;
        const float *frame = in_pcm + i * ch;
        for (uint32_t c = 0; c < ch; ++c) mono += frame[c];
        mono *= inv_ch;

        rs->history[rs->hist_pos] = mono;
        uint32_t newest = rs->hist_pos;
        rs->hist_pos = (rs->hist_pos + 1) & (SANITY_RESAMPLER_HIST - 1);
        if (rs->primed < SANITY_RESAMPLER_TAPS) rs->primed++;

        /* Emit output samples whenever fractional phase <= 0.0 */
        while (rs->phase <= 0.0 && out_count < max_out_samples) {
            /* Compute anti-aliased sample at newest and (newest - 1) for linear sub-sample interp */
            float y_curr = 0.0f;
            float y_prev = 0.0f;
            for (uint32_t tap = 0; tap < SANITY_RESAMPLER_TAPS; ++tap) {
                uint32_t idx_c = (newest + SANITY_RESAMPLER_HIST - tap) & (SANITY_RESAMPLER_HIST - 1);
                uint32_t idx_p = (newest + SANITY_RESAMPLER_HIST - tap - 1) & (SANITY_RESAMPLER_HIST - 1);
                float h = rs->fir_taps[tap];
                y_curr += rs->history[idx_c] * h;
                y_prev += rs->history[idx_p] * h;
            }
            /* rs->phase is in (-1.0, 0.0]: alpha = 1.0 + phase interpolates between prev and curr */
            float alpha = (float)(1.0 + rs->phase);
            if (alpha < 0.0f) alpha = 0.0f;
            if (alpha > 1.0f) alpha = 1.0f;
            float y = y_prev + alpha * (y_curr - y_prev);
            if (y > 1.0f) y = 1.0f;
            if (y < -1.0f) y = -1.0f;
            out_16k_mono[out_count++] = y;
            rs->phase += rs->step;
        }
        rs->phase -= 1.0;
    }

    return out_count;
}
