# Sanity Canonical DSP Specification (`DSP_SPEC.md`)

**Version:** `1.0.0`  
**Status:** Frozen Cross-Platform Mathematical Contract (Python / Swift / C11 / ESP32-S3 `esp-dsp`)

## 1. Purpose

Stock audio models (such as TensorFlow Hub YAMNet) embed `AudioSpectrogram` and `Mfcc` ops inside the TensorFlow graph, which require Flex/Select-TF delegates and fail on `tflite-micro` (`esp-tflite-micro`).

Sanity decouples feature extraction from neural network inference. Every platform—Python offline training (`ml/features/log_mel.py`), the macOS menu bar engine (`macos_app/`), and embedded firmware (`hardware/portable_core/`)—must execute the **exact mathematical contract** defined below, matching within an element-wise maximum absolute tolerance of **`1.0e-4`** on golden 16 kHz WAV fixtures.

---

## 2. Canonical Signal & Spectrogram Parameters

| Parameter | Symbol | Canonical Value | Notes |
| :--- | :--- | :--- | :--- |
| Sample Rate | $f_s$ | `16,000 Hz` | Mono PCM, normalized float32 in `[-1.0, 1.0]` |
| Frame Length | $L$ | `400 samples` (`25.0 ms`) | Zero-padded to $N_{\text{FFT}} = 512$ |
| Frame Hop | $H$ | `160 samples` (`10.0 ms`) | 100 frames per second |
| FFT Length | $N_{\text{FFT}}$ | `512` | Real FFT producing $K = 257$ bins (`0..256`) |
| Window Function | $w[n]$ | Periodic Hann | $w[n] = 0.5 - 0.5 \cos(2\pi n / 400),\ n \in [0, 399]$ |
| Spectrum Type | $S[t, k]$ | Magnitude (`L2`) | $\sqrt{\text{Re}(X[t,k])^2 + \text{Im}(X[t,k])^2}$ |
| Mel Filterbank | $M[k, b]$ | `64` HTK triangular bands | $f_{\min} = 125.0\text{ Hz}$, $f_{\max} = 7500.0\text{ Hz}$, DC bin $k=0$ zeroed |
| Log Floor | $\epsilon$ | `1.0e-6` | Natural logarithm: $\ln(\text{mel} + 10^{-6})$ |
| Patch Dimensions | $(T, B)$ | `96 × 64` | Tensor layout `(1, 96, 64, 1)` (`NHWC`) |
| Samples per Patch | $N_{\text{patch}}$ | `15,600 samples` (`0.975 s`) | $(96 - 1) \times 160 + 400 = 15,600$ |
| Inference Hop | $\Delta T$ | `48 frames` (`0.480 s`) | `7,680` samples at 16 kHz (50% patch overlap) |

---

## 3. Exact Mathematical Equations

### 3.1 Resampling & Downmixing (Ingest Adapter)
1. **Channel Mixdown:** Multi-channel PCM $x_c[n]$ ($C$ channels) is downmixed to mono prior to resampling:
   $$x_{\text{mono}}[n] = \frac{1}{C} \sum_{c=0}^{C-1} x_c[n]$$
2. **Anti-Aliased Downsampling to 16 kHz:** When input arrives at $f_{\text{in}} \neq 16000\text{ Hz}$ (e.g., Core Audio `48,000 Hz` or `44,100 Hz`), apply a low-pass anti-aliasing FIR filter with cutoff $f_c = 7,600\text{ Hz}$ (below the 8,000 Hz Nyquist frequency) followed by rational/linear polyphase decimation to `16,000 Hz`.
3. **16-bit PCM Normalization:** Signed 16-bit integer WAV samples `int16` are converted via `float32(s) / 32768.0f`.

### 3.2 Framing & Periodic Hann Window
Given a contiguous buffer of $N \ge 400$ samples at 16 kHz, frame $t \in [0, T-1]$ starts at sample index $t \cdot 160$:
$$x_w[t, n] = \begin{cases} x[t \cdot 160 + n] \cdot \left(0.5 - 0.5 \cos\left(\frac{2\pi n}{400}\right)\right), & 0 \le n < 400 \\ 0, & 400 \le n < 512 \end{cases}$$

### 3.3 512-Point Real FFT & Magnitude Spectrum
For each frame $t$ and frequency bin $k \in [0, 256]$:
$$X[t, k] = \sum_{n=0}^{511} x_w[t, n] \, e^{-j 2\pi k n / 512}$$
$$S[t, k] = \sqrt{\text{Re}(X[t, k])^2 + \text{Im}(X[t, k])^2}$$

### 3.4 64-Band HTK Mel Weight Matrix
Define the scale-free HTK Mel mapping:
$$\mu(f) = 1127.0 \ln\left(1.0 + \frac{f}{700.0}\right)$$
Let $\mu_0, \mu_1, \dots, \mu_{65}$ be `66` evenly spaced points on $[\mu(125.0), \mu(7500.0)]$:
$$\mu_i = \mu(125.0) + \frac{i}{65}\big(\mu(7500.0) - \mu(125.0)\big), \quad i \in [0, 65]$$
For each FFT bin $k \in [1, 256]$ with frequency $f_k = \frac{16000 \cdot k}{512} = 31.25 k$ and mel coordinate $\hat{\mu}_k = \mu(f_k)$, the weight for band $b \in [0, 63]$ is:
$$M[k, b] = \max\left(0.0,\ \min\left(\frac{\hat{\mu}_k - \mu_b}{\mu_{b+1} - \mu_b},\ \frac{\mu_{b+2} - \hat{\mu}_k}{\mu_{b+2} - \mu_{b+1}}\right)\right)$$
with $M[0, b] = 0.0$ for all $b$ (explicit DC exclusion matching `tf.signal.linear_to_mel_weight_matrix`).

### 3.5 Log-Mel Compression
For frame $t \in [0, 95]$ and mel band $b \in [0, 63]$:
$$E[t, b] = \sum_{k=0}^{256} S[t, k] \cdot M[k, b]$$
$$L[t, b] = \ln\big(E[t, b] + 10^{-6}\big)$$
Note that $L[t, b] \in [-13.815511, +\infty)$, typically spanning `[-13.82, +4.50]` for normalized `[-1, 1]` audio.

### 3.6 INT8 Input Quantization Contract
At inference time, the float32 patch $L[t, b]$ of shape `(1, 96, 64, 1)` is quantized directly into the `.tflite` model's `int8` input tensor using the input tensor's embedded quantization parameters $(s_{\text{in}}, z_{\text{in}})$:
$$q_{\text{in}}[t, b] = \text{clip}\left(\text{round}\left(\frac{L[t, b]}{s_{\text{in}}}\right) + z_{\text{in}},\ -128,\ 127\right)$$

---

## 4. Auxiliary Macro-Acoustic Metrics (Per `0.975s` Patch)

Computed in $O(N_{\text{patch}})$ alongside the log-mel patch for diagnostic telemetry and silence-bridge state machine gating:
1. **RMS Level (dBFS):** $\text{RMS}_{\text{dBFS}} = 20 \log_{10}\left(\sqrt{\frac{1}{N_{\text{patch}}}\sum_{n} x[n]^2} + 10^{-12}\right)$
2. **Peak Level (dBFS):** $\text{Peak}_{\text{dBFS}} = 20 \log_{10}\left(\max_n |x[n]| + 10^{-12}\right)$
3. **Crest Factor (dB):** $\text{Crest}_{\text{dB}} = \text{Peak}_{\text{dBFS}} - \text{RMS}_{\text{dBFS}}$
4. **Digital Zero Flag:** `is_digital_zero = (max_n |x[n]| == 0.0f)` (triggers macOS audio capture permission warning if sustained across $> 10$ consecutive active hops).
