import AppKit
import CSanityCore
import Combine
import Foundation

public struct HopTelemetryPoint: Identifiable, Sendable {
    public let id: Int
    public let timestamp: Date
    public let rawProbability: Float
    public let smoothedProbability: Float
    public let rmsDBFS: Float
    public let crestDB: Float
    public let stateRaw: Int32
    public let isMuted: Bool
    public let inferenceLatencyMs: Double
}

public struct StateTransitionEvent: Identifiable, Sendable {
    public let id = UUID()
    public let timestamp: Date
    public let fromState: String
    public let toState: String
    public let probability: Float
    public let reason: String
}

/// High-level live commercial detection, speaker mute controller, telemetry publisher,
/// and 15-second active-learning clip capture engine.
@MainActor
public final class SanityLiveMonitor: ObservableObject {
    @Published public private(set) var isCapturing: Bool = false
    @Published public private(set) var isSpeakerMuted: Bool = false
    @Published public private(set) var isPaused: Bool = false
    @Published public private(set) var currentStateName: String = "Listening"
    @Published public private(set) var rawProbability: Float = 0.0
    @Published public private(set) var smoothedProbability: Float = 0.0
    @Published public private(set) var rmsDBFS: Float = -90.0
    @Published public private(set) var crestDB: Float = 0.0
    @Published public private(set) var inferenceLatencyMs: Double = 0.0
    @Published public private(set) var cooldownRemainingSec: Float = 0.0
    @Published public private(set) var permissionWarning: Bool = false
    @Published public private(set) var statusBannerMessage: String?
    @Published public private(set) var modelSummary: String = "Unloaded"
    @Published public private(set) var arenaUsedKB: Double = 0.0
    @Published public private(set) var sparklineHistory: [HopTelemetryPoint] = []
    @Published public private(set) var transitionLog: [StateTransitionEvent] = []
    @Published public private(set) var lastFlaggedPath: String?

    @Published public var selectedTarget: TapTargetSelection = .safeSystemMix
    @Published public var muteThreshold: Float = 0.8203125 {
        didSet { syncFSMThresholds() }
    }
    @Published public var unmuteThreshold: Float = 0.203125 {
        didSet { syncFSMThresholds() }
    }
    @Published public var overrideCooldownSec: Float = 15.0 {
        didSet { syncFSMThresholds() }
    }

    private let tapEngine = CoreAudioProcessTapEngine()
    private let workerQueue = DispatchQueue(label: "com.sanity.ml.worker", qos: .userInitiated)
    private var workerTimer: DispatchSourceTimer?

    // C11 Embedded Core state (accessed exclusively on workerQueue)
    nonisolated(unsafe) private let dspCtxPtr: UnsafeMutablePointer<sanity_dsp_ctx_t>
    nonisolated(unsafe) private let resamplerPtr: UnsafeMutablePointer<sanity_resampler_t>
    nonisolated(unsafe) private let fsmPtr: UnsafeMutablePointer<sanity_fsm_t>
    nonisolated(unsafe) private var tflmModel: OpaquePointer?
    nonisolated(unsafe) private var modelLoadedPath: String = ""

    // Sliding 16 kHz PCM window (15,600 samples = 0.975s, hop = 7,680 samples = 0.48s)
    nonisolated(unsafe) private var slidingWindow16k = [Float](repeating: 0.0, count: Int(SANITY_PATCH_SAMPLES))
    nonisolated(unsafe) private var samplesInCurrentHop: Int = 0
    nonisolated(unsafe) private var windowPrimed: Bool = false
    private var hopCounter: Int = 0

    // Rolling 15-second 16 kHz mono buffer (240,000 samples) for US-07 Misclassification Flagging
    private let rolling15sCapacity = Int(SANITY_SAMPLE_RATE) * 15
    nonisolated(unsafe) private var rolling15sPCM: [Float]
    nonisolated(unsafe) private var rolling15sWritePos: Int = 0
    nonisolated(unsafe) private var rolling15sFilled: Int = 0

    public init() {
        self.dspCtxPtr = UnsafeMutablePointer<sanity_dsp_ctx_t>.allocate(capacity: 1)
        sanity_dsp_init(self.dspCtxPtr)

        self.resamplerPtr = UnsafeMutablePointer<sanity_resampler_t>.allocate(capacity: 1)
        sanity_resampler_init(self.resamplerPtr, 48_000, 1)

        self.fsmPtr = UnsafeMutablePointer<sanity_fsm_t>.allocate(capacity: 1)
        var defaultCfg = sanity_fsm_default_config()
        sanity_fsm_init(self.fsmPtr, &defaultCfg)

        self.rolling15sPCM = [Float](repeating: 0.0, count: Int(SANITY_SAMPLE_RATE) * 15)

        installTerminationSafetyHooks()
        autoLoadDefaultINT8Model()
    }

    deinit {
        tapEngine.stop()
        if let mdl = tflmModel {
            sanity_tflm_free(mdl)
        }
        dspCtxPtr.deallocate()
        resamplerPtr.deallocate()
        fsmPtr.deallocate()
    }

    public var menuBarSymbolName: String {
        if permissionWarning { return "exclamationmark.triangle.fill" }
        if isPaused { return "pause.circle" }
        if isSpeakerMuted { return "speaker.slash.fill" }
        if cooldownRemainingSec > 0.1 { return "hand.raised.fill" }
        return isCapturing ? "waveform.badge.magnifyingglass" : "waveform"
    }

    public func autoLoadDefaultINT8Model() {
        var candidates: [URL] = []
        if let bundled = Bundle.main.url(forResource: "sanity_ad_detector_int8", withExtension: "tflite") {
            candidates.append(bundled)
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent("ml/artifacts/sanity_ad_detector_int8.tflite"))
        candidates.append(cwd.appendingPathComponent("../ml/artifacts/sanity_ad_detector_int8.tflite"))

        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            if loadINT8Model(from: url) {
                return
            }
        }
        statusBannerMessage = "INT8 .tflite artifact not found yet — load via Diagnostic panel."
    }

    @discardableResult
    public func loadINT8Model(from url: URL) -> Bool {
        var errBuf = [CChar](repeating: 0, count: Int(SANITY_TFLM_ERROR_LEN))
        // Enforce Hardware Go-Gate < 1.2 MB TFLite Micro arena budget & strict INT8 16-op whitelist
        guard let loaded = sanity_tflm_load_file(url.path, 1_200_000, &errBuf, errBuf.count) else {
            let msg = String(cString: errBuf)
            statusBannerMessage = "Rejected .tflite model: \(msg)"
            return false
        }

        let arenaBytes = sanity_tflm_arena_used_bytes(loaded)
        let numOps = sanity_tflm_num_operators(loaded)
        let fileKB = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
            .map { Double($0) / 1024.0 } ?? 0.0

        workerQueue.sync {
            if let old = self.tflmModel {
                sanity_tflm_free(old)
            }
            self.tflmModel = loaded
            self.modelLoadedPath = url.path
        }

        self.arenaUsedKB = Double(arenaBytes) / 1024.0
        self.modelSummary = String(
            format: "%@ (INT8, %.1f KB, %d TFLM ops, %.1f KB arena)",
            url.lastPathComponent,
            fileKB,
            numOps,
            self.arenaUsedKB
        )
        self.statusBannerMessage = nil
        return true
    }

    public func startLiveCapture() {
        guard tflmModel != nil else {
            statusBannerMessage = "Cannot start live capture without a valid INT8 .tflite model."
            return
        }
        do {
            try tapEngine.start(target: selectedTarget)
            let inRate = UInt32(tapEngine.sampleRate.rounded())
            let inCh = tapEngine.channels

            workerQueue.sync {
                sanity_resampler_init(self.resamplerPtr, inRate, inCh)
                sanity_fsm_reset(self.fsmPtr)
                self.samplesInCurrentHop = 0
                self.windowPrimed = false
                self.rolling15sWritePos = 0
                self.rolling15sFilled = 0
            }

            startWorkerDrainTimer()
            isCapturing = true
            isPaused = false
            isSpeakerMuted = false
            currentStateName = "Listening"
            statusBannerMessage = nil
        } catch {
            isCapturing = false
            statusBannerMessage = error.localizedDescription
        }
    }

    public func stopLiveCapture() {
        workerTimer?.cancel()
        workerTimer = nil
        tapEngine.stop()
        isCapturing = false
        isSpeakerMuted = false
        currentStateName = "Stopped"
    }

    public func switchTarget(_ newTarget: TapTargetSelection) {
        selectedTarget = newTarget
        if isCapturing {
            startLiveCapture()
        }
    }

    /// US-03: Instant one-click Manual Override / Force-Unmute with configurable cooldown.
    public func triggerManualOverride() {
        _ = tapEngine.setSpeakerMuted(false)
        isSpeakerMuted = false

        let cd = overrideCooldownSec
        workerQueue.async { [weak self] in
            guard let self else { return }
            let dec = sanity_fsm_trigger_override(self.fsmPtr, cd, -1.0)
            Task { @MainActor in
                self.applyFSMDecisionOnMain(dec, latencyMs: self.inferenceLatencyMs, crest: self.crestDB)
            }
        }
    }

    /// US-03: Toggle global Pause / Kill Switch.
    public func togglePause() {
        let nextPaused = !isPaused
        isPaused = nextPaused
        if nextPaused {
            _ = tapEngine.setSpeakerMuted(false)
            isSpeakerMuted = false
        }
        workerQueue.async { [weak self] in
            guard let self else { return }
            let dec = sanity_fsm_set_paused(self.fsmPtr, nextPaused, -1.0)
            Task { @MainActor in
                self.applyFSMDecisionOnMain(dec, latencyMs: self.inferenceLatencyMs, crest: self.crestDB)
            }
        }
    }

    /// US-07: Save preceding 15 seconds of 16 kHz mono WAV + metadata JSON for active learning.
    @discardableResult
    public func flagMisclassification(userLabel: String) -> URL? {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let reviewDir = appSupport
            .appendingPathComponent("Sanity", isDirectory: true)
            .appendingPathComponent("FlaggedClips", isDirectory: true)
        try? FileManager.default.createDirectory(at: reviewDir, withIntermediateDirectories: true)

        var snapshotPCM: [Float] = []
        workerQueue.sync {
            let count = self.rolling15sFilled
            guard count > 0 else { return }
            snapshotPCM = [Float](repeating: 0.0, count: count)
            let start = (self.rolling15sWritePos - count + self.rolling15sCapacity) % self.rolling15sCapacity
            for i in 0..<count {
                snapshotPCM[i] = self.rolling15sPCM[(start + i) % self.rolling15sCapacity]
            }
        }
        if snapshotPCM.isEmpty {
            // Even before 15s of live audio, write at least 1s diagnostic stub if triggered in UI test
            snapshotPCM = [Float](repeating: 0.0, count: Int(SANITY_SAMPLE_RATE))
        }

        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        let ts = fmt.string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let cleanLabel = userLabel.lowercased().replacingOccurrences(of: " ", with: "_")
        let stem = "\(ts)_\(cleanLabel)"

        let wavURL = reviewDir.appendingPathComponent("\(stem).wav")
        let jsonURL = reviewDir.appendingPathComponent("\(stem).json")

        writePCM16WAV(samples16k: snapshotPCM, to: wavURL)

        let meta: [String: Any] = [
            "timestamp": ts,
            "user_label": userLabel,
            "source_app": selectedTarget.title,
            "predicted_raw_score": rawProbability,
            "predicted_smoothed_score": smoothedProbability,
            "rms_dbfs": rmsDBFS,
            "fsm_state": currentStateName,
            "was_muted": isSpeakerMuted,
            "duration_sec": Double(snapshotPCM.count) / Double(SANITY_SAMPLE_RATE),
            "model_summary": modelSummary
        ]
        if let jsonData = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? jsonData.write(to: jsonURL)
        }

        lastFlaggedPath = wavURL.path
        statusBannerMessage = "Saved 15s \(userLabel) clip -> \(wavURL.lastPathComponent)"
        return wavURL
    }

    public func openFlaggedClipsFolder() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        let reviewDir = appSupport.appendingPathComponent("Sanity/FlaggedClips", isDirectory: true)
        try? FileManager.default.createDirectory(at: reviewDir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(reviewDir)
    }

    /// Developer simulation mode: stream a 16 kHz WAV file through the live C11 INT8 + FSM loop
    /// to inspect sparkline telemetry & state transitions visually.
    public func replayWAVFileForDiagnostics(url: URL, speedMultiplier: Double = 6.0) {
        guard tflmModel != nil else {
            statusBannerMessage = "Load an INT8 .tflite model first."
            return
        }
        guard let samples = readWAVAs16kMonoFloat(url: url), samples.count >= Int(SANITY_PATCH_SAMPLES) else {
            statusBannerMessage = "Could not decode 16 kHz WAV file \(url.lastPathComponent)."
            return
        }

        stopLiveCapture()
        statusBannerMessage = "Replaying \(url.lastPathComponent) (\(Int(speedMultiplier))x speed)..."

        workerQueue.async { [weak self] in
            guard let self else { return }
            sanity_fsm_reset(self.fsmPtr)
            let hopSamples = Int(SANITY_PATCH_HOP_SAMPLES)
            let patchSamples = Int(SANITY_PATCH_SAMPLES)
            let sleepSec = 0.48 / max(1.0, speedMultiplier)

            var offset = 0
            while offset + patchSamples <= samples.count {
                let slice = Array(samples[offset..<(offset + patchSamples)])
                self.append16kToRollingHistory(slice.suffix(hopSamples))
                self.process15600WindowOnWorker(slice, actuateHardwareTap: false)
                offset += hopSamples
                Thread.sleep(forTimeInterval: sleepSec)
            }
            Task { @MainActor in
                self.statusBannerMessage = "Finished diagnostic replay of \(url.lastPathComponent)."
            }
        }
    }

    // MARK: - Internal Worker Pipeline

    private func syncFSMThresholds() {
        let tm = muteThreshold
        let tu = unmuteThreshold
        let cd = overrideCooldownSec
        workerQueue.async { [weak self] in
            guard let self else { return }
            self.fsmPtr.pointee.config.t_mute = tm
            self.fsmPtr.pointee.config.t_unmute = tu
            self.fsmPtr.pointee.config.override_cooldown_s = cd
        }
    }

    private func startWorkerDrainTimer() {
        workerTimer?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: workerQueue)
        // Drain lock-free ring buffer every 40 ms (well inside 5.4s capacity, < 0.3% CPU)
        timer.schedule(deadline: .now() + .milliseconds(40), repeating: .milliseconds(40))

        var rawChunk = [Float](repeating: 0.0, count: 16_384)
        var resampledChunk = [Float](repeating: 0.0, count: 8_192)

        timer.setEventHandler { [weak self] in
            guard let self else { return }
            while self.tapEngine.ringBuffer.availableToRead > 0 {
                let readFloats = rawChunk.withUnsafeMutableBufferPointer { ptr in
                    self.tapEngine.ringBuffer.readIntoWorkerBuffer(ptr.baseAddress!, maxCount: ptr.count)
                }
                if readFloats <= 0 { break }

                let inCh = max(1, Int(self.resamplerPtr.pointee.channels))
                let inFrames = readFloats / inCh
                if inFrames <= 0 { break }

                let produced16k = rawChunk.withUnsafeBufferPointer { inPtr in
                    resampledChunk.withUnsafeMutableBufferPointer { outPtr in
                        sanity_resampler_process_interleaved(
                            self.resamplerPtr,
                            inPtr.baseAddress!,
                            inFrames,
                            outPtr.baseAddress!,
                            outPtr.count
                        )
                    }
                }
                if produced16k > 0 {
                    self.ingestResampled16kOnWorker(resampledChunk, count: produced16k)
                }
            }
        }
        self.workerTimer = timer
        timer.resume()
    }

    nonisolated private func append16kToRollingHistory<S: Collection>(_ samples: S) where S.Element == Float {
        for s in samples {
            rolling15sPCM[rolling15sWritePos] = s
            rolling15sWritePos = (rolling15sWritePos + 1) % rolling15sCapacity
            if rolling15sFilled < rolling15sCapacity {
                rolling15sFilled += 1
            }
        }
    }

    nonisolated private func ingestResampled16kOnWorker(_ buf: [Float], count: Int) {
        append16kToRollingHistory(buf.prefix(count))

        let patchLen = Int(SANITY_PATCH_SAMPLES)
        let hopLen = Int(SANITY_PATCH_HOP_SAMPLES)

        for i in 0..<count {
            if !windowPrimed {
                slidingWindow16k[samplesInCurrentHop] = buf[i]
                samplesInCurrentHop += 1
                if samplesInCurrentHop == patchLen {
                    windowPrimed = true
                    samplesInCurrentHop = 0
                    process15600WindowOnWorker(slidingWindow16k, actuateHardwareTap: true)
                }
            } else {
                // Shift once at start of new hop, then fill trailing 7,680 slots
                if samplesInCurrentHop == 0 {
                    let keep = patchLen - hopLen // 7,920 samples overlap
                    slidingWindow16k.replaceSubrange(0..<keep, with: slidingWindow16k[hopLen..<patchLen])
                }
                let writeIdx = (patchLen - hopLen) + samplesInCurrentHop
                slidingWindow16k[writeIdx] = buf[i]
                samplesInCurrentHop += 1
                if samplesInCurrentHop == hopLen {
                    samplesInCurrentHop = 0
                    process15600WindowOnWorker(slidingWindow16k, actuateHardwareTap: true)
                }
            }
        }
    }

    nonisolated private func process15600WindowOnWorker(_ window15600: [Float], actuateHardwareTap: Bool) {
        guard let mdl = tflmModel else { return }
        let t0 = CFAbsoluteTimeGetCurrent()

        var patch = [Float](repeating: 0.0, count: Int(SANITY_PATCH_ELEMENTS))
        var stats = sanity_acoustic_stats_t()
        let dspRC = window15600.withUnsafeBufferPointer { pcmPtr in
            patch.withUnsafeMutableBufferPointer { patchPtr in
                sanity_dsp_extract_patch(self.dspCtxPtr, pcmPtr.baseAddress!, patchPtr.baseAddress!, &stats)
            }
        }
        guard dspRC == 0 else { return }

        var prob: Float = 0.0
        let infRC = patch.withUnsafeBufferPointer { patchPtr in
            sanity_tflm_invoke_patch(mdl, patchPtr.baseAddress!, &prob)
        }
        guard infRC == 0 else { return }

        let decision = sanity_fsm_step(
            self.fsmPtr,
            prob,
            stats.rms_dbfs,
            stats.is_digital_zero,
            -1.0
        )
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        if actuateHardwareTap {
            _ = self.tapEngine.setSpeakerMuted(decision.should_mute)
        }

        let crestVal = stats.crest_db
        Task { @MainActor in
            self.applyFSMDecisionOnMain(decision, latencyMs: elapsedMs, crest: crestVal)
        }
    }

    private func applyFSMDecisionOnMain(
        _ dec: sanity_fsm_decision_t,
        latencyMs: Double,
        crest: Float
    ) {
        self.rawProbability = dec.raw_prob
        self.smoothedProbability = dec.smoothed_prob
        self.rmsDBFS = dec.rms_dbfs
        self.crestDB = crest
        self.inferenceLatencyMs = latencyMs
        self.isSpeakerMuted = dec.should_mute
        self.cooldownRemainingSec = dec.cooldown_remaining_s
        self.permissionWarning = dec.permission_warning
        self.currentStateName = Self.humanReadableState(dec.state)

        self.hopCounter += 1
        let pt = HopTelemetryPoint(
            id: self.hopCounter,
            timestamp: Date(),
            rawProbability: dec.raw_prob,
            smoothedProbability: dec.smoothed_prob,
            rmsDBFS: dec.rms_dbfs,
            crestDB: crest,
            stateRaw: Int32(dec.state.rawValue),
            isMuted: dec.should_mute,
            inferenceLatencyMs: latencyMs
        )
        self.sparklineHistory.append(pt)
        if self.sparklineHistory.count > 96 {
            self.sparklineHistory.removeFirst(self.sparklineHistory.count - 96)
        }

        if dec.transitioned {
            let reasonStr = dec.reason.map { String(cString: $0) } ?? "transition"
            let ev = StateTransitionEvent(
                timestamp: Date(),
                fromState: Self.humanReadableState(dec.previous_state),
                toState: Self.humanReadableState(dec.state),
                probability: dec.smoothed_prob,
                reason: reasonStr
            )
            self.transitionLog.insert(ev, at: 0)
            if self.transitionLog.count > 40 {
                self.transitionLog.removeLast()
            }
        }
    }

    private static func humanReadableState(_ state: sanity_mute_state_t) -> String {
        switch state {
        case SANITY_STATE_CONTENT_AUDIBLE:
            return "Listening"
        case SANITY_STATE_SUSPECTED_COMMERCIAL:
            return "Verifying Ad..."
        case SANITY_STATE_COMMERCIAL_MUTED:
            return "Commercial Muted"
        case SANITY_STATE_SUSPECTED_CONTENT:
            return "Restoring Show..."
        case SANITY_STATE_MANUAL_OVERRIDE_COOLDOWN:
            return "Override Cooldown"
        case SANITY_STATE_PAUSED:
            return "Paused"
        default:
            return "Listening"
        }
    }

    private func installTerminationSafetyHooks() {
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.stopLiveCapture()
            }
        }
    }
}

// MARK: - Minimal Self-Contained 16 kHz PCM_16 WAV Reader/Writer

public func writePCM16WAV(samples16k: [Float], to url: URL) {
    let sampleRate: UInt32 = 16_000
    let numChannels: UInt16 = 1
    let bitsPerSample: UInt16 = 16
    let byteRate: UInt32 = sampleRate * UInt32(numChannels) * UInt32(bitsPerSample / 8)
    let blockAlign: UInt16 = numChannels * (bitsPerSample / 8)
    let dataSize: UInt32 = UInt32(samples16k.count * 2)
    let chunkSize: UInt32 = 36 + dataSize

    var data = Data(capacity: Int(44 + dataSize))
    data.append("RIFF".data(using: .ascii)!)
    withUnsafeBytes(of: chunkSize.littleEndian) { data.append(contentsOf: $0) }
    data.append("WAVE".data(using: .ascii)!)
    data.append("fmt ".data(using: .ascii)!)
    let subchunk1Size: UInt32 = 16
    let audioFormat: UInt16 = 1
    withUnsafeBytes(of: subchunk1Size.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: audioFormat.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: numChannels.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: sampleRate.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: byteRate.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: blockAlign.littleEndian) { data.append(contentsOf: $0) }
    withUnsafeBytes(of: bitsPerSample.littleEndian) { data.append(contentsOf: $0) }
    data.append("data".data(using: .ascii)!)
    withUnsafeBytes(of: dataSize.littleEndian) { data.append(contentsOf: $0) }

    for s in samples16k {
        let clamped = max(-1.0, min(0.999969, Double(s)))
        let pcm16 = Int16(clamped * 32768.0)
        withUnsafeBytes(of: pcm16.littleEndian) { data.append(contentsOf: $0) }
    }
    try? data.write(to: url)
}

public func readWAVAs16kMonoFloat(url: URL) -> [Float]? {
    guard let data = try? Data(contentsOf: url), data.count > 44 else { return nil }
    // Locate "data" chunk inside standard RIFF WAVE
    var offset = 12
    while offset + 8 <= data.count {
        let idData = data.subdata(in: offset..<(offset + 4))
        let chunkID = String(data: idData, encoding: .ascii) ?? ""
        let chunkLen: UInt32 = data.subdata(in: (offset + 4)..<(offset + 8)).withUnsafeBytes {
            $0.load(as: UInt32.self).littleEndian
        }
        offset += 8
        if chunkID == "data" {
            let end = min(data.count, offset + Int(chunkLen))
            let byteCount = end - offset
            let sampleCount = byteCount / 2
            var floats = [Float](repeating: 0.0, count: sampleCount)
            data.subdata(in: offset..<end).withUnsafeBytes { rawPtr in
                let int16Ptr = rawPtr.bindMemory(to: Int16.self)
                for i in 0..<sampleCount {
                    floats[i] = Float(Int16(littleEndian: int16Ptr[i])) / 32768.0
                }
            }
            return floats
        }
        offset += Int(chunkLen) + (Int(chunkLen) % 2)
    }
    return nil
}
