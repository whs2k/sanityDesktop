import CSanityCore
import Foundation
import SanityAudioTap

/// CLI tool for listing Core Audio processes, recording pre-mute 16 kHz WAV captures,
/// and running headless Swift + C11 INT8 `.tflite` verification on WAV streams.
@main
struct SanityAudioTapCLI {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.isEmpty || args.contains("--help") || args.contains("-h") {
            printUsage()
            return
        }

        if args.contains("--list-processes") {
            let procs = AudioProcessResolver.listAudioProcesses()
            print("Active Core Audio Process Objects (\(procs.count)):")
            for p in procs {
                let state = p.isRunningOutput ? "OUTPUT_ACTIVE" : "idle"
                print("  [ObjID \(p.objectID)] PID=\(p.pid) | \(state) | \(p.displayName) (\(p.bundleID))")
            }
            return
        }

        if let recIdx = args.firstIndex(of: "--record-wav"), recIdx + 1 < args.count {
            let outPath = args[recIdx + 1]
            var durationSec = 10.0
            if let dIdx = args.firstIndex(of: "--duration"), dIdx + 1 < args.count,
               let parsed = Double(args[dIdx + 1]) {
                durationSec = max(1.0, parsed)
            }
            recordLiveSystemAudio(to: URL(fileURLWithPath: outPath), durationSec: durationSec)
            return
        }

        if let wavIdx = args.firstIndex(of: "--selftest-wav"), wavIdx + 1 < args.count {
            let wavPath = args[wavIdx + 1]
            var modelPath = "ml/artifacts/sanity_ad_detector_int8.tflite"
            if let mIdx = args.firstIndex(of: "--model"), mIdx + 1 < args.count {
                modelPath = args[mIdx + 1]
            }
            let code = runSelfTest(wavURL: URL(fileURLWithPath: wavPath), modelPath: modelPath)
            exit(code)
        }

        printUsage()
    }

    private static func printUsage() {
        print("""
        SanityAudioTapCLI — Native macOS 14.2+ Core Audio Tap & Embedded INT8 Engine CLI
        Usage:
          SanityAudioTapCLI --list-processes
          SanityAudioTapCLI --record-wav <output.wav> [--duration <sec>]
          SanityAudioTapCLI --selftest-wav <16k_mono.wav> [--model <int8.tflite>]
        """)
    }

    private static func recordLiveSystemAudio(to outURL: URL, durationSec: Double) {
        let engine = CoreAudioProcessTapEngine()
        do {
            try engine.start(target: .safeSystemMix)
        } catch {
            fputs("ERROR starting Core Audio Process Tap: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
        defer { engine.stop() }

        var rs = sanity_resampler_t()
        sanity_resampler_init(&rs, UInt32(engine.sampleRate.rounded()), engine.channels)

        let targetSamples = Int(durationSec * Double(SANITY_SAMPLE_RATE))
        var captured: [Float] = []
        captured.reserveCapacity(targetSamples + 4096)

        var rawBuf = [Float](repeating: 0.0, count: 16_384)
        var outBuf = [Float](repeating: 0.0, count: 8_192)
        let deadline = Date().addingTimeInterval(durationSec + 0.5)

        while captured.count < targetSamples && Date() < deadline {
            let nRead = rawBuf.withUnsafeMutableBufferPointer { ptr in
                engine.ringBuffer.readIntoWorkerBuffer(ptr.baseAddress!, maxCount: ptr.count)
            }
            if nRead > 0 {
                let inFrames = nRead / max(1, Int(engine.channels))
                let produced = rawBuf.withUnsafeBufferPointer { inPtr in
                    outBuf.withUnsafeMutableBufferPointer { oPtr in
                        sanity_resampler_process_interleaved(
                            &rs, inPtr.baseAddress!, inFrames, oPtr.baseAddress!, oPtr.count
                        )
                    }
                }
                if produced > 0 {
                    captured.append(contentsOf: outBuf.prefix(produced))
                }
            } else {
                Thread.sleep(forTimeInterval: 0.02)
            }
        }

        if captured.count > targetSamples {
            captured = Array(captured.prefix(targetSamples))
        }
        writePCM16WAV(samples16k: captured, to: outURL)
        print("Saved \(captured.count) samples (16 kHz mono) -> \(outURL.path)")
    }

    private static func runSelfTest(wavURL: URL, modelPath: String) -> Int32 {
        guard let samples = readWAVAs16kMonoFloat(url: wavURL),
              samples.count >= Int(SANITY_PATCH_SAMPLES) else {
            fputs("ERROR: Failed loading 16 kHz WAV from \(wavURL.path)\n", stderr)
            return 1
        }

        var errBuf = [CChar](repeating: 0, count: Int(SANITY_TFLM_ERROR_LEN))
        guard let mdl = sanity_tflm_load_file(modelPath, 1_200_000, &errBuf, errBuf.count) else {
            fputs("ERROR loading INT8 model: \(String(cString: errBuf))\n", stderr)
            return 1
        }
        defer { sanity_tflm_free(mdl) }

        let dspPtr = UnsafeMutablePointer<sanity_dsp_ctx_t>.allocate(capacity: 1)
        defer { dspPtr.deallocate() }
        sanity_dsp_init(dspPtr)

        var fsm = sanity_fsm_t()
        var cfg = sanity_fsm_default_config()
        sanity_fsm_init(&fsm, &cfg)

        let patchLen = Int(SANITY_PATCH_SAMPLES)
        let hopLen = Int(SANITY_PATCH_HOP_SAMPLES)
        var patch = [Float](repeating: 0.0, count: Int(SANITY_PATCH_ELEMENTS))
        var stats = sanity_acoustic_stats_t()

        var offset = 0
        var hops = 0
        var mutedHops = 0
        while offset + patchLen <= samples.count {
            let slice = Array(samples[offset..<(offset + patchLen)])
            _ = slice.withUnsafeBufferPointer { pcmPtr in
                patch.withUnsafeMutableBufferPointer { pPtr in
                    sanity_dsp_extract_patch(dspPtr, pcmPtr.baseAddress!, pPtr.baseAddress!, &stats)
                }
            }
            var prob: Float = 0.0
            let rc = patch.withUnsafeBufferPointer { pPtr in
                sanity_tflm_invoke_patch(mdl, pPtr.baseAddress!, &prob)
            }
            if rc != 0 {
                fputs("ERROR: sanity_tflm_invoke_patch returned \(rc)\n", stderr)
                return 1
            }
            let dec = sanity_fsm_step(&fsm, prob, stats.rms_dbfs, stats.is_digital_zero, -1.0)
            if dec.should_mute { mutedHops += 1 }
            hops += 1
            offset += hopLen
        }

        let arenaKB = Double(sanity_tflm_arena_used_bytes(mdl)) / 1024.0
        print(String(
            format: "Swift+C11 INT8 SelfTest OK | hops=%d | muted_hops=%d | arena=%.1f KB",
            hops, mutedHops, arenaKB
        ))
        return 0
    }
}
