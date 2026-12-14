import AppKit
import SanityAudioTap
import SwiftUI
import UniformTypeIdentifiers

/// US-06: Live Diagnostic Telemetry View (Demo Mode default window) showing 1-click live capture
/// & override controls, explicit macOS "System Audio Recording Only" permission guidance, real-time
/// commercial probability sparkline, loudness (dBFS / crest), inference latency, and state log.
struct DiagnosticWindowView: View {
    @ObservedObject var monitor: SanityLiveMonitor
    var onOpenOnboarding: (() -> Void)? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Demo Mode Live Action Bar (1-click Start, Force-Unmute Override, Pause, Target Picker)
            HStack(spacing: 10) {
                if !monitor.isCapturing {
                    Button {
                        monitor.startLiveCapture()
                    } label: {
                        Label("Start Live Listening", systemImage: "play.fill")
                            .font(.subheadline.bold())
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                } else {
                    Button {
                        monitor.triggerManualOverride()
                    } label: {
                        Label("Force Unmute (15s)", systemImage: "speaker.wave.2.fill")
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(monitor.isSpeakerMuted ? .red : .accentColor)

                    Button {
                        monitor.togglePause()
                    } label: {
                        Label(
                            monitor.isPaused ? "Resume" : "Pause",
                            systemImage: monitor.isPaused ? "play.fill" : "pause.fill"
                        )
                    }

                    Button {
                        monitor.stopLiveCapture()
                    } label: {
                        Label("Stop Tap", systemImage: "stop.fill")
                    }
                }

                Spacer()

                HStack(spacing: 6) {
                    Text("Source:")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("Target", selection: Binding(
                        get: { monitor.selectedTarget },
                        set: { monitor.switchTarget($0) }
                    )) {
                        ForEach(TapTargetSelection.presets, id: \.self) { preset in
                            Text(preset.title).tag(preset)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 215)
                }
            }

            // Explicit macOS 14.2+ "System Audio Recording Only" Permission Banner
            if monitor.permissionWarning {
                HStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                        .font(.title3)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("macOS System Audio Permission Required")
                            .font(.caption.bold())
                            .foregroundStyle(.orange)
                        Text("Sustained silent PCM buffers detected. Enable Sanity under System Settings → Privacy & Security → Screen & System Audio Recording → System Audio Recording Only, then click Stop Tap and Start Live Listening.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Open Privacy Settings...") {
                        openAudioPrivacySettings()
                    }
                    .controlSize(.small)
                }
                .padding(10)
                .background(Color.orange.opacity(0.13), in: RoundedRectangle(cornerRadius: 8))
            } else if !monitor.isCapturing {
                HStack(spacing: 10) {
                    Image(systemName: "checkmark.shield.fill")
                        .foregroundStyle(Color.accentColor)
                    Text("Demo Mode Ready: Click 'Start Live Listening' above (grant macOS 'System Audio Recording Only' if prompted), then play YouTube or any ad-supported stream.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Permission Guide") {
                        if let onOpenOnboarding {
                            onOpenOnboarding()
                        } else {
                            openAudioPrivacySettings()
                        }
                    }
                    .controlSize(.small)
                }
                .padding(9)
                .background(Color.accentColor.opacity(0.09), in: RoundedRectangle(cornerRadius: 8))
            }

            // Top Telemetry Metric Cards
            HStack(spacing: 12) {
                metricCard(
                    title: "FSM State",
                    value: monitor.isPaused ? "Paused" : (monitor.isSpeakerMuted ? "Commercial Muted" : (monitor.isCapturing ? "Listening" : "Idle")),
                    subtitle: monitor.isSpeakerMuted ? "Speaker Silenced (Pre-Mute Active)" : monitor.currentStateName,
                    tint: monitor.isPaused ? .secondary : (monitor.isSpeakerMuted ? .red : .green)
                )
                metricCard(
                    title: "Ad Probability",
                    value: String(format: "%.1f%%", monitor.smoothedProbability * 100.0),
                    subtitle: String(format: "Raw hop: %.1f%%", monitor.rawProbability * 100.0),
                    tint: monitor.smoothedProbability >= monitor.muteThreshold ? .red : .accentColor
                )
                metricCard(
                    title: "Loudness & Crest",
                    value: String(format: "%.1f dBFS", monitor.rmsDBFS),
                    subtitle: String(format: "Crest factor: %.1f dB", monitor.crestDB),
                    tint: .blue
                )
                metricCard(
                    title: "INT8 Hop Latency",
                    value: String(format: "%.2f ms", monitor.inferenceLatencyMs),
                    subtitle: String(format: "TFLM Arena: %.1f KB", monitor.arenaUsedKB),
                    tint: .purple
                )
            }

            // Live Probability Sparkline Canvas (~46 seconds rolling history @ 0.48s/hop)
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Real-Time Commercial Probability Sparkline (0.48s Hop)")
                        .font(.headline)
                    Spacer()
                    Text(monitor.modelSummary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Canvas { context, size in
                    let w = size.width
                    let h = size.height

                    let pts = monitor.sparklineHistory
                    let maxPts = 96
                    let stepX = w / CGFloat(max(1, maxPts - 1))

                    if pts.count > 1 {
                        for i in 0..<pts.count where pts[i].isMuted {
                            let x = CGFloat(i) * stepX
                            let rect = CGRect(x: x, y: 0, width: stepX + 1, height: h)
                            context.fill(Path(rect), with: .color(Color.red.opacity(0.12)))
                        }
                    }

                    let yMute = h * CGFloat(1.0 - monitor.muteThreshold)
                    let yUnmute = h * CGFloat(1.0 - monitor.unmuteThreshold)

                    var mutePath = Path()
                    mutePath.move(to: CGPoint(x: 0, y: yMute))
                    mutePath.addLine(to: CGPoint(x: w, y: yMute))
                    context.stroke(
                        mutePath,
                        with: .color(.red.opacity(0.65)),
                        style: StrokeStyle(lineWidth: 1, dash: [5, 4])
                    )

                    var unmutePath = Path()
                    unmutePath.move(to: CGPoint(x: 0, y: yUnmute))
                    unmutePath.addLine(to: CGPoint(x: w, y: yUnmute))
                    context.stroke(
                        unmutePath,
                        with: .color(.green.opacity(0.65)),
                        style: StrokeStyle(lineWidth: 1, dash: [5, 4])
                    )

                    guard pts.count >= 2 else { return }
                    var line = Path()
                    for (idx, pt) in pts.enumerated() {
                        let x = CGFloat(idx) * stepX
                        let y = h * CGFloat(1.0 - min(1.0, max(0.0, pt.smoothedProbability)))
                        if idx == 0 {
                            line.move(to: CGPoint(x: x, y: y))
                        } else {
                            line.addLine(to: CGPoint(x: x, y: y))
                        }
                    }
                    context.stroke(line, with: .color(.accentColor), lineWidth: 2.2)
                }
                .frame(height: 165)
                .background(Color(NSColor.controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
                .overlay(
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(Color.primary.opacity(0.1), lineWidth: 1)
                )
            }

            // Threshold Tuning & Developer Model/Stream Actions
            HStack(alignment: .top, spacing: 20) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Hysteresis Thresholds")
                        .font(.subheadline.bold())

                    HStack {
                        Text(String(format: "Mute Onset (%.2f)", monitor.muteThreshold))
                            .font(.caption.monospacedDigit())
                            .frame(width: 130, alignment: .leading)
                        Slider(value: $monitor.muteThreshold, in: 0.50...0.95)
                    }
                    HStack {
                        Text(String(format: "Unmute Return (%.2f)", monitor.unmuteThreshold))
                            .font(.caption.monospacedDigit())
                            .frame(width: 130, alignment: .leading)
                        Slider(value: $monitor.unmuteThreshold, in: 0.05...0.55)
                    }
                    HStack {
                        Text(String(format: "Override Hold (%.0fs)", monitor.overrideCooldownSec))
                            .font(.caption.monospacedDigit())
                            .frame(width: 130, alignment: .leading)
                        Slider(value: $monitor.overrideCooldownSec, in: 5.0...60.0, step: 5.0)
                    }

                    HStack(spacing: 8) {
                        Button("Load INT8 .tflite...") {
                            pickTFLiteModel()
                        }
                        Button("Replay Test Stream WAV...") {
                            pickReplayWAV()
                        }
                        Button("Open Flagged Clips") {
                            monitor.openFlaggedClipsFolder()
                        }
                    }
                    .controlSize(.small)
                }
                .frame(width: 320)

                // State Transition Event Log
                VStack(alignment: .leading, spacing: 6) {
                    Text("State-Machine Transition Log")
                        .font(.subheadline.bold())
                    List(monitor.transitionLog) { ev in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text("\(ev.fromState) → \(ev.toState)")
                                    .font(.caption.bold())
                                Spacer()
                                Text(ev.timestamp, style: .time)
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            Text(String(format: "p=%.2f • %@", ev.probability, ev.reason))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                    .listStyle(.bordered)
                }
            }
        }
        .padding(18)
    }

    private func openAudioPrivacySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture") {
            NSWorkspace.shared.open(url)
        }
    }

    private func metricCard(title: String, value: String, subtitle: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 18, weight: .bold, design: .rounded))
                .foregroundStyle(tint)
            Text(subtitle)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color(NSColor.controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(tint.opacity(0.25), lineWidth: 1)
        )
    }

    private func pickTFLiteModel() {
        let panel = NSOpenPanel()
        panel.title = "Select Full-Integer INT8 .tflite Model"
        panel.allowedContentTypes = [UTType(filenameExtension: "tflite") ?? .data]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            _ = monitor.loadINT8Model(from: url)
        }
    }

    private func pickReplayWAV() {
        let panel = NSOpenPanel()
        panel.title = "Select 16 kHz Mono Transition Stream WAV"
        panel.allowedContentTypes = [.wav]
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            monitor.replayWAVFileForDiagnostics(url: url)
        }
    }
}
