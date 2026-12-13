import AppKit
import SanityAudioTap
import SwiftUI

struct MenuBarPopoverView: View {
    @ObservedObject var monitor: SanityLiveMonitor
    let onOpenDiagnostics: () -> Void
    let onOpenOnboarding: () -> Void

    private var stateAccentColor: Color {
        if monitor.permissionWarning { return .orange }
        if monitor.isPaused { return .secondary }
        if monitor.isSpeakerMuted { return .red }
        if monitor.cooldownRemainingSec > 0.1 { return .yellow }
        return monitor.isCapturing ? .green : .secondary
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Header & Live State Pill
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Sanity")
                        .font(.system(size: 15, weight: .bold, design: .rounded))
                    Text("On-Device INT8 Commercial Muter")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                HStack(spacing: 6) {
                    Circle()
                        .fill(stateAccentColor)
                        .frame(width: 8, height: 8)
                    Text(statusBadgeText)
                        .font(.system(size: 11, weight: .semibold, design: .rounded))
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(stateAccentColor.opacity(0.14), in: Capsule())
            }

            // Permission Diagnostic Alert (Section 7 Mitigation)
            if monitor.permissionWarning {
                VStack(alignment: .leading, spacing: 6) {
                    Label("Silent Audio Stream Detected", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption.bold())
                        .foregroundStyle(.orange)
                    Text("macOS may be blocking System Audio capture. Grant 'System Audio Recording Only' permission to Sanity.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Button("Open Permission Guide...") {
                        onOpenOnboarding()
                    }
                    .controlSize(.small)
                }
                .padding(8)
                .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
            }

            if let banner = monitor.statusBannerMessage {
                Text(banner)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }

            Divider()

            // Live Commercial Confidence & Loudness Meter
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Commercial Confidence")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(String(format: "%.0f%%  (%.1f dBFS)", monitor.smoothedProbability * 100, monitor.rmsDBFS))
                        .font(.system(.caption, design: .monospaced).bold())
                }
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(Color.primary.opacity(0.08))
                        Capsule()
                            .fill(monitor.smoothedProbability >= monitor.muteThreshold ? Color.red : Color.accentColor)
                            .frame(width: max(4, geo.size.width * CGFloat(min(1.0, max(0.0, monitor.smoothedProbability)))))
                        // Mute threshold marker
                        Rectangle()
                            .fill(Color.red.opacity(0.75))
                            .frame(width: 2)
                            .offset(x: geo.size.width * CGFloat(monitor.muteThreshold))
                    }
                }
                .frame(height: 8)
            }

            // Start / Override / Pause Controls (US-01, US-02, US-03)
            HStack(spacing: 8) {
                if !monitor.isCapturing {
                    Button {
                        monitor.startLiveCapture()
                    } label: {
                        Label("Start Listening", systemImage: "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button {
                        monitor.triggerManualOverride()
                    } label: {
                        Label("Force Unmute (15s)", systemImage: "speaker.wave.2.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(monitor.isSpeakerMuted ? .red : .accentColor)
                    .keyboardShortcut("u", modifiers: [.command, .shift])

                    Button {
                        monitor.togglePause()
                    } label: {
                        Image(systemName: monitor.isPaused ? "play.fill" : "pause.fill")
                    }
                    .help(monitor.isPaused ? "Resume Sanity" : "Pause Sanity")
                    .keyboardShortcut("p", modifiers: [.command, .shift])

                    Button {
                        monitor.stopLiveCapture()
                    } label: {
                        Image(systemName: "stop.fill")
                    }
                    .help("Stop Audio Tap")
                }
            }

            // Target Process Picker (US-08)
            VStack(alignment: .leading, spacing: 4) {
                Text("Target Audio Source")
                    .font(.caption2)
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
                .controlSize(.small)
            }

            Divider()

            // Active Learning One-Click Misclassification Flagging (US-07)
            VStack(alignment: .leading, spacing: 6) {
                Text("Active Learning — Save Last 15s Clip")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                HStack(spacing: 8) {
                    Button {
                        monitor.flagMisclassification(userLabel: "false_mute")
                    } label: {
                        Label("False Mute", systemImage: "flag.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.small)
                    .keyboardShortcut("f", modifiers: [.command, .shift])

                    Button {
                        monitor.flagMisclassification(userLabel: "missed_commercial")
                    } label: {
                        Label("Missed Ad", systemImage: "megaphone.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .controlSize(.small)
                    .keyboardShortcut("m", modifiers: [.command, .shift])
                }
            }

            Divider()

            // Footer Navigation
            HStack {
                Button("Diagnostic Telemetry...") {
                    onOpenDiagnostics()
                }
                .buttonStyle(.plain)
                .font(.caption)
                .foregroundStyle(Color.accentColor)

                Spacer()

                Button("Setup") {
                    onOpenOnboarding()
                }
                .buttonStyle(.plain)
                .font(.caption)
                .foregroundStyle(.secondary)

                Text("•")
                    .foregroundStyle(.tertiary)

                Button("Quit") {
                    monitor.stopLiveCapture()
                    NSApplication.shared.terminate(nil)
                }
                .buttonStyle(.plain)
                .font(.caption)
                .foregroundStyle(.secondary)
                .keyboardShortcut("q", modifiers: [.command])
            }
        }
        .padding(14)
        .frame(width: 330)
    }

    private var statusBadgeText: String {
        if monitor.cooldownRemainingSec > 0.1 {
            return String(format: "Override (%.0fs)", monitor.cooldownRemainingSec)
        }
        return monitor.currentStateName
    }
}
