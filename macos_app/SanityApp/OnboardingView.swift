import AppKit
import SanityAudioTap
import SwiftUI

/// US-09: Zero-Driver Guided Onboarding for macOS 14.2+ "System Audio Recording Only" Permission.
struct OnboardingView: View {
    @ObservedObject var monitor: SanityLiveMonitor

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 12) {
                Image(systemName: "waveform.badge.magnifyingglass")
                    .font(.system(size: 34))
                    .foregroundStyle(Color.accentColor)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Welcome to Sanity")
                        .font(.title2.bold())
                    Text("Zero virtual audio drivers • 100% on-device INT8 inference • Crash-safe audio")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 14) {
                stepRow(
                    number: "1",
                    title: "Click 'Start Listening' to Trigger the Native macOS Prompt",
                    detail: "Sanity uses Apple's macOS 14.2+ Core Audio Process Taps API — no BlackHole driver, no kext, and no Screen Recording monthly prompts."
                )
                stepRow(
                    number: "2",
                    title: "Allow 'System Audio Recording Only'",
                    detail: "When macOS asks to allow Sanity to record system audio, click Allow (or enable Sanity under System Settings → Privacy & Security → Screen & System Audio Recording → System Audio Recording Only)."
                )
                stepRow(
                    number: "3",
                    title: "Play Any Stream — Ads Mute Automatically",
                    detail: "Sanity continues listening pre-mute while your speakers are silenced during commercials, restoring audio within ~1 second when your show returns."
                )
            }

            Spacer()

            HStack {
                Button("Open System Audio Privacy Settings") {
                    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture") {
                        NSWorkspace.shared.open(url)
                    }
                }

                Spacer()

                Button(monitor.isCapturing ? "Listening Active ✓" : "Start Listening Now") {
                    if !monitor.isCapturing {
                        monitor.startLiveCapture()
                    }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(24)
    }

    private func stepRow(number: String, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Text(number)
                .font(.system(size: 13, weight: .bold, design: .rounded))
                .foregroundStyle(.white)
                .frame(width: 24, height: 24)
                .background(Color.accentColor, in: Circle())
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.subheadline.bold())
                Text(detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
