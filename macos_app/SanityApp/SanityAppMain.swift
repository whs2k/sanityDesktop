import AppKit
import SanityAudioTap
import SwiftUI

@main
struct SanityMacApp: App {
    @StateObject private var monitor = SanityLiveMonitor()
    @Environment(\.openWindow) private var openWindow

    init() {
        if CommandLine.arguments.contains("--verify-launch") {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
                print("SanityApp Demo Mode launch verified cleanly.")
                NSApplication.shared.terminate(nil)
            }
        }
    }

    private var menuBarLabelText: String {
        if monitor.permissionWarning { return "Permission Needed" }
        if monitor.isPaused { return "Paused" }
        if monitor.isSpeakerMuted { return "Commercial Muted" }
        if monitor.cooldownRemainingSec > 0.1 { return "Override" }
        return monitor.isCapturing ? "Listening" : "Sanity"
    }

    var body: some Scene {
        // Primary Demo Mode window opens automatically on launch (unless --menu-only is passed)
        Window("Sanity — Live ML Diagnostic Telemetry (Demo Mode)", id: "diagnostics") {
            DiagnosticWindowView(
                monitor: monitor,
                onOpenOnboarding: {
                    NSApp.activate(ignoringOtherApps: true)
                    openWindow(id: "onboarding")
                }
            )
            .frame(minWidth: 720, minHeight: 580)
            .onAppear {
                if !CommandLine.arguments.contains("--menu-only") &&
                   !CommandLine.arguments.contains("--verify-launch") {
                    NSApp.activate(ignoringOtherApps: true)
                }
            }
        }
        .defaultSize(width: 760, height: 610)

        MenuBarExtra {
            MenuBarPopoverView(
                monitor: monitor,
                onOpenDiagnostics: {
                    NSApp.activate(ignoringOtherApps: true)
                    openWindow(id: "diagnostics")
                },
                onOpenOnboarding: {
                    NSApp.activate(ignoringOtherApps: true)
                    openWindow(id: "onboarding")
                }
            )
        } label: {
            HStack(spacing: 5) {
                Image(systemName: monitor.menuBarSymbolName)
                Text(menuBarLabelText)
                    .font(.system(size: 11, weight: monitor.isSpeakerMuted ? .bold : .medium, design: .rounded))
            }
        }
        .menuBarExtraStyle(.window)

        Window("Welcome to Sanity — Zero-Driver Setup", id: "onboarding") {
            OnboardingView(monitor: monitor)
                .frame(width: 520, height: 440)
        }
        .windowResizability(.contentSize)
    }
}
