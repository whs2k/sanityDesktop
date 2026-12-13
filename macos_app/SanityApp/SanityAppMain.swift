import AppKit
import SanityAudioTap
import SwiftUI

@main
struct SanityMacApp: App {
    @StateObject private var monitor = SanityLiveMonitor()
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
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
            HStack(spacing: 4) {
                Image(systemName: monitor.menuBarSymbolName)
                if monitor.isSpeakerMuted {
                    Text("AD")
                        .font(.system(size: 10, weight: .bold, design: .rounded))
                }
            }
        }
        .menuBarExtraStyle(.window)

        Window("Sanity — Live ML Diagnostic Telemetry", id: "diagnostics") {
            DiagnosticWindowView(monitor: monitor)
                .frame(minWidth: 680, minHeight: 520)
        }
        .defaultSize(width: 720, height: 560)

        Window("Welcome to Sanity — Zero-Driver Setup", id: "onboarding") {
            OnboardingView(monitor: monitor)
                .frame(width: 520, height: 440)
        }
        .windowResizability(.contentSize)
    }
}
