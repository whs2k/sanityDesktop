// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "SanityMacOS",
    platforms: [
        .macOS("14.2")
    ],
    products: [
        .library(name: "SanityAudioTap", targets: ["SanityAudioTap"]),
        .executable(name: "SanityApp", targets: ["SanityApp"]),
        .executable(name: "SanityAudioTapCLI", targets: ["SanityAudioTapCLI"])
    ],
    targets: [
        .target(
            name: "CSanityCore",
            path: "CSanityCore",
            publicHeadersPath: "include",
            cSettings: [
                .unsafeFlags(["-O3"])
            ]
        ),
        .target(
            name: "SanityAudioTap",
            dependencies: ["CSanityCore"],
            path: "SanityAudioTap",
            linkerSettings: [
                .linkedFramework("CoreAudio"),
                .linkedFramework("AudioToolbox"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("AppKit")
            ]
        ),
        .executableTarget(
            name: "SanityApp",
            dependencies: ["SanityAudioTap", "CSanityCore"],
            path: "SanityApp",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("CoreAudio")
            ]
        ),
        .executableTarget(
            name: "SanityAudioTapCLI",
            dependencies: ["SanityAudioTap", "CSanityCore"],
            path: "SanityAudioTapCLI"
        )
    ]
)
