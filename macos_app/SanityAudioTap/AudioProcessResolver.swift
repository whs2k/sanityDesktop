import AppKit
import CoreAudio
import Darwin
import Foundation

/// Represents a Core Audio client process capable of emitting playback audio.
public struct AudioProcessInfo: Identifiable, Hashable, Sendable {
    public let objectID: AudioObjectID
    public let pid: pid_t
    public let bundleID: String
    public let displayName: String
    public let isRunningOutput: Bool

    public var id: AudioObjectID { objectID }
}

/// Target selection mode for Sanity's Core Audio Process Tap (US-08).
public enum TapTargetSelection: Equatable, Hashable, Sendable {
    /// Tap all system playback audio EXCEPT Sanity itself and active conferencing/VOIP apps.
    case safeSystemMix
    /// Tap a specific browser or streaming application family (including child audio/GPU helpers).
    case applicationFamily(name: String, bundlePrefixes: [String])

    public var title: String {
        switch self {
        case .safeSystemMix:
            return "System Audio (Safe — Excl. Calls)"
        case .applicationFamily(let name, _):
            return name
        }
    }

    public static let presets: [TapTargetSelection] = [
        .safeSystemMix,
        .applicationFamily(
            name: "Google Chrome",
            bundlePrefixes: ["com.google.Chrome"]
        ),
        .applicationFamily(
            name: "Safari",
            bundlePrefixes: ["com.apple.Safari", "com.apple.WebKit"]
        ),
        .applicationFamily(
            name: "Firefox",
            bundlePrefixes: ["org.mozilla.firefox", "org.mozilla.plugincontainer"]
        ),
        .applicationFamily(
            name: "Arc Browser",
            bundlePrefixes: ["company.thebrowser.Browser"]
        ),
        .applicationFamily(
            name: "Brave Browser",
            bundlePrefixes: ["com.brave.Browser"]
        ),
        .applicationFamily(
            name: "Apple TV",
            bundlePrefixes: ["com.apple.TV"]
        )
    ]
}

/// Resolves Core Audio Process Objects, including browser helper subprocesses (Chrome Helper,
/// WebKit GPU Process, Firefox plugin-container) and conferencing exclusion lists (Section 4.2 & 7).
public enum AudioProcessResolver {
    /// Conferencing/communication bundle prefixes excluded in Safe System Mix mode so meetings never mute.
    public static let conferencingBundlePrefixes: [String] = [
        "us.zoom.xos",
        "com.microsoft.teams",
        "com.apple.FaceTime",
        "com.hnc.Discord",
        "com.tinyspeck.slackmacgap",
        "com.cisco.webex",
        "com.skype.skype"
    ]

    /// Enumerate all Core Audio registered process objects on the host.
    public static func listAudioProcesses() -> [AudioProcessInfo] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )

        var dataSize: UInt32 = 0
        let sizeStatus = AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &dataSize
        )
        guard sizeStatus == noErr, dataSize > 0 else { return [] }

        let count = Int(dataSize) / MemoryLayout<AudioObjectID>.stride
        var objectIDs = [AudioObjectID](repeating: 0, count: count)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &dataSize,
            &objectIDs
        )
        guard status == noErr else { return [] }

        let runningAppsByPID: [pid_t: NSRunningApplication] = Dictionary(
            uniqueKeysWithValues: NSWorkspace.shared.runningApplications.map { ($0.processIdentifier, $0) }
        )
        let parentMap = buildBSDProcessParentMap()

        var results: [AudioProcessInfo] = []
        for objID in objectIDs where objID != 0 {
            let pid = readPID(for: objID) ?? -1
            let rawBundle = readBundleID(for: objID) ?? ""
            let isOut = readUInt32(for: objID, selector: kAudioProcessPropertyIsRunningOutput) == 1

            // Resolve friendly name or root parent browser bundle if helper has empty bundleID
            var effectiveBundle = rawBundle
            var name = runningAppsByPID[pid]?.localizedName ?? ""

            if effectiveBundle.isEmpty || name.isEmpty {
                var cursor = pid
                var hops = 0
                while cursor > 1 && hops < 6 {
                    if let app = runningAppsByPID[cursor] {
                        if effectiveBundle.isEmpty, let b = app.bundleIdentifier {
                            effectiveBundle = b
                        }
                        if name.isEmpty, let n = app.localizedName {
                            name = n
                        }
                    }
                    guard let ppid = parentMap[cursor], ppid != cursor else { break }
                    cursor = ppid
                    hops += 1
                }
            }
            if name.isEmpty {
                name = effectiveBundle.isEmpty ? "PID \(pid)" : effectiveBundle
            }

            results.append(
                AudioProcessInfo(
                    objectID: objID,
                    pid: pid,
                    bundleID: effectiveBundle,
                    displayName: name,
                    isRunningOutput: isOut
                )
            )
        }
        return results
    }

    /// Resolve the Core Audio `AudioObjectID` list for a given target selection.
    /// Returns `(includeOrExcludeIDs, isExclusiveGlobalTap)`.
    public static func resolveTapObjectIDs(for target: TapTargetSelection) -> ([AudioObjectID], Bool) {
        let allProcs = listAudioProcesses()
        let myPID = ProcessInfo.processInfo.processIdentifier
        let parentMap = buildBSDProcessParentMap()

        switch target {
        case .safeSystemMix:
            var excluded: Set<AudioObjectID> = []
            for p in allProcs {
                if p.pid == myPID {
                    excluded.insert(p.objectID)
                    continue
                }
                if conferencingBundlePrefixes.contains(where: { p.bundleID.hasPrefix($0) }) {
                    excluded.insert(p.objectID)
                }
            }
            return (excluded.sorted(), true)

        case .applicationFamily(_, let prefixes):
            // Find root PIDs of matching UI applications so child audio/GPU helpers are captured too
            let rootPIDs: Set<pid_t> = Set(
                NSWorkspace.shared.runningApplications.compactMap { app in
                    guard let bid = app.bundleIdentifier else { return nil }
                    return prefixes.contains(where: { bid.hasPrefix($0) }) ? app.processIdentifier : nil
                }
            )

            var included: Set<AudioObjectID> = []
            for p in allProcs where p.pid != myPID {
                if prefixes.contains(where: { p.bundleID.hasPrefix($0) }) {
                    included.insert(p.objectID)
                    continue
                }
                // Walk BSD parent chain to catch Chrome/Firefox/WebKit helper subprocesses
                var cursor = p.pid
                var depth = 0
                while cursor > 1 && depth < 6 {
                    if rootPIDs.contains(cursor) {
                        included.insert(p.objectID)
                        break
                    }
                    guard let ppid = parentMap[cursor], ppid != cursor else { break }
                    cursor = ppid
                    depth += 1
                }
            }
            return (included.sorted(), false)
        }
    }

    private static func readPID(for objectID: AudioObjectID) -> pid_t? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyPID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var pid: pid_t = 0
        var size = UInt32(MemoryLayout<pid_t>.size)
        let st = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &pid)
        return st == noErr ? pid : nil
    }

    private static func readBundleID(for objectID: AudioObjectID) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyBundleID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let st = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &cfStr)
        guard st == noErr, let val = cfStr?.takeRetainedValue() else { return nil }
        return val as String
    }

    private static func readUInt32(
        for objectID: AudioObjectID,
        selector: AudioObjectPropertySelector
    ) -> UInt32 {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var out: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        let st = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &out)
        return st == noErr ? out : 0
    }

    private static func buildBSDProcessParentMap() -> [pid_t: pid_t] {
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_ALL, 0]
        var size: Int = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > 0 else { return [:] }

        let count = size / MemoryLayout<kinfo_proc>.stride
        var procs = [kinfo_proc](repeating: kinfo_proc(), count: count)
        guard sysctl(&mib, 3, &procs, &size, nil, 0) == 0 else { return [:] }

        let actual = size / MemoryLayout<kinfo_proc>.stride
        var map: [pid_t: pid_t] = [:]
        map.reserveCapacity(actual)
        for i in 0..<actual {
            let pid = procs[i].kp_proc.p_pid
            let ppid = procs[i].kp_eproc.e_ppid
            if pid > 0 {
                map[pid] = ppid
            }
        }
        return map
    }
}
