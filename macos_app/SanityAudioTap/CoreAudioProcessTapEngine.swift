import AudioToolbox
import CoreAudio
import Foundation

public enum CoreAudioTapError: LocalizedError {
    case targetProcessNotRunning(String)
    case createProcessTapFailed(OSStatus)
    case readTapFormatFailed(OSStatus)
    case createAggregateDeviceFailed(OSStatus)
    case createIOProcFailed(OSStatus)
    case startDeviceFailed(OSStatus)

    public var errorDescription: String? {
        switch self {
        case .targetProcessNotRunning(let app):
            return "No active audio process found for \(app). Start playback in \(app) first."
        case .createProcessTapFailed(let st):
            return "AudioHardwareCreateProcessTap failed (OSStatus \(st)). Check System Audio Recording permission."
        case .readTapFormatFailed(let st):
            return "Failed reading Core Audio tap stream format (OSStatus \(st))."
        case .createAggregateDeviceFailed(let st):
            return "AudioHardwareCreateAggregateDevice failed (OSStatus \(st))."
        case .createIOProcFailed(let st):
            return "AudioDeviceCreateIOProcID failed (OSStatus \(st))."
        case .startDeviceFailed(let st):
            return "AudioDeviceStart failed on process tap aggregate device (OSStatus \(st))."
        }
    }
}

/// Native macOS 14.2+ Core Audio Process Tap engine providing pre-mute float32 PCM capture
/// and dynamic downstream speaker muting (`CATapMuteBehavior`) with private-tap crash safety.
public final class CoreAudioProcessTapEngine: @unchecked Sendable {
    public let ringBuffer: LockFreeAudioRingBuffer
    public private(set) var sampleRate: Double = 48_000.0
    public private(set) var channels: UInt32 = 1
    public private(set) var isRunning: Bool = false
    public private(set) var isSpeakerMuted: Bool = false

    private var tapDescription: CATapDescription?
    private var tapObjectID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateDeviceID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?

    public init(ringBuffer: LockFreeAudioRingBuffer = LockFreeAudioRingBuffer()) {
        self.ringBuffer = ringBuffer
    }

    deinit {
        stop()
    }

    public func start(target: TapTargetSelection = .safeSystemMix) throws {
        stop()
        ringBuffer.reset()

        let (objectIDs, isExclusive) = AudioProcessResolver.resolveTapObjectIDs(for: target)
        if !isExclusive && objectIDs.isEmpty {
            throw CoreAudioTapError.targetProcessNotRunning(target.title)
        }

        let desc: CATapDescription
        if isExclusive {
            desc = CATapDescription(monoGlobalTapButExcludeProcesses: objectIDs)
        } else {
            desc = CATapDescription(monoMixdownOfProcesses: objectIDs)
        }
        let tapUUID = UUID()
        desc.name = "Sanity Commercial Detector Tap"
        desc.uuid = tapUUID
        desc.isPrivate = true         // US-10: Automatic coreaudiod teardown & unmute if process crashes
        desc.muteBehavior = .unmuted  // Start audible while listening

        var createdTapID = AudioObjectID(kAudioObjectUnknown)
        let tapStatus = AudioHardwareCreateProcessTap(desc, &createdTapID)
        guard tapStatus == noErr, createdTapID != AudioObjectID(kAudioObjectUnknown) else {
            throw CoreAudioTapError.createProcessTapFailed(tapStatus)
        }
        self.tapDescription = desc
        self.tapObjectID = createdTapID
        self.isSpeakerMuted = false

        // Query tap's native stream format (typically 48,000 Hz mono float32)
        var formatAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        var asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        let fmtStatus = AudioObjectGetPropertyData(
            createdTapID,
            &formatAddr,
            0,
            nil,
            &asbdSize,
            &asbd
        )
        if fmtStatus == noErr && asbd.mSampleRate > 0 {
            self.sampleRate = asbd.mSampleRate
            self.channels = max(1, asbd.mChannelsPerFrame)
        } else {
            self.sampleRate = 48_000.0
            self.channels = 1
        }

        // Bind private tap into a private Aggregate Device so we can attach a real-time IOProc
        let aggUID = "com.sanity.audiotap.agg.\(tapUUID.uuidString)"
        let aggConfig: [String: Any] = [
            kAudioAggregateDeviceNameKey as String: "Sanity Private Tap Device",
            kAudioAggregateDeviceUIDKey as String: aggUID,
            kAudioAggregateDeviceIsPrivateKey as String: true,
            kAudioAggregateDeviceTapAutoStartKey as String: true,
            kAudioAggregateDeviceTapListKey as String: [
                [
                    kAudioSubTapUIDKey as String: tapUUID.uuidString,
                    kAudioSubTapDriftCompensationKey as String: true
                ]
            ]
        ]

        var createdAggID = AudioObjectID(kAudioObjectUnknown)
        let aggStatus = AudioHardwareCreateAggregateDevice(aggConfig as CFDictionary, &createdAggID)
        guard aggStatus == noErr, createdAggID != AudioObjectID(kAudioObjectUnknown) else {
            AudioHardwareDestroyProcessTap(createdTapID)
            self.tapObjectID = AudioObjectID(kAudioObjectUnknown)
            self.tapDescription = nil
            throw CoreAudioTapError.createAggregateDeviceFailed(aggStatus)
        }
        self.aggregateDeviceID = createdAggID

        // Capture weak-free raw reference to lock-free ring buffer for zero-allocation IOProc
        let rb = self.ringBuffer
        var createdIOProc: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(
            &createdIOProc,
            createdAggID,
            nil
        ) { _, inInputData, _, _, _ in
            let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
            guard let firstBuf = abl.first,
                  let rawData = firstBuf.mData,
                  firstBuf.mDataByteSize > 0 else {
                return
            }
            let floatCount = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.stride
            let floatPtr = rawData.assumingMemoryBound(to: Float.self)
            _ = rb.writeFromRealtimeThread(floatPtr, count: floatCount)
        }

        guard ioStatus == noErr, let procID = createdIOProc else {
            AudioHardwareDestroyAggregateDevice(createdAggID)
            AudioHardwareDestroyProcessTap(createdTapID)
            self.aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
            self.tapObjectID = AudioObjectID(kAudioObjectUnknown)
            self.tapDescription = nil
            throw CoreAudioTapError.createIOProcFailed(ioStatus)
        }
        self.ioProcID = procID

        let startStatus = AudioDeviceStart(createdAggID, procID)
        guard startStatus == noErr else {
            AudioDeviceDestroyIOProcID(createdAggID, procID)
            AudioHardwareDestroyAggregateDevice(createdAggID)
            AudioHardwareDestroyProcessTap(createdTapID)
            self.ioProcID = nil
            self.aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
            self.tapObjectID = AudioObjectID(kAudioObjectUnknown)
            self.tapDescription = nil
            throw CoreAudioTapError.startDeviceFailed(startStatus)
        }

        self.isRunning = true
    }

    /// Dynamically toggle downstream speaker mute (`CATapMuted` vs `CATapUnmuted`) WITHOUT
    /// interrupting the pre-mute PCM stream delivered to our IOProc (US-01 & US-02).
    @discardableResult
    public func setSpeakerMuted(_ muted: Bool) -> Bool {
        guard tapObjectID != AudioObjectID(kAudioObjectUnknown),
              let desc = tapDescription else {
            isSpeakerMuted = false
            return false
        }
        if isSpeakerMuted == muted {
            return true
        }

        desc.muteBehavior = muted ? .muted : .unmuted
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyDescription,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var unmanagedDesc: Unmanaged<CATapDescription> = Unmanaged.passUnretained(desc)
        let propSize = UInt32(MemoryLayout<Unmanaged<CATapDescription>>.size)
        let status = AudioObjectSetPropertyData(
            tapObjectID,
            &addr,
            0,
            nil,
            propSize,
            &unmanagedDesc
        )
        if status == noErr {
            isSpeakerMuted = muted
            return true
        }
        return false
    }

    /// Cleanly restore audio playback and tear down private aggregate device & tap.
    public func stop() {
        if isSpeakerMuted {
            _ = setSpeakerMuted(false)
        }
        if aggregateDeviceID != AudioObjectID(kAudioObjectUnknown) {
            if let procID = ioProcID {
                AudioDeviceStop(aggregateDeviceID, procID)
                AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
                ioProcID = nil
            }
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapObjectID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tapObjectID)
            tapObjectID = AudioObjectID(kAudioObjectUnknown)
        }
        tapDescription = nil
        isRunning = false
        isSpeakerMuted = false
    }
}
