import Foundation
import Darwin

/// Lock-free Single-Producer Single-Consumer (SPSC) float32 ring buffer for Core Audio IOProc.
/// Pre-allocates raw memory at init; `writeFromRealtimeThread` performs zero heap allocations,
/// zero locks, and zero ARC traffic.
public final class LockFreeAudioRingBuffer: @unchecked Sendable {
    private let capacity: Int
    private let mask: Int
    private let storage: UnsafeMutablePointer<Float>
    private let writeIndexPtr: UnsafeMutablePointer<Int64>
    private let readIndexPtr: UnsafeMutablePointer<Int64>

    public init(powerOfTwoExponent: Int = 19) {
        // 2^19 = 524,288 floats (~5.4s @ 48 kHz stereo)
        let cap = 1 << max(12, min(22, powerOfTwoExponent))
        self.capacity = cap
        self.mask = cap - 1
        self.storage = UnsafeMutablePointer<Float>.allocate(capacity: cap)
        self.storage.initialize(repeating: 0.0, count: cap)

        self.writeIndexPtr = UnsafeMutablePointer<Int64>.allocate(capacity: 1)
        self.writeIndexPtr.initialize(to: 0)
        self.readIndexPtr = UnsafeMutablePointer<Int64>.allocate(capacity: 1)
        self.readIndexPtr.initialize(to: 0)
    }

    deinit {
        storage.deallocate()
        writeIndexPtr.deallocate()
        readIndexPtr.deallocate()
    }

    public func reset() {
        OSAtomicCompareAndSwap64Barrier(writeIndexPtr.pointee, 0, writeIndexPtr)
        OSAtomicCompareAndSwap64Barrier(readIndexPtr.pointee, 0, readIndexPtr)
    }

    /// Real-time Core Audio IOProc safe: writes up to `count` float32 samples without blocking.
    @inline(__always)
    @discardableResult
    public func writeFromRealtimeThread(_ src: UnsafePointer<Float>, count: Int) -> Int {
        if count <= 0 { return 0 }
        let w = writeIndexPtr.pointee
        let r = readIndexPtr.pointee
        let available = capacity - Int(w - r)
        let toWrite = min(count, available)
        if toWrite <= 0 { return 0 }

        let startIdx = Int(w) & mask
        let firstChunk = min(toWrite, capacity - startIdx)
        memcpy(storage.advanced(by: startIdx), src, firstChunk * MemoryLayout<Float>.stride)
        let secondChunk = toWrite - firstChunk
        if secondChunk > 0 {
            memcpy(storage, src.advanced(by: firstChunk), secondChunk * MemoryLayout<Float>.stride)
        }

        OSMemoryBarrier()
        writeIndexPtr.pointee = w + Int64(toWrite)
        return toWrite
    }

    /// Worker thread reader: drains up to `maxCount` float32 samples into `dst`.
    public func readIntoWorkerBuffer(_ dst: UnsafeMutablePointer<Float>, maxCount: Int) -> Int {
        if maxCount <= 0 { return 0 }
        OSMemoryBarrier()
        let w = writeIndexPtr.pointee
        let r = readIndexPtr.pointee
        let readable = Int(w - r)
        let toRead = min(maxCount, readable)
        if toRead <= 0 { return 0 }

        let startIdx = Int(r) & mask
        let firstChunk = min(toRead, capacity - startIdx)
        memcpy(dst, storage.advanced(by: startIdx), firstChunk * MemoryLayout<Float>.stride)
        let secondChunk = toRead - firstChunk
        if secondChunk > 0 {
            memcpy(dst.advanced(by: firstChunk), storage, secondChunk * MemoryLayout<Float>.stride)
        }

        OSMemoryBarrier()
        readIndexPtr.pointee = r + Int64(toRead)
        return toRead
    }

    public var availableToRead: Int {
        OSMemoryBarrier()
        return Int(writeIndexPtr.pointee - readIndexPtr.pointee)
    }
}
