import AVFoundation
import CoreImage
import CoreMedia
import Darwin
import Foundation

final class LiveSnapshotCameraWriter: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let directory: URL
    let writer: AVAssetWriter
    let index: FileHandle
    let ciContext: CIContext
    let snapshotQueue = DispatchQueue(label: "sim2claw.live-snapshot", qos: .utility)
    let snapshotStride: Int
    let snapshotQuality: CGFloat
    let lock = NSLock()

    var input: AVAssetWriterInput?
    var frame = 0
    var error: Error?
    var timebase = mach_timebase_info_data_t()
    var snapshotBusy = false

    init(directory: URL, snapshotStride: Int = 4, snapshotQuality: CGFloat = 0.85) throws {
        self.directory = directory
        self.snapshotStride = max(0, snapshotStride)
        self.snapshotQuality = snapshotQuality
        self.ciContext = CIContext(options: [.useSoftwareRenderer: false])
        writer = try AVAssetWriter(
            outputURL: directory.appendingPathComponent("video.mov"),
            fileType: .mov
        )
        let indexURL = directory.appendingPathComponent("frames.jsonl")
        try Data().write(to: indexURL, options: .withoutOverwriting)
        index = try FileHandle(forWritingTo: indexURL)
        super.init()
        mach_timebase_info(&timebase)
    }

    private func maybeScheduleSnapshot(pixelBuffer: CVPixelBuffer, frameIdx: Int, hostS: Double) {
        guard snapshotStride > 0, (frameIdx == 0 || frameIdx % snapshotStride == 0) else { return }
        lock.lock()
        if snapshotBusy {
            lock.unlock()
            return
        }
        snapshotBusy = true
        lock.unlock()

        // Retain CVPixelBuffer safely via CIImage before leaving delegate callback
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let dir = self.directory
        let ctx = self.ciContext
        let quality = self.snapshotQuality
        snapshotQueue.async { [weak self] in
            defer {
                if let self {
                    self.lock.lock()
                    self.snapshotBusy = false
                    self.lock.unlock()
                }
            }
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            let opts: [CIImageRepresentationOption: Any] = [
                kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality
            ]
            guard let jpeg = ctx.jpegRepresentation(of: ciImage, colorSpace: colorSpace, options: opts) else {
                return
            }
            let tmpJpg = dir.appendingPathComponent("latest.jpg.tmp")
            let dstJpg = dir.appendingPathComponent("latest.jpg")
            let tmpMeta = dir.appendingPathComponent("latest.json.tmp")
            let dstMeta = dir.appendingPathComponent("latest.json")
            do {
                try jpeg.write(to: tmpJpg, options: [])
                _ = rename(tmpJpg.path, dstJpg.path)
                let meta = try JSONSerialization.data(withJSONObject: [
                    "frame": frameIdx,
                    "host_monotonic_s": hostS,
                ])
                try meta.write(to: tmpMeta, options: [])
                _ = rename(tmpMeta.path, dstMeta.path)
            } catch {
                // Non-fatal: never interrupt H.264 recording on snapshot I/O error
            }
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sample: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let host = Double(mach_absolute_time()) * Double(timebase.numer) / Double(timebase.denom) / 1e9
        guard error == nil, let format = CMSampleBufferGetFormatDescription(sample) else { return }
        do {
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
            if input == nil {
                let size = CMVideoFormatDescriptionGetDimensions(format)
                let track = AVAssetWriterInput(mediaType: .video, outputSettings: [
                    AVVideoCodecKey: AVVideoCodecType.h264,
                    AVVideoWidthKey: Int(size.width),
                    AVVideoHeightKey: Int(size.height),
                ])
                track.expectsMediaDataInRealTime = true
                guard writer.canAdd(track) else { throw failure("Cannot add the H.264 track") }
                writer.add(track)
                guard writer.startWriting() else { throw writer.error ?? failure("Cannot start movie") }
                writer.startSession(atSourceTime: pts)
                input = track
            }
            guard let input, input.isReadyForMoreMediaData else { return }
            guard input.append(sample) else { throw writer.error ?? failure("Cannot write camera frame") }
            let curFrame = frame
            let row = try JSONSerialization.data(withJSONObject: [
                "frame": curFrame,
                "host_monotonic_s": host,
                "source_pts_s": pts.seconds,
            ])
            try index.write(contentsOf: row + Data([10]))
            frame += 1

            if let pixelBuffer = CMSampleBufferGetImageBuffer(sample) {
                maybeScheduleSnapshot(pixelBuffer: pixelBuffer, frameIdx: curFrame, hostS: host)
            }
        } catch {
            self.error = error
        }
    }
}

func failure(_ message: String) -> NSError {
    NSError(domain: "LiveSnapshotCamera", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func record() throws {
    let args = CommandLine.arguments
    guard args.count == 3 else {
        throw failure("Expected camera unique ID and output directory")
    }
    let devices = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.external],
        mediaType: .video,
        position: .unspecified
    )
    guard let device = devices.devices.first(where: { $0.uniqueID == args[1] }) else {
        throw failure("Requested camera is unavailable: \(args[1])")
    }
    let stride = Int(ProcessInfo.processInfo.environment["SO101_LIVE_SNAPSHOT_STRIDE"] ?? "4") ?? 4

    let session = AVCaptureSession()
    let source = try AVCaptureDeviceInput(device: device)
    guard session.canAddInput(source) else { throw failure("Cannot open \(device.localizedName)") }
    session.addInput(source)
    if session.canSetSessionPreset(.hd1920x1080) {
        session.sessionPreset = .hd1920x1080
    } else if session.canSetSessionPreset(.high) {
        session.sessionPreset = .high
    }
    let sink = AVCaptureVideoDataOutput()
    sink.alwaysDiscardsLateVideoFrames = true
    sink.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    ]
    guard session.canAddOutput(sink) else { throw failure("Cannot attach camera recorder") }
    session.addOutput(sink)

    let queue = DispatchQueue(label: "sim2claw.live-camera-writer")
    let capture = try LiveSnapshotCameraWriter(
        directory: URL(fileURLWithPath: args[2], isDirectory: true),
        snapshotStride: stride
    )
    sink.setSampleBufferDelegate(capture, queue: queue)
    session.startRunning()
    _ = FileHandle.standardInput.readDataToEndOfFile()
    session.stopRunning()
    sink.setSampleBufferDelegate(nil, queue: nil)
    try queue.sync {
        capture.snapshotQueue.sync {}
        try capture.index.close()
        if let error = capture.error { throw error }
        guard let input = capture.input, capture.frame > 0 else {
            throw failure("No camera frames arrived")
        }
        input.markAsFinished()
        let ended = DispatchSemaphore(value: 0)
        capture.writer.finishWriting { ended.signal() }
        guard ended.wait(timeout: .now() + 8) == .success, capture.writer.status == .completed else {
            throw capture.writer.error ?? failure("Movie finalization failed")
        }
    }
}

do {
    try record()
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
