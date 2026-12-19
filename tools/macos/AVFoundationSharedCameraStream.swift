// Native macOS AVFoundation shared-stream producer for SO-101 control cameras.
//
// Opens ONLY the requested camera uniqueID, locks the requested resolution,
// frame rate, and wire format (e.g. 1280x720 30 fps UVC MJPEG / '420v'),
// verifies post-startRunning activeFormat with fail-closed fallback rejection,
// filters duplicate presentation timestamps, GPU-encodes clean JFIF frames,
// and writes binary length-prefixed packets to stdout.
//
// Packet layout (little-endian, 52-byte header + jpeg_len bytes):
//   magic[4]      = "S2CF"
//   version       = UInt32 (1)
//   seq           = UInt64 (1-based emitted frame counter)
//   pts_s         = Float64 (CMSampleBuffer presentation timestamp in seconds, host clock)
//   host_mono_s   = Float64 (mach_absolute_time in seconds at delegate callback)
//   wall_s        = Float64 (Unix epoch seconds at delegate callback)
//   width         = UInt32
//   height        = UInt32
//   jpeg_len      = UInt32
//   jpeg_bytes    = UInt8[jpeg_len]

import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Darwin
import Foundation
import ImageIO

private func fourCC(_ value: FourCharCode) -> String {
    let bytes: [UInt8] = [
        UInt8((value >> 24) & 0xff),
        UInt8((value >> 16) & 0xff),
        UInt8((value >> 8) & 0xff),
        UInt8(value & 0xff),
    ]
    return String(bytes: bytes, encoding: .ascii) ?? String(format: "0x%08x", value)
}

private func emitStderrJSON(_ prefix: String, _ payload: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
       var line = String(data: data, encoding: .utf8)
    {
        line = "\(prefix) \(line)\n"
        if let bytes = line.data(using: .utf8) {
            bytes.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                var offset = 0
                while offset < raw.count {
                    let written = Darwin.write(STDERR_FILENO, base.advanced(by: offset), raw.count - offset)
                    if written < 0 {
                        if errno == EINTR { continue }
                        break
                    }
                    offset += written
                }
            }
        }
    }
}

private func writeAllStdout(_ data: Data) -> Bool {
    return data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return false }
        var offset = 0
        while offset < raw.count {
            let written = Darwin.write(STDOUT_FILENO, base.advanced(by: offset), raw.count - offset)
            if written < 0 {
                if errno == EINTR { continue }
                return false
            }
            if written == 0 {
                return false
            }
            offset += written
        }
        return true
    }
}

private struct StreamConfig {
    let uniqueID: String
    let width: Int
    let height: Int
    let fps: Int
    let wireMode: String
    let quality: Double
    let flip180: Bool
}

private func parseArgs(_ args: [String]) throws -> StreamConfig {
    var uniqueID = ""
    var width = 1280
    var height = 720
    var fps = 30
    var wireMode = "mjpeg"
    var quality = 0.85
    var flip180 = false

    var i = 1
    while i < args.count {
        let arg = args[i]
        switch arg {
        case "--unique-id":
            i += 1
            guard i < args.count else { throw fail("Missing value for --unique-id") }
            uniqueID = args[i]
        case "--width":
            i += 1
            guard i < args.count, let v = Int(args[i]), v > 0 else { throw fail("Invalid --width") }
            width = v
        case "--height":
            i += 1
            guard i < args.count, let v = Int(args[i]), v > 0 else { throw fail("Invalid --height") }
            height = v
        case "--fps":
            i += 1
            guard i < args.count, let v = Int(args[i]), v > 0 else { throw fail("Invalid --fps") }
            fps = v
        case "--wire-mode":
            i += 1
            guard i < args.count else { throw fail("Missing value for --wire-mode") }
            wireMode = args[i].lowercased()
        case "--quality":
            i += 1
            guard i < args.count, let v = Double(args[i]), v > 0.05, v <= 1.0 else {
                throw fail("Invalid --quality")
            }
            quality = v
        case "--flip-180":
            flip180 = true
        default:
            throw fail("Unknown argument: \(arg)")
        }
        i += 1
    }

    guard !uniqueID.isEmpty else {
        throw fail("Required --unique-id was not provided")
    }
    guard wireMode == "mjpeg" || wireMode == "any" else {
        throw fail("Unsupported --wire-mode: \(wireMode)")
    }
    return StreamConfig(
        uniqueID: uniqueID,
        width: width,
        height: height,
        fps: fps,
        wireMode: wireMode,
        quality: quality,
        flip180: flip180
    )
}

private func fail(_ message: String) -> NSError {
    NSError(domain: "AVFoundationSharedCameraStream", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

private func sessionPresetFor(width: Int, height: Int) -> AVCaptureSession.Preset? {
    switch (width, height) {
    case (1280, 720):
        return .hd1280x720
    case (1920, 1080):
        return .hd1920x1080
    case (640, 480):
        return .vga640x480
    default:
        return nil
    }
}

private func allowedSubtypes(for wireMode: String) -> [String] {
    if wireMode == "mjpeg" {
        // On macOS UVCAssistant, UVC MJPEG wire formats are exposed to AVFoundation
        // as '420v' (or 'dmb1'/'jpeg'), whereas uncompressed UVC YUV422 is 'yuvs'/'2vuy'.
        return ["dmb1", "jpeg", "420v"]
    }
    return ["dmb1", "jpeg", "420v", "420f", "2vuy", "yuvs"]
}

private func chooseDuration(range: AVFrameRateRange, targetFps: Double) -> CMTime {
    if abs(range.maxFrameRate - targetFps) < 0.05 {
        return range.minFrameDuration
    }
    if abs(range.minFrameRate - targetFps) < 0.05 {
        return range.maxFrameDuration
    }
    return CMTime(value: 1, timescale: Int32(max(1, Int(targetFps.rounded()))))
}

private final class FrameStreamer: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let config: StreamConfig
    let ciContext: CIContext
    let colorSpace: CGColorSpace
    let jpegOptions: [CIImageRepresentationOption: Any]
    let stopSignal: () -> Void

    var timebase = mach_timebase_info_data_t()
    var emittedFrames: UInt64 = 0
    var avfDrops: UInt64 = 0
    var duplicatePtsSkipped: UInt64 = 0
    var lastPtsS: Double?
    var fatalErrorMessage: String?
    var pipeBroken = false

    init(config: StreamConfig, stopSignal: @escaping () -> Void) {
        self.config = config
        self.ciContext = CIContext(options: [.cacheIntermediates: false])
        self.colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        self.jpegOptions = [
            CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): config.quality
        ]
        self.stopSignal = stopSignal
        super.init()
        mach_timebase_info(&timebase)
    }

    private func monoSeconds() -> Double {
        return Double(mach_absolute_time()) * Double(timebase.numer) / Double(timebase.denom) / 1e9
    }

    private func appendLE<T: FixedWidthInteger>(_ val: T, to data: inout Data) {
        var le = val.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendF64(_ val: Double, to data: inout Data) {
        var bits = val.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        if pipeBroken || fatalErrorMessage != nil { return }

        let hostMonoS = monoSeconds()
        let wallS = Date().timeIntervalSince1970
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let ptsS = (pts.isValid && pts.isNumeric && pts.seconds.isFinite) ? pts.seconds : Double.nan

        if ptsS.isFinite {
            if let prev = lastPtsS, ptsS <= prev + 1e-6 {
                duplicatePtsSkipped += 1
                return
            }
            lastPtsS = ptsS
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }
        let actualW = CVPixelBufferGetWidth(pixelBuffer)
        let actualH = CVPixelBufferGetHeight(pixelBuffer)
        if actualW != config.width || actualH != config.height {
            fatalErrorMessage = "delivered_resolution_mismatch:\(actualW)x\(actualH)!=expected:\(config.width)x\(config.height)"
            emitStderrJSON("ERROR", ["reason": fatalErrorMessage ?? "resolution_mismatch"])
            stopSignal()
            return
        }

        var encoded: Data?
        autoreleasepool {
            var ci = CIImage(cvPixelBuffer: pixelBuffer)
            if config.flip180 {
                ci = ci.oriented(.down)
            }
            encoded = ciContext.jpegRepresentation(of: ci, colorSpace: colorSpace, options: jpegOptions)
        }
        guard let jpegData = encoded, jpegData.count >= 4,
              jpegData[0] == 0xff, jpegData[1] == 0xd8,
              jpegData[jpegData.count - 2] == 0xff, jpegData[jpegData.count - 1] == 0xd9
        else {
            return
        }

        let seq = emittedFrames + 1
        var packet = Data(capacity: 52 + jpegData.count)
        packet.append(contentsOf: [0x53, 0x32, 0x43, 0x46]) // "S2CF"
        appendLE(UInt32(1), to: &packet)
        appendLE(seq, to: &packet)
        appendF64(ptsS, to: &packet)
        appendF64(hostMonoS, to: &packet)
        appendF64(wallS, to: &packet)
        appendLE(UInt32(actualW), to: &packet)
        appendLE(UInt32(actualH), to: &packet)
        appendLE(UInt32(jpegData.count), to: &packet)
        packet.append(jpegData)

        if !writeAllStdout(packet) {
            pipeBroken = true
            stopSignal()
            return
        }
        emittedFrames = seq
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didDrop sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        avfDrops += 1
        var reason = "unknown"
        if let att = CMGetAttachment(
            sampleBuffer,
            key: kCMSampleBufferAttachmentKey_DroppedFrameReason,
            attachmentModeOut: nil
        ) {
            reason = String(describing: att)
        }
        if avfDrops <= 5 || avfDrops % 25 == 0 {
            emitStderrJSON("DROP", ["avf_drops": avfDrops, "reason": reason])
        }
    }
}

private func run() throws {
    signal(SIGPIPE, SIG_IGN)
    let config = try parseArgs(CommandLine.arguments)
    let targetFps = Double(config.fps)

    let discovery = AVCaptureDevice.DiscoverySession(
        deviceTypes: [.external, .builtInWideAngleCamera],
        mediaType: .video,
        position: .unspecified
    )
    guard let device = discovery.devices.first(where: { $0.uniqueID == config.uniqueID }) else {
        throw fail("camera_not_found:\(config.uniqueID)")
    }

    let allowedSubs = allowedSubtypes(for: config.wireMode)
    var chosenFormat: AVCaptureDevice.Format?
    var chosenRange: AVFrameRateRange?
    var chosenSub = ""

    for wantedSub in allowedSubs {
        for fmt in device.formats {
            let desc = fmt.formatDescription
            let dims = CMVideoFormatDescriptionGetDimensions(desc)
            let sub = fourCC(CMFormatDescriptionGetMediaSubType(desc))
            if Int(dims.width) == config.width && Int(dims.height) == config.height && sub == wantedSub {
                if let rng = fmt.videoSupportedFrameRateRanges.first(where: {
                    $0.minFrameRate <= targetFps + 0.05 && $0.maxFrameRate >= targetFps - 0.05
                }) {
                    chosenFormat = fmt
                    chosenRange = rng
                    chosenSub = sub
                    break
                }
            }
        }
        if chosenFormat != nil { break }
    }

    guard let targetFormat = chosenFormat, let targetRange = chosenRange else {
        let avail = device.formats.map { fmt -> String in
            let d = fmt.formatDescription
            let dm = CMVideoFormatDescriptionGetDimensions(d)
            let s = fourCC(CMFormatDescriptionGetMediaSubType(d))
            let fpsList = fmt.videoSupportedFrameRateRanges.map {
                String(format: "%.1f-%.1f", $0.minFrameRate, $0.maxFrameRate)
            }.joined(separator: ",")
            return "\(dm.width)x\(dm.height) \(s) [\(fpsList)]"
        }
        throw fail("no_matching_format:\(config.width)x\(config.height)@\(config.fps)_\(config.wireMode) avail=\(avail.joined(separator: "; "))")
    }

    let targetDuration = chooseDuration(range: targetRange, targetFps: targetFps)
    let session = AVCaptureSession()
    session.beginConfiguration()

    if let preset = sessionPresetFor(width: config.width, height: config.height) {
        guard session.canSetSessionPreset(preset) else {
            throw fail("session_preset_unavailable:\(preset.rawValue)")
        }
        session.sessionPreset = preset
    }

    let input = try AVCaptureDeviceInput(device: device)
    guard session.canAddInput(input) else {
        throw fail("cannot_add_input:\(config.uniqueID)")
    }
    session.addInput(input)

    try device.lockForConfiguration()
    device.activeFormat = targetFormat
    device.activeVideoMinFrameDuration = targetDuration
    device.activeVideoMaxFrameDuration = targetDuration
    device.unlockForConfiguration()

    let output = AVCaptureVideoDataOutput()
    output.alwaysDiscardsLateVideoFrames = true
    output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        kCVPixelBufferWidthKey as String: config.width,
        kCVPixelBufferHeightKey as String: config.height,
    ]
    guard session.canAddOutput(output) else {
        throw fail("cannot_add_video_output")
    }
    session.addOutput(output)
    session.commitConfiguration()

    // Re-apply explicit activeFormat and frame duration after commitConfiguration.
    try device.lockForConfiguration()
    device.activeFormat = targetFormat
    device.activeVideoMinFrameDuration = targetDuration
    device.activeVideoMaxFrameDuration = targetDuration
    device.unlockForConfiguration()

    let stopOnceLock = NSLock()
    var stoppedFlag = false
    let stopSem = DispatchSemaphore(value: 0)
    let triggerStop = {
        stopOnceLock.lock()
        let shouldSignal = !stoppedFlag
        stoppedFlag = true
        stopOnceLock.unlock()
        if shouldSignal {
            stopSem.signal()
        }
    }

    let captureQueue = DispatchQueue(label: "sim2claw.shared-camera-stream", qos: .userInitiated)
    let streamer = FrameStreamer(config: config, stopSignal: triggerStop)
    output.setSampleBufferDelegate(streamer, queue: captureQueue)

    let runtimeObserver = NotificationCenter.default.addObserver(
        forName: AVCaptureSession.runtimeErrorNotification,
        object: session,
        queue: nil
    ) { note in
        let err = (note.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription ?? "runtime_error"
        emitStderrJSON("ERROR", ["reason": "session_runtime_error:\(err)"])
        triggerStop()
    }

    session.startRunning()

    // Guard against macOS overriding activeFormat on startRunning().
    if device.activeFormat != targetFormat {
        try device.lockForConfiguration()
        device.activeFormat = targetFormat
        device.activeVideoMinFrameDuration = targetDuration
        device.activeVideoMaxFrameDuration = targetDuration
        device.unlockForConfiguration()
    }

    let activeDesc = device.activeFormat.formatDescription
    let activeDims = CMVideoFormatDescriptionGetDimensions(activeDesc)
    let activeSub = fourCC(CMFormatDescriptionGetMediaSubType(activeDesc))
    let activeMinDur = device.activeVideoMinFrameDuration
    let activeMaxDur = device.activeVideoMaxFrameDuration
    let activeMinDurS = (activeMinDur.isValid && activeMinDur.isNumeric) ? activeMinDur.seconds : Double.nan
    let activeMaxDurS = (activeMaxDur.isValid && activeMaxDur.isNumeric) ? activeMaxDur.seconds : Double.nan

    // Fail closed if AVFoundation silently fell back to wrong resolution, subtype, or framerate.
    let dimsOK = Int(activeDims.width) == config.width && Int(activeDims.height) == config.height
    let subOK = allowedSubs.contains(activeSub)
    let fpsOK: Bool
    if activeMinDurS.isFinite && activeMinDurS > 0.0 {
        let actualFps = 1.0 / activeMinDurS
        fpsOK = abs(actualFps - targetFps) <= max(1.0, targetFps * 0.10)
    } else {
        fpsOK = device.activeFormat.videoSupportedFrameRateRanges.contains {
            $0.minFrameRate <= targetFps + 0.05 && $0.maxFrameRate >= targetFps - 0.05
        }
    }

    if !(dimsOK && subOK && fpsOK) {
        session.stopRunning()
        output.setSampleBufferDelegate(nil, queue: nil)
        NotificationCenter.default.removeObserver(runtimeObserver)
        throw fail(
            "avfoundation_format_fallback:active=\(activeDims.width)x\(activeDims.height)_\(activeSub)_minDur=\(activeMinDurS)"
        )
    }

    var readyMeta: [String: Any] = [
        "unique_id": device.uniqueID,
        "localized_name": device.localizedName,
        "session_preset": session.sessionPreset.rawValue,
        "wire_mode": config.wireMode,
        "selected_sub": chosenSub,
        "active_width": Int(activeDims.width),
        "active_height": Int(activeDims.height),
        "active_sub": activeSub,
        "flip_180": config.flip180,
        "requested_fps": config.fps,
    ]
    if activeMinDurS.isFinite {
        readyMeta["active_min_frame_duration_s"] = activeMinDurS
    }
    if activeMaxDurS.isFinite {
        readyMeta["active_max_frame_duration_s"] = activeMaxDurS
    }
    emitStderrJSON("READY", readyMeta)

    // Shutdown cleanly on SIGTERM, SIGINT, stdin EOF, or broken stdout pipe.
    signal(SIGTERM, SIG_IGN)
    signal(SIGINT, SIG_IGN)
    let sigQueue = DispatchQueue(label: "sim2claw.shared-camera-stream.signals")
    let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
    termSrc.setEventHandler { triggerStop() }
    termSrc.resume()
    let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
    intSrc.setEventHandler { triggerStop() }
    intSrc.resume()

    let stdinThread = Thread {
        var byte: UInt8 = 0
        while true {
            let n = Darwin.read(STDIN_FILENO, &byte, 1)
            if n == 0 {
                triggerStop()
                break
            }
            if n < 0 {
                if errno == EINTR { continue }
                triggerStop()
                break
            }
        }
    }
    stdinThread.start()

    stopSem.wait()

    termSrc.cancel()
    intSrc.cancel()
    session.stopRunning()
    output.setSampleBufferDelegate(nil, queue: nil)
    NotificationCenter.default.removeObserver(runtimeObserver)
    captureQueue.sync {
        var stoppedPayload: [String: Any] = [
            "frames_emitted": streamer.emittedFrames,
            "avf_drops": streamer.avfDrops,
            "duplicate_pts_skipped": streamer.duplicatePtsSkipped,
            "pipe_broken": streamer.pipeBroken,
        ]
        if let fatal = streamer.fatalErrorMessage {
            stoppedPayload["fatal_error"] = fatal
        }
        emitStderrJSON("STOPPED", stoppedPayload)
    }
    if let fatal = streamer.fatalErrorMessage {
        throw fail(fatal)
    }
}

do {
    try run()
} catch {
    emitStderrJSON("ERROR", ["reason": error.localizedDescription])
    exit(1)
}
