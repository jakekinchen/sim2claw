import AVFoundation
import CoreMedia
import Darwin
import Foundation

final class CameraWriter: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let writer: AVAssetWriter
    let index: FileHandle
    var input: AVAssetWriterInput?
    var firstPTS: Double?
    var frame = 0
    var error: Error?
    var timebase = mach_timebase_info_data_t()

    init(directory: URL) throws {
        writer = try AVAssetWriter(outputURL: directory.appendingPathComponent("video.mov"), fileType: .mov)
        let indexURL = directory.appendingPathComponent("frames.jsonl")
        try Data().write(to: indexURL, options: .withoutOverwriting)
        index = try FileHandle(forWritingTo: indexURL)
        super.init()
        mach_timebase_info(&timebase)
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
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
            if firstPTS == nil { firstPTS = pts.seconds }
            let row = try JSONSerialization.data(withJSONObject: [
                "frame": frame, "host_monotonic_s": min(host,pts.seconds),
                "video_pts_s": pts.seconds - firstPTS!, "callback_s": host,
            ])
            try index.write(contentsOf: row + Data([10]))
            frame += 1
        } catch {
            self.error = error
        }
    }
}

func failure(_ message: String) -> NSError {
    NSError(domain: "Hand-guided camera", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func record() throws {
    let args = CommandLine.arguments
    guard args.count == 3 else { throw failure("Expected camera unique ID and output directory") }
    let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified)
    guard let device = devices.devices.first(where: { $0.uniqueID == args[1] }) else {
        throw failure("Requested camera is unavailable: \(args[1])")
    }
    let session = AVCaptureSession()
    let source = try AVCaptureDeviceInput(device: device)
    guard session.canAddInput(source) else { throw failure("Cannot open \(device.localizedName)") }
    session.addInput(source)
    guard session.canSetSessionPreset(.hd1280x720) else { throw failure("720p unavailable") }
    session.sessionPreset = .hd1280x720
    let sink = AVCaptureVideoDataOutput()
    sink.alwaysDiscardsLateVideoFrames = true
    sink.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
    guard session.canAddOutput(sink) else { throw failure("Cannot attach camera recorder") }
    session.addOutput(sink)
    let queue = DispatchQueue(label: "sim2claw.wrist-camera", qos: .userInitiated)
    let capture = try CameraWriter(directory: URL(fileURLWithPath: args[2], isDirectory: true))
    sink.setSampleBufferDelegate(capture, queue: queue)
    session.startRunning()
    _ = FileHandle.standardInput.readDataToEndOfFile()
    session.stopRunning()
    sink.setSampleBufferDelegate(nil, queue: nil)
    try queue.sync {
        try capture.index.close()
        if let error = capture.error { throw error }
        guard let input = capture.input, capture.frame > 0 else { throw failure("No camera frames arrived") }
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
