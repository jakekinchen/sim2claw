import AVFoundation
import CoreImage
import Foundation

final class Snapshot: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let context = CIContext()
    private let destination: URL
    private let rotate: Bool
    private var frames = 0
    let ready = DispatchSemaphore(value: 0)
    private(set) var size: [Int]?
    private(set) var capturedAt: Date?
    private(set) var failure: Error?

    init(destination: URL, rotate: Bool) {
        self.destination = destination
        self.rotate = rotate
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        frames += 1
        guard frames == 5, let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
        capturedAt = Date()
        let captured = CIImage(cvPixelBuffer: pixels)
        let image = rotate ? captured.oriented(.down) : captured
        do {
            try context.writeJPEGRepresentation(of: image, to: destination,
                                                colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
            size = [CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels)]
        } catch {
            failure = error
        }
        ready.signal()
    }
}

let cameras = [
    ("logitech", "0x8310000046d085c", "UVC Camera VendorID_1133 ProductID_2140"),
    ("innomaker-312", "0x31200000c456366", "UVC Camera VendorID_3141 ProductID_25446"),
    ("innomaker-833", "0x83300000c456366", "UVC Camera VendorID_3141 ProductID_25446"),
]

guard CommandLine.arguments.count == 2,
      AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
    fputs("Expected an output directory and existing macOS camera permission.\n", stderr)
    exit(2)
}
let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video,
                                               position: .unspecified).devices

let results: [[String: Any]] = cameras.map { name, id, model in
    var result: [String: Any] = ["name": name, "unique_id": id, "model_id": model]
    guard let device = devices.first(where: { $0.uniqueID == id && $0.modelID == model }) else {
        result["error"] = "Expected camera identity was absent."
        return result
    }
    let path = root.appendingPathComponent("\(name).jpg")
    let session = AVCaptureSession()
    let output = AVCaptureVideoDataOutput()
    let queue = DispatchQueue(label: "sim2claw.chess.snapshot.\(name)")
    let rotate = name == "innomaker-833"
    let snapshot = Snapshot(destination: path, rotate: rotate)
    do {
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input), session.canAddOutput(output) else {
            result["error"] = "AVFoundation rejected the camera input or output."
            return result
        }
        session.addInput(input)
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        output.alwaysDiscardsLateVideoFrames = true
        session.addOutput(output)
        output.setSampleBufferDelegate(snapshot, queue: queue)
        session.startRunning()
        let status = snapshot.ready.wait(timeout: .now() + .seconds(5))
        session.stopRunning()
        output.setSampleBufferDelegate(nil, queue: nil)
        queue.sync {}
        if status == .success, let size = snapshot.size, let capturedAt = snapshot.capturedAt {
            result["file"] = path.lastPathComponent
            result["size_px"] = size
            result["captured_at"] = ISO8601DateFormatter().string(from: capturedAt)
            result["rotation_degrees"] = rotate ? 180 : 0
        } else {
            result["error"] = snapshot.failure.map(String.init(describing:)) ?? "Timed out waiting for a frame."
        }
    } catch {
        result["error"] = String(describing: error)
    }
    return result
}

let receipt: [String: Any] = ["proof_class": "physical_read_only_camera_snapshots", "cameras": results]
let data = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
try data.write(to: root.appendingPathComponent("receipt.json"), options: .atomic)
print(String(decoding: data, as: UTF8.self))
