import AppKit
import Darwin
import WebKit

private enum WorkbenchError: LocalizedError {
    case missingRuntime
    case missingStateDirectory
    case cliLaunch(Int32)

    var errorDescription: String? {
        switch self {
        case .missingRuntime:
            "The bundled Python runtime is missing. Rebuild or replace the app bundle."
        case .missingStateDirectory:
            "Provide a folder after --state-dir."
        case let .cliLaunch(code):
            "Could not launch the bundled CLI: \(String(cString: strerror(code)))."
        }
    }
}

private struct Runtime {
    let resources: URL

    init() throws {
        guard let resources = Bundle.main.resourceURL else {
            throw WorkbenchError.missingRuntime
        }
        self.resources = resources
        guard FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw WorkbenchError.missingRuntime
        }
    }

    var executable: URL {
        resources.appending(path: "Runtime/bin/python3.12")
    }

    var recording: URL? {
        let folder = resources.appending(path: "Recording")
        return FileManager.default.fileExists(
            atPath: folder.appending(path: "recording_receipt.json").path
        ) ? folder : nil
    }

    func arguments(for command: [String]) -> [String] {
        ["-I", "-B", "-m", "sim2claw.harness"] + command
    }

    func runCLI(_ command: [String]) throws -> Never {
        var arguments = ([executable.path] + arguments(for: command)).map { strdup($0) }
        arguments.append(nil)
        execv(executable.path, &arguments)
        let code = errno
        arguments.forEach { free($0) }
        throw WorkbenchError.cliLaunch(code)
    }
}

@MainActor
private final class WorkbenchDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, NSMenuItemValidation {
    private static let name = "Sim2Claw Workbench"
    private var window: NSWindow!
    private var viewer: WKWebView?
    private var backend: Process?
    private var deadline: Task<Void, Never>?
    private var generation = 0
    private var backendURL: URL?
    private var stateDirectory: URL?
    private var logURL: URL?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let available = NSScreen.main?.visibleFrame.size ?? NSSize(width: 1280, height: 800)
        window = NSWindow(
            contentRect: NSRect(
                x: 0, y: 0,
                width: min(1240, available.width),
                height: min(850, available.height)
            ),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = Self.name
        window.minSize = NSSize(width: 720, height: 510)
        window.tabbingMode = .disallowed
        window.isReleasedWhenClosed = false
        window.center()
        createMenu()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        startHarness()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if !hasVisibleWindows { window.makeKeyAndOrderFront(nil) }
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopHarness()
    }

    @objc private func startHarness() {
        stopHarness()
        let startup = generation
        showStatus(title: "Starting workbench…")

        do {
            let runtime = try Runtime()
            let manager = FileManager.default
            let directory: URL
            if let path = try stateDirectoryOverride() {
                directory = URL(fileURLWithPath: path, isDirectory: true)
            } else {
                directory = try manager.url(
                    for: .applicationSupportDirectory, in: .userDomainMask,
                    appropriateFor: nil, create: true
                ).appending(path: Self.name)
            }
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
            stateDirectory = directory

            let log = directory.appending(path: "harness.log")
            try Data().write(to: log, options: .atomic)
            logURL = log
            let logHandle = try FileHandle(forWritingTo: log)

            let process = Process()
            let output = Pipe()
            process.executableURL = runtime.executable
            process.currentDirectoryURL = directory
            var command = ["serve", "--port", "0", "--state-dir", directory.path]
            if let recording = runtime.recording {
                command += ["--recording-dir", recording.path]
            }
            process.arguments = runtime.arguments(for: command)
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = output
            process.standardError = logHandle
            process.terminationHandler = { [weak self] process in
                let status = process.terminationStatus
                Task { @MainActor [weak self] in
                    guard let self, self.generation == startup else { return }
                    self.showFailure("The local harness stopped (exit \(status)).")
                }
            }
            try process.run()
            backend = process

            let stream = output.fileHandleForReading
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                // One worker keeps startup bytes ordered and continues draining stdout.
                var firstLine = Data()
                var lineRead = false
                while true {
                    let chunk = stream.availableData
                    if chunk.isEmpty { break }
                    if lineRead { continue }
                    firstLine.append(chunk)
                    if let end = firstLine.firstIndex(of: 10) {
                        lineRead = true
                        let line = String(decoding: firstLine[..<end], as: UTF8.self)
                        Task { @MainActor [weak self] in
                            self?.connect(line, startup: startup)
                        }
                    } else if firstLine.count > 4096 {
                        lineRead = true
                        Task { @MainActor [weak self] in
                            guard let self, self.generation == startup else { return }
                            self.showFailure("The local harness did not report a valid address.")
                        }
                    }
                }
            }

            deadline = Task { [weak self] in
                do { try await Task.sleep(for: .seconds(15)) } catch { return }
                guard let self, self.generation == startup, self.backendURL == nil else { return }
                self.showFailure("The local harness did not finish starting within 15 seconds.")
            }
        } catch {
            showFailure(error.localizedDescription)
        }
    }

    private func stateDirectoryOverride() throws -> String? {
        let arguments = CommandLine.arguments
        if let flag = arguments.firstIndex(of: "--state-dir") {
            let next = arguments.index(after: flag)
            guard arguments.indices.contains(next), !arguments[next].isEmpty else {
                throw WorkbenchError.missingStateDirectory
            }
            return arguments[next]
        }
        let environment = ProcessInfo.processInfo.environment["SIM2CLAW_WORKBENCH_STATE_DIR"]
        return environment == "" ? nil : environment
    }

    private func connect(_ line: String, startup: Int) {
        guard generation == startup else { return }
        guard let address = URL(string: line),
              address.scheme == "http", address.host == "127.0.0.1",
              let port = address.port, (1...65535).contains(port),
              address.path == "/", address.query == nil, address.fragment == nil,
              address.user == nil, address.password == nil else {
            showFailure("The local harness returned an invalid address.")
            return
        }

        deadline?.cancel()
        backendURL = address
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        let viewer = WKWebView(frame: .zero, configuration: configuration)
        viewer.navigationDelegate = self
        self.viewer = viewer
        window.contentView = viewer
        viewer.load(URLRequest(url: address))
    }

    private func stopHarness() {
        generation += 1
        deadline?.cancel()
        deadline = nil
        viewer?.navigationDelegate = nil
        viewer?.stopLoading()
        viewer = nil
        backendURL = nil
        if let backend, backend.isRunning { backend.terminate() }
        backend = nil
    }

    private func showFailure(_ description: String) {
        stopHarness()
        showStatus(title: "Couldn’t open the workbench", detail: description)
    }

    private func showStatus(title: String, detail: String? = nil) {
        let titleLabel = NSTextField(labelWithString: title)
        titleLabel.font = .systemFont(ofSize: 24, weight: .semibold)
        let content = NSStackView(views: [titleLabel])
        content.orientation = .vertical
        content.alignment = .leading
        content.spacing = 12
        if let detail {
            let message = NSTextField(wrappingLabelWithString: detail)
            message.textColor = .secondaryLabelColor
            message.isSelectable = true
            content.addArrangedSubview(message)
            let controls = NSStackView(views: [
                NSButton(title: "Try Again", target: self, action: #selector(startHarness))
            ])
            if logURL != nil {
                controls.addArrangedSubview(
                    NSButton(title: "Open Harness Log", target: self, action: #selector(openLog))
                )
            }
            content.addArrangedSubview(controls)
        }
        let view = NSView()
        content.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(content)
        NSLayoutConstraint.activate([
            content.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            content.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            content.widthAnchor.constraint(lessThanOrEqualToConstant: 430)
        ])
        window.contentView = view
    }

    private func createMenu() {
        let mainMenu = NSMenu()
        func addMenu(_ title: String) -> NSMenu {
            let item = NSMenuItem()
            let menu = NSMenu(title: title)
            item.submenu = menu
            mainMenu.addItem(item)
            return menu
        }

        let application = addMenu(Self.name)
        application.addItem(
            withTitle: "Quit \(Self.name)",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )

        let workbench = addMenu("Workbench")
        workbench.addItem(
            withTitle: "Copy Harness Address", action: #selector(copyAddress), keyEquivalent: ""
        ).target = self
        workbench.addItem(
            withTitle: "Show Workspace in Finder", action: #selector(showWorkspace), keyEquivalent: ""
        ).target = self
        workbench.addItem(
            withTitle: "Open Harness Log", action: #selector(openLog), keyEquivalent: ""
        ).target = self

        let edit = addMenu("Edit")
        for (title, action, key) in [
            ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
            ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")
        ] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        let windowMenu = addMenu("Window")
        windowMenu.addItem(
            withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w"
        )
        NSApp.windowsMenu = windowMenu
        NSApp.mainMenu = mainMenu
    }

    @objc private func copyAddress() {
        guard let backendURL else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(backendURL.absoluteString, forType: .string)
    }

    @objc private func showWorkspace() {
        if let stateDirectory { NSWorkspace.shared.open(stateDirectory) }
    }

    @objc private func openLog() {
        if let logURL { NSWorkspace.shared.open(logURL) }
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(copyAddress): backendURL != nil
        case #selector(showWorkspace): stateDirectory != nil
        case #selector(openLog): logURL != nil
        default: true
        }
    }

    private func isHarnessAddress(_ url: URL?) -> Bool {
        guard let url, let backendURL else { return false }
        return url.scheme == backendURL.scheme && url.host == backendURL.host
            && url.port == backendURL.port && url.user == nil && url.password == nil
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor action: WKNavigationAction
    ) async -> WKNavigationActionPolicy {
        action.targetFrame != nil && isHarnessAddress(action.request.url) ? .allow : .cancel
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor response: WKNavigationResponse
    ) async -> WKNavigationResponsePolicy {
        isHarnessAddress(response.response.url) ? .allow : .cancel
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        if webView === viewer { showFailure(error.localizedDescription) }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        if webView === viewer { webView.reload() }
    }
}

@main
private struct WorkbenchApp {
    @MainActor
    static func main() {
        if CommandLine.arguments.dropFirst().first == "--cli" {
            do {
                try Runtime().runCLI(Array(CommandLine.arguments.dropFirst(2)))
            } catch {
                FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
                exit(1)
            }
        }

        let app = NSApplication.shared
        let delegate = WorkbenchDelegate()
        app.setActivationPolicy(.regular)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }
}
