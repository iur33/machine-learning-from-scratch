// Local, explicitly requested Python execution. Isolation flags reduce accidental
// environment leakage. They do not sandbox Python or make untrusted code safe.
import Foundation
import Darwin

final class TorchRunner {
    private let python: URL
    private let libraries: URL?
    private let queue = DispatchQueue(label: "book.python", qos: .userInitiated)
    private var active: Job?

    init(python: URL, libraries: URL? = nil) {
        self.python = python
        self.libraries = libraries
    }

    func run(id: String, code: String, input: String, reply: @escaping ([String: Any]) -> Void) {
        precondition(Thread.isMainThread)
        active?.cancel()
        let job = Job(id: id)
        active = job
        queue.async { [weak self, python, libraries] in
            let result = job.execute(python: python, libraries: libraries, code: code, input: input)
            DispatchQueue.main.async { [weak self] in
                if self?.active === job { self?.active = nil }
                reply(job.cancelled ? Job.error("已停止") : result)
            }
        }
    }

    func stop(id: String? = nil) {
        precondition(Thread.isMainThread)
        guard let job = active, id == nil || id == job.id else { return }
        job.cancel()
    }

    deinit { active?.cancel() }

    private final class Job {
        let id: String
        private let lock = NSLock()
        private var stopped = false
        private var pid: pid_t = 0
        private let maxBytes = 64 * 1024

        init(id: String) { self.id = id }

        var cancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return stopped
        }

        func cancel() {
            lock.lock()
            defer { lock.unlock() }
            stopped = true
            if pid > 0 { kill(-pid, SIGKILL) }
        }

        static func error(_ message: String, log: String = "") -> [String: Any] {
            ["error": message, "log": log]
        }

        private enum Failure: Error { case setup, overflow, read }

        func execute(python: URL, libraries: URL?, code: String, input: String) -> [String: Any] {
            guard !cancelled else { return Self.error("已停止") }
            guard code.utf8.count <= 400_000, input.utf8.count <= 128_000 else {
                return Self.error("代码或输入过长，请缩短后重试。")
            }
            let fm = FileManager.default
            guard python.isFileURL, fm.isExecutableFile(atPath: python.path) else {
                return Self.error("无法启动选定的 Python，请检查解释器路径。")
            }
            let dir = fm.temporaryDirectory.appendingPathComponent("lesson-" + UUID().uuidString, isDirectory: true)
            do {
                try fm.createDirectory(at: dir, withIntermediateDirectories: false,
                                       attributes: [.posixPermissions: 0o700])
                defer { try? fm.removeItem(at: dir) }
                try Data(code.utf8).write(to: dir.appendingPathComponent("lesson.py"))
                try Data(input.utf8).write(to: dir.appendingPathComponent("input.txt"))
                let out = Pipe(), err = Pipe()
                let readers = [out.fileHandleForReading, err.fileHandleForReading]
                defer { for reader in readers { try? reader.close() } }
                for reader in readers {
                    let fd = reader.fileDescriptor
                    guard fcntl(fd, F_SETFL, O_NONBLOCK) != -1 else { throw Failure.setup }
                }
                guard !cancelled else { return Self.error("已停止") }
                if let libraries {
                    guard libraries.isFileURL else { throw Failure.setup }
                    // User text never appears in argv. Compile separately so line 1 stays line 1.
                    let launcher = """
                    import sys
                    sys.path.insert(0, sys.argv.pop())
                    __package__ = "labs.solutions"
                    __file__ = sys.argv[0] = "lesson.py"
                    del sys
                    exec(compile(open(__file__, "rb").read(), __file__, "exec"))
                    """
                    try Data(launcher.utf8).write(to: dir.appendingPathComponent("start.py"))
                }
                let child = try spawn(python, dir, out, err, libraries)
                lock.lock()
                pid = child
                lock.unlock()
                defer {
                    // Keep the leader unreaped until its process group is stopped.
                    // Clearing pid under the lock prevents a late stop targeting a reused PID.
                    lock.lock()
                    if pid > 0 { kill(-pid, SIGKILL) }
                    pid = 0
                    lock.unlock()
                    while waitpid(child, nil, 0) == -1 && errno == EINTR {}
                }
                let deadline = DispatchTime.now() + .seconds(30)
                var buffers = [Data(), Data()]
                var remaining = maxBytes
                var bytes = [UInt8](repeating: 0, count: 8192)
                var status = siginfo_t()
                while true {
                    if cancelled { return Self.error("已停止") }
                    if DispatchTime.now() >= deadline {
                        return Self.error("运行超过 30 秒，已停止。请检查循环或缩小示例。")
                    }
                    // Snapshot exit state BEFORE the last read so no tail output is lost.
                    status = siginfo_t()
                    if waitid(P_PID, id_t(child), &status, WEXITED | WNOHANG | WNOWAIT) < 0 {
                        if errno == EINTR { continue }
                        if errno == ECHILD {
                            lock.lock()
                            pid = 0
                            lock.unlock()
                        }
                        throw Failure.read
                    }
                    for (i, reader) in readers.enumerated() {
                        while true {
                            let n = Darwin.read(reader.fileDescriptor, &bytes, bytes.count)
                            if n == 0 || (n < 0 && errno == EAGAIN) { break }
                            if n < 0 && errno == EINTR { continue }
                            guard n > 0 else { throw Failure.read }
                            remaining -= n
                            if remaining < 0 { throw Failure.overflow }
                            buffers[i].append(contentsOf: bytes.prefix(n))
                        }
                    }
                    if status.si_pid == child { break }
                    usleep(15_000)
                }
                func clean(_ data: Data) -> String {
                    var text = String(decoding: data, as: UTF8.self)
                    for path in [dir.path, dir.resolvingSymlinksInPath().path,
                                 python.deletingLastPathComponent().deletingLastPathComponent().path,
                                 libraries?.path ?? "", fm.homeDirectoryForCurrentUser.path] where path.count > 1 {
                        text = text.replacingOccurrences(of: path, with: "<local>")
                    }
                    return text.replacingOccurrences(of: #"/(?:Users|home)/[^/\s]+"#,
                                                     with: "~", options: .regularExpression)
                }
                let stdout = clean(buffers[0])
                if status.si_code == CLD_EXITED && status.si_status == 0 {
                    return ["actual": stdout]
                }
                let stderr = clean(buffers[1])
                var reason = stderr.split(separator: "\n").last.map(String.init) ?? "Python 进程异常退出。"
                // Only expose the innermost user line, not paths in library tracebacks.
                for line in stderr.components(separatedBy: "\n").reversed() {
                    guard line.contains("lesson.py\", line "),
                          let range = line.range(of: #"line [0-9]+"#, options: .regularExpression) else { continue }
                    reason = "File \"<string>\", " + line[range] + "\n" + reason
                    break
                }
                return Self.error(reason, log: stdout)
            } catch Failure.overflow {
                return Self.error("输出超过 64 KiB，已停止。请只打印需要核对的部分。")
            } catch Failure.read {
                return Self.error("无法读取 Python 输出，请重新运行。")
            } catch {
                return Self.error("无法启动本机 Python，请检查解释器和临时目录权限。")
            }
        }

        private func spawn(_ python: URL, _ dir: URL, _ out: Pipe, _ err: Pipe, _ libraries: URL?) throws -> pid_t {
            let stdout = out.fileHandleForWriting, stderr = err.fileHandleForWriting
            defer { try? stdout.close(); try? stderr.close() }
            var actions: posix_spawn_file_actions_t?
            var attrs: posix_spawnattr_t?
            func check(_ rc: Int32) throws {
                if rc != 0 { throw Failure.setup }
            }
            try check(posix_spawn_file_actions_init(&actions))
            defer { posix_spawn_file_actions_destroy(&actions) }
            try check(posix_spawnattr_init(&attrs))
            defer { posix_spawnattr_destroy(&attrs) }
            try check(posix_spawnattr_setflags(&attrs, Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT)))
            try check(posix_spawnattr_setpgroup(&attrs, 0))
            #if compiler(>=6.2)
            if #available(macOS 26.0, *) {
                try check(posix_spawn_file_actions_addchdir(&actions, dir.path))
            } else {
                try check(posix_spawn_file_actions_addchdir_np(&actions, dir.path))
            }
            #else
            try check(posix_spawn_file_actions_addchdir_np(&actions, dir.path))
            #endif
            try check(posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "input.txt", O_RDONLY, 0))
            try check(posix_spawn_file_actions_adddup2(&actions, stdout.fileDescriptor, STDOUT_FILENO))
            try check(posix_spawn_file_actions_adddup2(&actions, stderr.fileDescriptor, STDERR_FILENO))
            let script = libraries.map { ["start.py", $0.path] } ?? ["lesson.py"]
            let args = [python.path, "-I", "-B", "-u", "-X", "utf8"] + script
            let env = ["HOME=" + dir.path, "TMPDIR=" + dir.path, "PATH=/usr/bin:/bin:/usr/sbin:/sbin",
                       "LANG=en_US.UTF-8", "LC_ALL=en_US.UTF-8", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
            var argv = args.map { strdup($0) } + [nil]
            var envp = env.map { strdup($0) } + [nil]
            defer { for value in argv + envp { free(value) } }
            guard argv.dropLast().allSatisfy({ $0 != nil }), envp.dropLast().allSatisfy({ $0 != nil })
            else { throw Failure.setup }
            var child: pid_t = 0
            try check(posix_spawn(&child, python.path, &actions, &attrs, &argv, &envp))
            return child
        }
    }
}
