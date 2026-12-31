import Cocoa
import WebKit

// The interpreter is reachable only from the app's bundled book. Never expose
// this handler to the public site, arbitrary HTML files, or embedded frames.
final class Handbook: NSObject, NSApplicationDelegate, WKNavigationDelegate,
                      WKUIDelegate, WKScriptMessageHandlerWithReply, WKDownloadDelegate {
    private let book = Bundle.main.url(forResource: "handbook", withExtension: "html")!
    private let python = URL(fileURLWithPath: Bundle.main.infoDictionary!["BookPython"] as! String)
    private lazy var runner = TorchRunner(python: python, libraries: Bundle.main.resourceURL)
    private var window: NSWindow!
    private var view: WKWebView!
    private var consent = false
    private let version = Bundle.main.infoDictionary!["BookTorchVersion"] as! String

    func applicationDidFinishLaunching(_ notification: Notification) {
        let config = WKWebViewConfiguration()
        let controller = config.userContentController
        controller.addScriptMessageHandler(self, contentWorld: .page, name: "handbookPython")
        let first = "if (!location.hash && !localStorage.getItem('torch-welcome')) {location.hash='axes/broadcast/tensor';localStorage.setItem('torch-welcome','1')}"
        controller.addUserScript(WKUserScript(source: first, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        #if CHECK_BOOK
        config.websiteDataStore = .nonPersistent()
        #endif
        let frame = NSRect(x: 0, y: 0, width: 1248, height: 820)
        window = NSWindow(contentRect: frame, styleMask: [.titled,.closable,.miniaturizable,.resizable],
                          backing: .buffered, defer: false)
        window.title = "从零学机器学习   ·   本机 PyTorch " + version
        window.minSize = NSSize(width: 650, height: 480)
        window.collectionBehavior.insert(.fullScreenPrimary)
        window.isReleasedWhenClosed = false
        view = WKWebView(frame: frame, configuration: config)
        view.navigationDelegate = self
        view.uiDelegate = self
        window.contentView = view
        #if CHECK_BOOK
        consent = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 100) { print("Native book test timed out"); exit(1) }
        #else
        buildMenu()
        window.center()
        window.setFrameAutosaveName("BookWindow")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        #endif
        view.loadFileURL(book, allowingReadAccessTo: book)
    }

    private func buildMenu() {
        let root = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let m = NSMenu(title: title)
            root.addItem(withTitle: title, action: nil, keyEquivalent: "").submenu = m
            return m
        }
        let app = menu("手册")
        app.addItem(withTitle: "隐藏手册", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "退出手册", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = menu("编辑")
        for (title, action, key) in [("撤销","undo:","z"),("重做","redo:","Z"),("剪切","cut:","x"),
                                     ("复制","copy:","c"),("粘贴","paste:","v"),("全选","selectAll:","a")] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        let nav = menu("浏览")
        nav.addItem(withTitle:"后退",action:#selector(back),keyEquivalent:"[").target = self
        nav.addItem(withTitle:"前进",action:#selector(forward),keyEquivalent:"]").target = self
        nav.addItem(withTitle:"关闭窗口",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        NSApp.mainMenu = root
    }

    @objc func back() { view.goBack() }
    @objc func forward() { view.goForward() }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { runner.stop() }

    private func trusted(_ url: URL?) -> Bool {
        guard let url = url, url.isFileURL else { return false }
        return url.standardizedFileURL.path == book.standardizedFileURL.path
    }
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler decide: @escaping (WKNavigationActionPolicy) -> Void) {
        let url = action.request.url
        if action.targetFrame?.isMainFrame == true && trusted(url) { decide(.allow); return }
        if action.sourceFrame.isMainFrame && trusted(webView.url) {
            if action.shouldPerformDownload && url?.scheme == "blob" { decide(.download); return }
            if action.navigationType == .linkActivated, let url = url, url.scheme == "https" {
                NSWorkspace.shared.open(url)
            }
        }
        decide(.cancel)
    }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage,
                               replyHandler reply: @escaping (Any?, String?) -> Void) {
        guard message.webView === view, message.frameInfo.isMainFrame,
              trusted(message.frameInfo.request.url), trusted(view.url),
              let body = message.body as? [String:String], let id = body["id"] else {
            reply(nil, "仅限内置手册。"); return
        }
        if body["action"] == "stop" { runner.stop(id:id); reply(true,nil); return }
        guard body["action"] == "run", let code = body["code"], let input = body["input"] else {
            reply(nil,"请求格式错误。"); return
        }
        if !consent {
            let ask = NSAlert()
            ask.messageText = "允许手册在这台 Mac 上运行 Python 代码？"
            ask.informativeText = "本次打开期间，点“运行 PyTorch”或在“自由运行”中运行代码会启动本机 Python。代码可以访问你的文件和网络。请只运行自己信任的代码。\n\nPyTorch " + version + "\n" + python.path
            ask.addButton(withTitle:"本次允许")
            ask.addButton(withTitle:"取消").keyEquivalent = "\u{1b}"
            guard ask.runModal() == .alertFirstButtonReturn else {
                reply(["error":"已取消。代码没有执行。","log":""],nil); return
            }
            consent = true
        }
        runner.run(id:id,code:code,input:input) { result in reply(result,nil) }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage text: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler done: @escaping (Bool) -> Void) {
        let ask = NSAlert()
        ask.messageText = text
        ask.addButton(withTitle:"确定")
        ask.addButton(withTitle:"取消")
        done(ask.runModal() == .alertFirstButtonReturn)
    }
    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler done: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.beginSheetModal(for:window) { ok in done(ok == .OK ? panel.urls : nil) }
    }
    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }
    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String, completionHandler done: @escaping (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.beginSheetModal(for:window) { ok in done(ok == .OK ? panel.url : nil) }
    }
    #if CHECK_BOOK
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        let test = try! String(contentsOf: Bundle.main.url(forResource:"check",withExtension:"js")!,encoding:.utf8)
        webView.callAsyncJavaScript(test, arguments:[:], in:nil, in:.page) { outcome in
            switch outcome {
            case .success(let value): print(value); exit(0)
            case .failure(let reason): print(reason as NSError, (reason as NSError).userInfo); exit(1)
            }
        }
    }
    #endif
}

let app = NSApplication.shared
let delegate = Handbook()
app.delegate = delegate
#if CHECK_BOOK
app.setActivationPolicy(.prohibited)
#else
app.setActivationPolicy(.regular)
#endif
app.run()
