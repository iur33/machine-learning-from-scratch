// Offline integration test of the book in a fresh, nonpersistent WebKit renderer.
// No visible windows, user interaction, Safari process or browser data.
import Foundation
import AppKit
import WebKit
let app = NSApplication.shared
_ = app.setActivationPolicy(.prohibited)
let html=URL(fileURLWithPath:CommandLine.arguments[1]).standardizedFileURL
let script=try String(contentsOfFile:CommandLine.arguments[2],encoding:.utf8)
func report(_ s: String){
    FileHandle.standardOutput.write(Data((s+"\n").utf8))
}
final class Verify: NSObject,WKNavigationDelegate,WKScriptMessageHandler {
    let widths=CommandLine.arguments.dropFirst(3).compactMap{Int($0)}
    var index=0
    var view:WKWebView!
    func start() {
        let cfg=WKWebViewConfiguration()
        cfg.websiteDataStore=WKWebsiteDataStore.nonPersistent()
        cfg.userContentController.add(self,name:"result")
        view=WKWebView(frame:NSRect(x:0,y:0,width:widths[0],height:860),configuration:cfg)
        view.navigationDelegate=self
        view.loadFileURL(html,allowingReadAccessTo:html)
        // Keep offscreen worker callbacks active during this short-lived test.
        _ = Timer.scheduledTimer(withTimeInterval:0.18,repeats:true) { _ in
            self.view.evaluateJavaScript("void(0)", completionHandler:nil)
        }
        DispatchQueue.main.asyncAfter(deadline:.now()+150){report("integration test timeout");exit(2)}
    }
    func run(){
        if index>=widths.count{exit(0)}
        view.setFrameSize(NSSize(width:widths[index],height:860))
        let js="(()=>{const targetWidth="+String(widths[index])+";\n"+script+"\n})();void(0)"
        DispatchQueue.main.asyncAfter(deadline:.now()+0.04) {
            self.view.evaluateJavaScript(js) {(_,err) in
                if let error=err{report("Evaluation error: "+error.localizedDescription);exit(1)}
            }
        }
    }
    func webView(_ webView: WKWebView,didFinish navigation: WKNavigation!){run()}
    func webView(_ webView: WKWebView,didFail navigation: WKNavigation!,withError error: Error){report(error.localizedDescription); exit(1)}
    func webView(_ webView: WKWebView,didFailProvisionalNavigation navigation: WKNavigation!,withError error: Error){report(error.localizedDescription);exit(1)}
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView){report("WebKit content stopped");exit(1)}
    func userContentController(_ userContentController:WKUserContentController,didReceive m:WKScriptMessage){
        let text=String(describing:m.body);report(text)
        if text.hasPrefix("STAGE"){return}
        if text.hasPrefix("ERROR"){exit(1)}
        index += 1
        run()
    }
}
let check=Verify()
check.start()
RunLoop.main.run()
