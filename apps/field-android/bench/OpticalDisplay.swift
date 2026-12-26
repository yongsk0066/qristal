// Compile with swiftc. Usage: optical-display plan.json intervals.jsonl [left|right]
import AppKit
import CoreImage
import Foundation

struct Case: Decodable {
    let id: String, group: String, expected: String?, file: String?, kind: String
    let seconds: Double, hz: Double, amplitude: Double, trial: Int
}
let args = CommandLine.arguments
let side = args.count == 4 ? args[3] : "left"
guard (3...4).contains(args.count), ["left","right"].contains(side) else {
    fatalError("usage: optical-display plan.json intervals.jsonl [left|right]")
}
let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let screen = NSScreen.screens.first(where: { $0.localizedName.contains("Built-in") }) ?? NSScreen.main!
let display = screen.visibleFrame
let symbolSide = floor(display.height * 0.49)
let area = NSRect(x: 0, y: 0, width: symbolSide * 1.45, height: symbolSide * 1.18)
let window = NSWindow(contentRect: area, styleMask: [.borderless], backing: .buffered, defer: false)
window.level = .floating
window.ignoresMouseEvents = true
window.hasShadow = false
window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
let centerX = side == "right" ? 0.76 : 0.24
window.setFrameOrigin(NSPoint(x: display.minX + centerX * display.width - area.width / 2,
                              y: display.minY + 0.51 * display.height - area.height / 2))
let ci = CIContext()
var images = [String: CGImage]()
func key(_ c: Case) -> String { c.file ?? (c.expected ?? c.kind) }
for c in cases where images[key(c)] == nil {
    if let file = c.file {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: file) as CFURL, nil),
              let bmp = CGImageSourceCreateImageAtIndex(src, 0, nil) else { fatalError("unreadable image " + file) }
        images[key(c)] = bmp
    } else if c.kind == "qr", let text = c.expected {
        let filter = CIFilter(name: "CIQRCodeGenerator")!
        filter.setValue(Data(text.utf8), forKey: "inputMessage")
        filter.setValue("M", forKey: "inputCorrectionLevel")
        let image = filter.outputImage!
        images[key(c)] = ci.createCGImage(image, from: image.extent)
    }
}
final class Stage: NSView {
    var current: Case?
    var elapsed = 0.0
    override func draw(_ dirtyRect: NSRect) {
        NSColor.white.setFill()
        bounds.fill()
        guard let c = current, let ctx = NSGraphicsContext.current?.cgContext else { return }
        let cx = bounds.midX + c.amplitude * sin(2 * .pi * c.hz * elapsed)
        let cy = bounds.midY
        if c.kind == "stripes" {
            ctx.setFillColor(NSColor.darkGray.cgColor)
            for i in 0..<25 {
                ctx.fill(CGRect(x: cx-symbolSide/2+CGFloat(i)*symbolSide/25, y: cy-symbolSide/2,
                                width: symbolSide/65, height: symbolSide))
            }
            return
        }
        guard let bmp = images[key(c)] else { return }
        let scale = c.kind == "qr" ? max(1, floor(symbolSide / CGFloat(bmp.width+8))) :
                                     min(symbolSide / CGFloat(bmp.width), symbolSide / CGFloat(bmp.height))
        let w = CGFloat(bmp.width)*scale, h = CGFloat(bmp.height)*scale
        ctx.interpolationQuality = c.kind == "qr" ? .none : .high
        ctx.setShouldAntialias(false)
        ctx.draw(bmp, in: CGRect(x: floor(cx-w/2), y: floor(cy-h/2), width:w, height:h))
    }
}
let view = Stage(frame: area)
window.contentView = view
window.orderFrontRegardless()
let url = URL(fileURLWithPath: args[2])
guard !FileManager.default.fileExists(atPath:url.path),
      FileManager.default.createFile(atPath:url.path, contents:nil) else { fatalError("output must be a new file") }
let output = try FileHandle(forWritingTo:url)
var index = -1
var boundary = ProcessInfo.processInfo.systemUptime + 0.8
var start = 0.0, wallStart = 0.0, draws = 0
@MainActor func tick() {
    let now = ProcessInfo.processInfo.systemUptime
    if let c = view.current {
        if now < boundary {
            if c.hz != 0 { view.elapsed = now - start; view.needsDisplay = true; view.displayIfNeeded(); draws += 1 }
            return
        }
        view.current = nil; view.needsDisplay = true; view.displayIfNeeded()
        let record: [String:Any] = ["id":c.id, "group":c.group, "trial":c.trial, "expected":(c.expected as Any?) ?? NSNull(),
            "hostStartMs":wallStart,"hostEndMs":Date().timeIntervalSince1970 * 1000,"amplitudePt":c.amplitude,"frequencyHz":c.hz,
            "paintCalls":draws,"targetBoxPt":symbolSide,"screen":screen.localizedName,"side":side]
        let data = try! JSONSerialization.data(withJSONObject: record)
        output.write(data); output.write(Data([10]))
        boundary = now + 0.65
        return
    }
    guard now >= boundary else { return }
    index += 1
    if index == cases.count {
        try? output.close(); window.orderOut(nil); app.terminate(nil); return
    }
    let c = cases[index]
    view.current = c; view.elapsed = 0; view.needsDisplay = true; view.displayIfNeeded()
    start = ProcessInfo.processInfo.systemUptime; wallStart = Date().timeIntervalSince1970 * 1000; draws = 1; boundary = start + c.seconds
}
let timer = Timer(timeInterval:1.0/60.0,repeats:true) { _ in MainActor.assumeIsolated { tick() } }
RunLoop.main.add(timer, forMode:.common)
app.run()
