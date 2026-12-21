// MITNC-1.0 License (see repository root LICENSE)
// Native macOS CoreGraphics / PDFKit renderer for KILO-PDF verification.
// Supports full-page rendering and arbitrary normalized zoom crops with exact timing.

import Foundation
import CoreGraphics
import ImageIO
import PDFKit
import UniformTypeIdentifiers

struct Config {
    var inputPath: String = ""
    var outputPath: String = ""
    var width: Int = 1024
    var height: Int = 1024
    var pageIndex: Int = 0
    // Normalized crop in top-left image coordinates: x, y in [0, 1], w, h in (0, 1]
    var cropX: Double = 0.0
    var cropY: Double = 0.0
    var cropW: Double = 1.0
    var cropH: Double = 1.0
    var usePDFKit: Bool = true
    var warmup: Int = 0
    var repeats: Int = 1
}

func parseArgs() -> Config {
    var cfg = Config()
    let args = CommandLine.arguments
    var i = 1
    while i < args.count {
        let a = args[i]
        switch a {
        case "--input", "-i":
            i += 1; cfg.inputPath = args[i]
        case "--output", "-o":
            i += 1; cfg.outputPath = args[i]
        case "--width", "-w":
            i += 1; cfg.width = Int(args[i]) ?? 1024
        case "--height", "-h":
            i += 1; cfg.height = Int(args[i]) ?? 1024
        case "--page", "-p":
            i += 1; cfg.pageIndex = Int(args[i]) ?? 0
        case "--crop":
            cfg.cropX = Double(args[i + 1]) ?? 0.0
            cfg.cropY = Double(args[i + 2]) ?? 0.0
            cfg.cropW = Double(args[i + 3]) ?? 1.0
            cfg.cropH = Double(args[i + 4]) ?? 1.0
            i += 4
        case "--cg-direct":
            cfg.usePDFKit = false
        case "--warmup":
            i += 1; cfg.warmup = Int(args[i]) ?? 0
        case "--repeats":
            i += 1; cfg.repeats = Int(args[i]) ?? 1
        default:
            if cfg.inputPath.isEmpty {
                cfg.inputPath = a
            } else if cfg.outputPath.isEmpty {
                cfg.outputPath = a
            }
        }
        i += 1
    }
    if cfg.inputPath.isEmpty || cfg.outputPath.isEmpty {
        fputs("Usage: render_coregraphics -i <in.pdf> -o <out.png> [-w 1024] [-h 1024] [--crop x y w h] [--page 0] [--repeats 1]\n", stderr)
        exit(2)
    }
    return cfg
}

let cfg = parseArgs()
let url = URL(fileURLWithPath: cfg.inputPath)

guard let probeDoc = PDFDocument(url: url),
      let probePage = probeDoc.page(at: cfg.pageIndex) else {
    fputs("Error: could not open PDF or page \(cfg.pageIndex) at \(cfg.inputPath)\n", stderr)
    exit(1)
}

let mediaBox = probePage.bounds(for: .mediaBox)
let colorSpace = CGColorSpaceCreateDeviceRGB()
let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

func renderOnce() -> (CGImage, Double) {
    // Open a fresh PDFDocument/CGPDFDocument per repeat so PDFKit cannot return a cached page backing.
    guard let pdfDoc = PDFDocument(url: url),
          let pdfPage = pdfDoc.page(at: cfg.pageIndex),
          let cgDoc = CGPDFDocument(url as CFURL),
          let cgPage = cgDoc.page(at: cfg.pageIndex + 1) else {
        fputs("Error: failed to reopen PDF at \(cfg.inputPath)\n", stderr)
        exit(1)
    }

    guard let ctx = CGContext(
        data: nil,
        width: cfg.width,
        height: cfg.height,
        bitsPerComponent: 8,
        bytesPerRow: cfg.width * 4,
        space: colorSpace,
        bitmapInfo: bitmapInfo
    ) else {
        fputs("Error: failed to create CGContext\n", stderr)
        exit(1)
    }

    ctx.setFillColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
    ctx.fill(CGRect(x: 0, y: 0, width: cfg.width, height: cfg.height))

    let pdfCropX = mediaBox.minX + CGFloat(cfg.cropX) * mediaBox.width
    let pdfCropY = mediaBox.minY + CGFloat(1.0 - cfg.cropY - cfg.cropH) * mediaBox.height
    let pdfCropW = CGFloat(cfg.cropW) * mediaBox.width
    let pdfCropH = CGFloat(cfg.cropH) * mediaBox.height

    let scaleX = CGFloat(cfg.width) / pdfCropW
    let scaleY = CGFloat(cfg.height) / pdfCropH

    ctx.saveGState()
    ctx.scaleBy(x: scaleX, y: scaleY)
    ctx.translateBy(x: -pdfCropX, y: -pdfCropY)

    let t0 = CFAbsoluteTimeGetCurrent()
    if cfg.usePDFKit {
        pdfPage.draw(with: .mediaBox, to: ctx)
    } else {
        ctx.drawPDFPage(cgPage)
    }
    let dt = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    ctx.restoreGState()

    guard let img = ctx.makeImage() else {
        fputs("Error: makeImage() failed\n", stderr)
        exit(1)
    }
    return (img, dt)
}

for _ in 0..<cfg.warmup {
    _ = renderOnce()
}

var timesMs: [Double] = []
var finalImage: CGImage? = nil
for _ in 0..<max(1, cfg.repeats) {
    let (img, dt) = renderOnce()
    timesMs.append(dt)
    finalImage = img
}

let outURL = URL(fileURLWithPath: cfg.outputPath)
guard let img = finalImage,
      let dest = CGImageDestinationCreateWithURL(outURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
    fputs("Error: failed to create PNG destination \(cfg.outputPath)\n", stderr)
    exit(1)
}
CGImageDestinationAddImage(dest, img, nil)
if !CGImageDestinationFinalize(dest) {
    fputs("Error: failed to write PNG \(cfg.outputPath)\n", stderr)
    exit(1)
}

let sorted = timesMs.sorted()
let medianMs = sorted[sorted.count / 2]
let minMs = sorted.first ?? 0.0
let maxMs = sorted.last ?? 0.0

print(String(
    format: "{\"engine\":\"Apple CoreGraphics (PDFKit)\",\"width\":%d,\"height\":%d,\"crop\":[%.6f,%.6f,%.6f,%.6f],\"median_ms\":%.2f,\"min_ms\":%.2f,\"max_ms\":%.2f,\"repeats\":%d}",
    cfg.width, cfg.height, cfg.cropX, cfg.cropY, cfg.cropW, cfg.cropH, medianMs, minMs, maxMs, timesMs.count
))
