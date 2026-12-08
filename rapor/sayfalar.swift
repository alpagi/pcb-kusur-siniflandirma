// PDF sayfalarini PNG'ye cevirir (yalnizca macOS; rapor gozle denetimi icin).
// Kullanim: swift rapor/sayfalar.swift <pdf> <cikti_klasoru> [olcek]
import AppKit
import PDFKit

let a = CommandLine.arguments
guard a.count >= 3, let doc = PDFDocument(url: URL(fileURLWithPath: a[1])) else {
    print("Kullanim: swift rapor/sayfalar.swift <pdf> <klasor> [olcek]"); exit(1)
}
let olcek = a.count > 3 ? CGFloat(Double(a[3]) ?? 1.5) : 1.5
let klasor = URL(fileURLWithPath: a[2])
try? FileManager.default.createDirectory(at: klasor, withIntermediateDirectories: true)
for i in 0..<doc.pageCount {
    let sayfa = doc.page(at: i)!
    let r = sayfa.bounds(for: .mediaBox)
    let img = sayfa.thumbnail(of: NSSize(width: r.width * olcek, height: r.height * olcek), for: .mediaBox)
    let png = NSBitmapImageRep(data: img.tiffRepresentation!)!.representation(using: .png, properties: [:])!
    try! png.write(to: klasor.appendingPathComponent(String(format: "sayfa_%02d.png", i + 1)))
}
print("\(doc.pageCount) sayfa yazildi: \(klasor.path)")
