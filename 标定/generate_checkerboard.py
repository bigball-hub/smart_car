"""生成 10×7 方格（9×6 内角点）、每格 25 mm 的 A4 横向标定板。"""
from pathlib import Path
from PIL import Image, ImageDraw

COLS, ROWS = 10, 7
SQUARE_MM = 25
PAGE_W, PAGE_H = 297, 210  # A4 横向，单位 mm
DPI = 300
OUT = Path(__file__).resolve().parent / "calibration_board"


def main():
    OUT.mkdir(exist_ok=True)
    x0 = (PAGE_W - COLS * SQUARE_MM) / 2
    y0 = (PAGE_H - ROWS * SQUARE_MM) / 2
    black = [(x0 + c * SQUARE_MM, y0 + r * SQUARE_MM)
             for r in range(ROWS) for c in range(COLS) if (r + c) % 2 == 0]
    stem = OUT / "checkerboard_10x7_25mm"

    # SVG：使用毫米指定页面尺寸，保留矢量方格。
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W}mm" height="{PAGE_H}mm" viewBox="0 0 {PAGE_W} {PAGE_H}">',
           '<rect width="100%" height="100%" fill="white"/>']
    svg += [f'<rect x="{x}" y="{y}" width="{SQUARE_MM}" height="{SQUARE_MM}" fill="black"/>' for x, y in black]
    stem.with_suffix(".svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")

    # PNG：300 DPI 预览/打印副本，按共享边界取整避免产生缝隙。
    px = lambda mm: round(mm * DPI / 25.4)
    image = Image.new("RGB", (px(PAGE_W), px(PAGE_H)), "white")
    draw = ImageDraw.Draw(image)
    for x, y in black:
        draw.rectangle((px(x), px(y), px(x + SQUARE_MM) - 1, px(y + SQUARE_MM) - 1), fill="black")
    image.save(stem.with_suffix(".png"), dpi=(DPI, DPI))

    # PDF：简单矢量矩形，不需要额外 PDF 库；页面单位是 1/72 英寸。
    pt = lambda mm: mm * 72 / 25.4
    commands = ["0 g"]
    for x, y in black:
        commands.append(f"{pt(x):.6f} {pt(PAGE_H-y-SQUARE_MM):.6f} {pt(SQUARE_MM):.6f} {pt(SQUARE_MM):.6f} re f")
    stream = "\n".join(commands).encode("ascii")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pt(PAGE_W):.6f} {pt(PAGE_H):.6f}] /Resources << >> /Contents 4 0 R >>".encode("ascii"),
               f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(b"xref\n0 5\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    stem.with_suffix(".pdf").write_bytes(pdf)
    print(f"Saved PNG, SVG, PDF: {stem}")
    print("Squares: 10 x 7; inner corners: 9 x 6; square size: 25 mm")


if __name__ == "__main__":
    main()
