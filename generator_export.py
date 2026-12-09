import io
import csv
import json
from datetime import datetime
import fitz  # PyMuPDF
import qrcode
from qrcode.constants import ERROR_CORRECT_H
import barcode
from barcode.writer import ImageWriter
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment


def generate_qr_code_bytes(
    payload: str,
    fill_color: str = "#0F172A",
    back_color: str = "#FFFFFF",
    box_size: int = 12,
    border: int = 4,
) -> bytes:
    """Generates a crisp, high-error-correction PNG QR code."""
    if not payload or not payload.strip():
        raise ValueError("QR Code payload cannot be empty.")

    qr = qrcode.QRCode(
        version=None,
        error_correction=ERROR_CORRECT_H,
        box_size=box_size,
        border=border,
    )
    qr.add_data(payload.strip())
    qr.make(fit=True)

    img = qr.make_image(fill_color=fill_color, back_color=back_color).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_1d_barcode_bytes(
    payload: str,
    symbology: str = "code128",
    write_text: bool = True,
) -> bytes:
    """Generates a high-resolution 1D barcode PNG (Code128, EAN13, EAN8, UPCA, Code39, ISBN13)."""
    clean = payload.strip()
    if not clean:
        raise ValueError("Barcode value cannot be empty.")

    fmt = symbology.lower()
    if fmt == "ean13" and (not clean.isdigit() or len(clean) not in (12, 13)):
        raise ValueError("EAN-13 requires exactly 12 or 13 numeric digits.")
    if fmt == "ean8" and (not clean.isdigit() or len(clean) not in (7, 8)):
        raise ValueError("EAN-8 requires exactly 7 or 8 numeric digits.")
    if fmt == "upca" and (not clean.isdigit() or len(clean) not in (11, 12)):
        raise ValueError("UPC-A requires exactly 11 or 12 numeric digits.")
    if fmt == "isbn13" and (not clean.isdigit() or len(clean) not in (12, 13) or not clean.startswith(("978", "979"))):
        raise ValueError("ISBN-13 requires 12 or 13 digits starting with 978 or 979.")

    barcode_cls = barcode.get_barcode_class(fmt)
    writer = ImageWriter()
    writer_options = {
        "module_width": 0.4,
        "module_height": 18.0,
        "quiet_zone": 6.5,
        "font_size": 12,
        "text_distance": 5.0,
        "write_text": write_text,
        "background": "white",
        "foreground": "black",
    }

    code_obj = barcode_cls(clean, writer=writer)
    buf = io.BytesIO()
    code_obj.write(buf, options=writer_options)
    return buf.getvalue()


def export_scans_to_csv(records: list) -> bytes:
    output = io.StringIO()
    fieldnames = ["scan_id", "timestamp", "source", "page", "type", "category", "data", "recovery_pass"]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in records:
        writer.writerow(row)
    return output.getvalue().encode("utf-8-sig")


def export_scans_to_json(records: list) -> bytes:
    clean_records = [
        {
            "scan_id": r.get("scan_id"),
            "timestamp": r.get("timestamp"),
            "source": r.get("source"),
            "page": r.get("page"),
            "type": r.get("type"),
            "category": r.get("category"),
            "data": r.get("data"),
            "recovery_pass": r.get("recovery_pass"),
        }
        for r in records
    ]
    return json.dumps(clean_records, indent=2, ensure_ascii=False).encode("utf-8")


def export_scans_to_excel(records: list) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Barcode Scan Log"

    headers = ["Scan ID", "Timestamp", "Source File / Mode", "Page", "Symbology Type", "Category", "Decoded Data / Value", "Recovery Engine Pass"]
    ws.append(headers)

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r in records:
        ws.append([
            r.get("scan_id", ""),
            r.get("timestamp", ""),
            r.get("source", ""),
            r.get("page", 1),
            r.get("type", ""),
            r.get("category", ""),
            r.get("data", ""),
            r.get("recovery_pass", ""),
        ])

    col_widths = [10, 22, 26, 8, 16, 26, 45, 22]
    for i, width in enumerate(col_widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = width

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_scans_to_pdf_report(records: list, workspace_title: str = "Pro Barcode & Smart Scanner AI") -> bytes:
    doc = fitz.open()
    page_w, page_h = 595, 842
    margin = 40

    def _new_page(page_number: int):
        p = doc.new_page(width=page_w, height=page_h)
        p.draw_rect(fitz.Rect(0, 0, page_w, 65), color=(0.06, 0.09, 0.16), fill=(0.06, 0.09, 0.16))
        p.insert_text((margin, 32), f"{workspace_title} — Scan Audit Report", fontsize=15, fontname="helv", color=(1, 1, 1))
        p.insert_text(
            (margin, 50),
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   |   Total Records: {len(records)}   |   Page {page_number}",
            fontsize=9,
            fontname="helv",
            color=(0.8, 0.85, 0.95),
        )
        return p

    page_num = 1
    page = _new_page(page_num)
    y = 90

    for idx, r in enumerate(records, start=1):
        if y > page_h - 110:
            page_num += 1
            page = _new_page(page_num)
            y = 90

        card_rect = fitz.Rect(margin, y, page_w - margin, y + 76)
        page.draw_rect(card_rect, color=(0.8, 0.84, 0.9), fill=(0.97, 0.98, 1.0), width=0.8)

        title_line = f"#{idx}  [{r.get('type', 'CODE')}]  —  {r.get('category', 'Detected Item')}"
        meta_line = f"Source: {r.get('source', 'N/A')} (Page {r.get('page', 1)})   |   Time: {r.get('timestamp', '')}"
        val_text = str(r.get("data", ""))
        if len(val_text) > 85:
            val_text = val_text[:82] + "..."

        page.insert_text((margin + 10, y + 20), title_line, fontsize=11, fontname="helv", color=(0.06, 0.15, 0.35))
        page.insert_text((margin + 10, y + 38), meta_line, fontsize=8.5, fontname="helv", color=(0.35, 0.4, 0.5))
        page.insert_text((margin + 10, y + 58), f"Value: {val_text}", fontsize=10, fontname="helv", color=(0.05, 0.05, 0.05))

        y += 88

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()