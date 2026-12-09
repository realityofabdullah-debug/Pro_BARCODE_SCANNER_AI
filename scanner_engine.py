import io
import os
import re
import cv2
import fitz  # PyMuPDF
import requests
import numpy as np
from PIL import Image, ImageOps
from pyzbar.pyzbar import decode as pyzbar_decode
from google import genai
from google.genai import types

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False


# ==========================================
# 1. BARCODE FORMAT METADATA & CLASSIFIER
# ==========================================

BARCODE_DESCRIPTIONS = {
    "QRCODE": "2D QR Code (URL, Wi-Fi, Payment, vCard, Text)",
    "EAN13": "1D Retail Product Barcode (International EAN-13)",
    "EAN8": "1D Compact Retail Barcode (EAN-8)",
    "UPCA": "1D North American Retail Barcode (UPC-A)",
    "UPCE": "1D Compressed Retail Barcode (UPC-E)",
    "CODE128": "1D High-Density Logistics & Shipping Code (Code-128)",
    "CODE39": "1D Industrial & Inventory Code (Code-39)",
    "CODE93": "1D Compact Alphanumeric Industrial Code (Code-93)",
    "I25": "1D Warehouse & Carton Distribution Code (Interleaved 2 of 5)",
    "CODABAR": "1D Library, Blood Bank & Parcel Code (Codabar)",
    "DATAMATRIX": "2D Micro-Component & Pharmaceutical Code (Data Matrix)",
    "PDF417": "2D ID Card, Driver License & Boarding Pass Code (PDF417)",
    "AZTEC": "2D Transport & Ticketing Code (Aztec)",
}

_CACHED_YOLO_MODEL = None
_CACHED_YOLO_PATH = None


def _get_custom_yolo_model(model_path: str = "models/best.pt"):
    """Loads and caches the custom-trained YOLOv8 barcode localization model if available."""
    global _CACHED_YOLO_MODEL, _CACHED_YOLO_PATH
    if not YOLO_AVAILABLE or not model_path or not os.path.exists(model_path):
        return None
    if _CACHED_YOLO_MODEL is not None and _CACHED_YOLO_PATH == model_path:
        return _CACHED_YOLO_MODEL
    try:
        _CACHED_YOLO_MODEL = YOLO(model_path)
        _CACHED_YOLO_PATH = model_path
        return _CACHED_YOLO_MODEL
    except Exception:
        return None


def classify_decoded_payload(data: str, code_type: str) -> dict:
    """Identifies the semantic category of the scanned barcode/QR payload."""
    clean = data.strip()
    category = "Plain Text / Serial Number"
    action_hint = "Copy or export serial value"

    if re.match(r"^https?://", clean, re.IGNORECASE):
        category = "Web URL / Link"
        action_hint = "Open link in browser"
    elif clean.upper().startswith("WIFI:"):
        category = "Wi-Fi Network Credentials"
        action_hint = "Connect to wireless network"
    elif clean.upper().startswith("BEGIN:VCARD"):
        category = "Contact Card (vCard)"
        action_hint = "Save contact details"
    elif clean.upper().startswith("MATMSG:") or clean.upper().startswith("MAILTO:"):
        category = "Email Address / Message"
        action_hint = "Send email"
    elif clean.upper().startswith("SMSTO:") or clean.upper().startswith("TEL:"):
        category = "Phone / SMS Trigger"
        action_hint = "Dial or message number"
    elif clean.isdigit() and code_type in ("EAN13", "EAN8", "UPCA", "UPCE"):
        category = "Retail Product GTIN / SKU"
        action_hint = "Lookup product specifications & pricing"
    elif code_type in ("CODE128", "CODE39", "I25"):
        category = "Logistics / Tracking / Inventory ID"
        action_hint = "Track shipment or warehouse stock"

    return {
        "category": category,
        "format_detail": BARCODE_DESCRIPTIONS.get(code_type.upper(), f"Standard {code_type} Symbology"),
        "action_hint": action_hint,
    }


# ==========================================
# 2. MULTI-STAGE OPENCV + CUSTOM YOLO ENGINE
# ==========================================

def _preprocess_variants(pil_image: Image.Image) -> list:
    """Generates enhanced & rotated OpenCV variants to recover damaged/blurry barcodes."""
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb_arr = np.array(pil_image)
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    variants = [("Original RGB", bgr), ("Grayscale", gray)]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrast_gray = clahe.apply(gray)
    variants.append(("High Contrast CLAHE", contrast_gray))

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(contrast_gray, -1, sharpen_kernel)
    variants.append(("Sharpened", sharpened))

    _, otsu = cv2.threshold(contrast_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("Otsu Binary", otsu))

    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    variants.append(("Adaptive Shadow Removal", adaptive))

    variants.append(("Rotated 90°", cv2.rotate(contrast_gray, cv2.ROTATE_90_CLOCKWISE)))
    variants.append(("Rotated 180°", cv2.rotate(contrast_gray, cv2.ROTATE_180)))
    variants.append(("Rotated 270°", cv2.rotate(contrast_gray, cv2.ROTATE_90_COUNTERCLOCKWISE)))

    return variants


def _extract_yolo_crops(pil_image: Image.Image, model_path: str, conf_threshold: float = 0.35) -> list:
    """Uses custom-trained YOLOv8 model to localize & zoom into small/distant barcodes."""
    model = _get_custom_yolo_model(model_path)
    if model is None:
        return []

    rgb_arr = np.array(pil_image.convert("RGB"))
    h, w, _ = rgb_arr.shape
    crops = []

    try:
        preds = model.predict(source=rgb_arr, conf=conf_threshold, verbose=False)
        for res in preds:
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                pad_x = int((x2 - x1) * 0.15) + 12
                pad_y = int((y2 - y1) * 0.15) + 12
                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                crop_arr = rgb_arr[cy1:cy2, cx1:cx2]
                if crop_arr.size > 0:
                    crop_pil = Image.fromarray(crop_arr)
                    # Upscale small crops for crisp 1D bar separation
                    if crop_pil.width < 320:
                        scale = 2
                        crop_pil = crop_pil.resize((crop_pil.width * scale, crop_pil.height * scale), Image.LANCZOS)
                    crops.append((f"Custom YOLO Crop ({conf*100:.0f}%)", crop_pil, (cx1, cy1, cx2 - cx1, cy2 - cy1)))
    except Exception:
        pass

    return crops


def _draw_bounding_boxes(pil_image: Image.Image, detections: list) -> bytes:
    """Draws high-contrast neon green bounding boxes and labels on detected codes."""
    img_cv = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)

    for idx, det in enumerate(detections, start=1):
        rect = det.get("rect")
        if not rect:
            continue
        x, y, w, h = rect
        cv2.rectangle(img_cv, (x, y), (x + w, y + h), (16, 185, 129), 3)
        label = f"#{idx} {det['type']}"
        cv2.rectangle(img_cv, (x, max(0, y - 26)), (x + len(label) * 11 + 10, y), (16, 185, 129), -1)
        cv2.putText(
            img_cv,
            label,
            (x + 5, max(18, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    rgb_out = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(rgb_out)
    buf = io.BytesIO()
    out_pil.save(buf, format="PNG")
    return buf.getvalue()


def scan_image_bytes(
    image_bytes: bytes,
    source_name: str = "Uploaded Image",
    page_num: int = 1,
    yolo_model_path: str = "models/best.pt",
    yolo_conf: float = 0.35,
) -> dict:
    """
    Hybrid AI Decoder:
    1. Runs custom-trained YOLOv8 localization crops (if model is available)
    2. Runs full-frame multi-angle OpenCV recovery & Pyzbar decoding
    """
    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")

    seen_keys = set()
    results = []

    # Stage 1: Custom Trained YOLO Region Crops
    yolo_crops = _extract_yolo_crops(pil_img, model_path=yolo_model_path, conf_threshold=yolo_conf)
    for crop_label, crop_pil, crop_rect in yolo_crops:
        for pass_name, img_variant in _preprocess_variants(crop_pil)[:4]:
            for obj in pyzbar_decode(img_variant):
                raw_data = obj.data.decode("utf-8", errors="replace").strip()
                code_type = obj.type.upper()
                unique_key = (code_type, raw_data)
                if unique_key in seen_keys:
                    continue
                seen_keys.add(unique_key)
                meta = classify_decoded_payload(raw_data, code_type)
                results.append({
                    "source": source_name,
                    "page": page_num,
                    "type": code_type,
                    "data": raw_data,
                    "category": meta["category"],
                    "format_detail": meta["format_detail"],
                    "action_hint": meta["action_hint"],
                    "recovery_pass": f"{crop_label} -> {pass_name}",
                    "rect": crop_rect,
                })

    # Stage 2: Full-Frame Multi-Stage OpenCV + Pyzbar Passes
    variants = _preprocess_variants(pil_img)
    for pass_name, img_variant in variants:
        decoded_objs = pyzbar_decode(img_variant)
        for obj in decoded_objs:
            raw_data = obj.data.decode("utf-8", errors="replace").strip()
            code_type = obj.type.upper()
            unique_key = (code_type, raw_data)

            if unique_key in seen_keys:
                continue
            seen_keys.add(unique_key)

            meta = classify_decoded_payload(raw_data, code_type)
            rect_tuple = None
            if pass_name in ("Original RGB", "Grayscale"):
                rect_tuple = (obj.rect.left, obj.rect.top, obj.rect.width, obj.rect.height)

            results.append({
                "source": source_name,
                "page": page_num,
                "type": code_type,
                "data": raw_data,
                "category": meta["category"],
                "format_detail": meta["format_detail"],
                "action_hint": meta["action_hint"],
                "recovery_pass": pass_name,
                "rect": rect_tuple,
            })

    annotated_bytes = _draw_bounding_boxes(pil_img, results) if results else image_bytes
    return {
        "detections": results,
        "annotated_image": annotated_bytes,
    }


# ==========================================
# 3. AUTOMATIC MULTI-PAGE PDF DOCUMENT SCANNER
# ==========================================

def scan_pdf_document(
    pdf_bytes: bytes,
    filename: str = "Document.pdf",
    dpi: int = 250,
    yolo_model_path: str = "models/best.pt",
    yolo_conf: float = 0.35,
) -> dict:
    """Automatically scans every page of a PDF for barcodes/QR codes and extracts text."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    all_detections = []
    annotated_pages = []
    full_text_pages = []

    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for page_idx in range(total_pages):
        page = doc[page_idx]
        page_num = page_idx + 1

        txt = page.get_text("text").strip()
        if txt:
            full_text_pages.append(f"--- Page {page_num} ---\n{txt}")

        pix = page.get_pixmap(matrix=mat, alpha=False)
        page_img_bytes = pix.tobytes("png")

        scan_res = scan_image_bytes(
            page_img_bytes,
            source_name=filename,
            page_num=page_num,
            yolo_model_path=yolo_model_path,
            yolo_conf=yolo_conf,
        )
        if scan_res["detections"]:
            all_detections.extend(scan_res["detections"])
            annotated_pages.append({
                "page": page_num,
                "image_bytes": scan_res["annotated_image"],
                "count": len(scan_res["detections"]),
            })

    doc.close()
    return {
        "total_pages": total_pages,
        "detections": all_detections,
        "annotated_pages": annotated_pages,
        "extracted_text": "\n\n".join(full_text_pages),
    }


# ==========================================
# 4. WEB URL / DIRECT LINK FETCHER
# ==========================================

def fetch_and_scan_url(url: str, yolo_model_path: str = "models/best.pt", yolo_conf: float = 0.35) -> dict:
    """Fetches a remote image or PDF from URL and scans it automatically."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url.strip(), headers=headers, timeout=20)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "").lower()
    clean_name = url.split("/")[-1].split("?")[0] or "Web_Scan_Item"

    if "pdf" in content_type or clean_name.lower().endswith(".pdf"):
        pdf_res = scan_pdf_document(resp.content, filename=clean_name, yolo_model_path=yolo_model_path, yolo_conf=yolo_conf)
        return {
            "mode": "pdf",
            "filename": clean_name,
            "detections": pdf_res["detections"],
            "annotated_pages": pdf_res["annotated_pages"],
            "extracted_text": pdf_res["extracted_text"],
        }
    else:
        img_res = scan_image_bytes(resp.content, source_name=clean_name, page_num=1, yolo_model_path=yolo_model_path, yolo_conf=yolo_conf)
        return {
            "mode": "image",
            "filename": clean_name,
            "detections": img_res["detections"],
            "annotated_image": img_res["annotated_image"],
            "extracted_text": "",
        }


# ==========================================
# 5. AI VISION OCR & SMART BARCODE INSPECTOR
# ==========================================

def ai_ocr_and_inspect(api_key: str, image_bytes: bytes = None, barcode_data: str = "", code_type: str = "") -> str:
    """Uses Google Gemini Vision/AI for document OCR and barcode payload analysis."""
    if not api_key or not api_key.strip():
        return "⚠️ Please enter your Google Gemini API Key inside Settings (⚙️) to unlock AI Vision OCR & Smart Product/Data Inspector."

    client = genai.Client(api_key=api_key.strip())

    if image_bytes:
        prompt = (
            "You are an enterprise Document OCR & Barcode Intelligence Assistant. "
            "1) Extract ALL visible text, serial numbers, product names, prices, dates, and batch codes cleanly from this image. "
            "2) If any barcode or QR code data is provided below, explain what standard/format it is and summarize its meaning.\n"
            f"Detected Barcode Type: {code_type or 'None'}\n"
            f"Detected Barcode Value: {barcode_data or 'None'}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                prompt,
            ],
        )
        return response.text

    prompt = (
        f"Analyze this scanned barcode/QR payload in detail:\n"
        f"- Symbology/Type: {code_type}\n"
        f"- Decoded Value: {barcode_data}\n"
        "Provide: 1) Data structure breakdown, 2) Likely industry/product use-case, and 3) Security/safety check (if URL or payment string)."
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text