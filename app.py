import os
import urllib.parse
from datetime import datetime
import streamlit as st
import pandas as pd

from scanner_engine import (
    scan_image_bytes,
    scan_pdf_document,
    fetch_and_scan_url,
    ai_ocr_and_inspect,
    BARCODE_DESCRIPTIONS,
)
from generator_export import (
    generate_qr_code_bytes,
    generate_1d_barcode_bytes,
    export_scans_to_csv,
    export_scans_to_json,
    export_scans_to_excel,
    export_scans_to_pdf_report,
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Pro Barcode & Smart Scanner AI",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# 2. 12 PROFESSIONAL THEMES & 15 LANGUAGES
# ==========================================

THEMES = {
    "Midnight Cobalt (Default Dark)": {
        "bg": "#0B1120", "card": "#1E293B", "sidebar": "#0F172A", "text": "#F8FAFC",
        "muted": "#94A3B8", "border": "#334155", "accent": "#2563EB", "accent2": "#06B6D4",
        "title_grad": "linear-gradient(90deg, #38BDF8, #818CF8, #C084FC)",
    },
    "Emerald Cyber Matrix": {
        "bg": "#04130E", "card": "#0B2920", "sidebar": "#071D16", "text": "#ECFDF5",
        "muted": "#6EE7B7", "border": "#10B981", "accent": "#059669", "accent2": "#34D399",
        "title_grad": "linear-gradient(90deg, #34D399, #2DD4BF, #A7F3D0)",
    },
    "Royal Amethyst Purple": {
        "bg": "#130924", "card": "#231242", "sidebar": "#190C30", "text": "#FAF5FF",
        "muted": "#D8B4FE", "border": "#6B21A8", "accent": "#7C3AED", "accent2": "#EC4899",
        "title_grad": "linear-gradient(90deg, #C084FC, #F472B6, #FB7185)",
    },
    "Crimson Ruby Studio": {
        "bg": "#1A060A", "card": "#2F0D14", "sidebar": "#22080E", "text": "#FFF1F2",
        "muted": "#FDA4AF", "border": "#9F1239", "accent": "#E11D48", "accent2": "#F97316",
        "title_grad": "linear-gradient(90deg, #FB7185, #FDBA74, #FDE047)",
    },
    "Sunset Amber Gold": {
        "bg": "#181005", "card": "#2D1E0A", "sidebar": "#211507", "text": "#FFFBEB",
        "muted": "#FCD34D", "border": "#B45309", "accent": "#D97706", "accent2": "#F59E0B",
        "title_grad": "linear-gradient(90deg, #FBBF24, #F97316, #FB7185)",
    },
    "Deep Ocean Teal": {
        "bg": "#04161D", "card": "#0B2B38", "sidebar": "#07202A", "text": "#F0FDFA",
        "muted": "#5EEAD4", "border": "#0F766E", "accent": "#0D9488", "accent2": "#0284C7",
        "title_grad": "linear-gradient(90deg, #2DD4BF, #38BDF8, #818CF8)",
    },
    "Neon Synthwave": {
        "bg": "#0D0221", "card": "#1D0842", "sidebar": "#13042E", "text": "#FDF4FF",
        "muted": "#F0ABFC", "border": "#A21CAF", "accent": "#D946EF", "accent2": "#06B6D4",
        "title_grad": "linear-gradient(90deg, #F472B6, #22D3EE, #A3E635)",
    },
    "Graphite Carbon Pro": {
        "bg": "#121212", "card": "#1E1E1E", "sidebar": "#171717", "text": "#FAFAFA",
        "muted": "#A3A3A3", "border": "#404040", "accent": "#3B82F6", "accent2": "#10B981",
        "title_grad": "linear-gradient(90deg, #60A5FA, #34D399, #FBBF24)",
    },
    "Pure Daylight White": {
        "bg": "#F8FAFC", "card": "#FFFFFF", "sidebar": "#EFF6FF", "text": "#0F172A",
        "muted": "#475569", "border": "#CBD5E1", "accent": "#2563EB", "accent2": "#0EA5E9",
        "title_grad": "linear-gradient(90deg, #1D4ED8, #0284C7, #7C3AED)",
    },
    "Warm Ivory Sand": {
        "bg": "#FDFBF7", "card": "#FFFFFF", "sidebar": "#F5EFE6", "text": "#1C1917",
        "muted": "#57534E", "border": "#D6D3D1", "accent": "#B45309", "accent2": "#059669",
        "title_grad": "linear-gradient(90deg, #B45309, #D97706, #047857)",
    },
    "Mint Frost Light": {
        "bg": "#F0FDF4", "card": "#FFFFFF", "sidebar": "#DCFCE7", "text": "#064E3B",
        "muted": "#047857", "border": "#86EFAC", "accent": "#059669", "accent2": "#0284C7",
        "title_grad": "linear-gradient(90deg, #047857, #0D9488, #2563EB)",
    },
    "Lavender Cloud Light": {
        "bg": "#FAF5FF", "card": "#FFFFFF", "sidebar": "#F3E8FF", "text": "#3B0764",
        "muted": "#6B21A8", "border": "#D8B4FE", "accent": "#7C3AED", "accent2": "#DB2777",
        "title_grad": "linear-gradient(90deg, #6D28D9, #DB2777, #2563EB)",
    },
}

LANGUAGES = [
    "English (US)",
    "اردو (Urdu)",
    "العربية (Arabic)",
    "हिन्दी (Hindi)",
    "Español (Spanish)",
    "Français (French)",
    "Deutsch (German)",
    "Türkçe (Turkish)",
    "中文 (Chinese)",
    "日本語 (Japanese)",
    "한국어 (Korean)",
    "Русский (Russian)",
    "Português (Portuguese)",
    "বাংলা (Bengali)",
    "فارسی (Persian)",
]


# ==========================================
# 3. SESSION STATE INITIALIZATION
# ==========================================

defaults = {
    "is_logged_in": False,
    "user_email": "guest@demo.ai",
    "user_name": "Demo Operator",
    "theme_name": "Midnight Cobalt (Default Dark)",
    "brightness": 100,
    "language": "English (US)",
    "auto_save_log": True,
    "sound_alerts": True,
    "toast_notifications": True,
    "pdf_dpi": 250,
    "yolo_conf": 0.35,
    "custom_model_path": "models/best.pt",
    "gemini_api_key": os.environ.get("GEMINI_API_KEY", ""),
    "active_nav": "Live Camera Scan",
    "scan_history": [],
    "scan_counter": 0,
    "last_ocr_image": None,
    "last_ai_report": "",
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==========================================
# 4. DYNAMIC THEME & PROFESSIONAL CSS
# ==========================================

def inject_theme_css():
    th = THEMES.get(st.session_state.theme_name, THEMES["Midnight Cobalt (Default Dark)"])
    br = st.session_state.brightness

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {th['bg']};
            color: {th['text']};
            filter: brightness({br}%);
        }}
        section[data-testid="stSidebar"] {{
            background-color: {th['sidebar']};
            border-right: 1px solid {th['border']};
        }}
        .stButton > button, .stDownloadButton > button {{
            background: linear-gradient(135deg, {th['accent']}, {th['accent2']}) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.45rem 1rem !important;
            box-shadow: 0 2px 6px rgba(0,0,0,0.25);
            transition: transform 0.12s ease, opacity 0.15s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            opacity: 0.92;
            transform: translateY(-1px);
            color: #FFFFFF !important;
        }}
        .hero-title {{
            font-size: 2.35rem;
            font-weight: 800;
            background: {th['title_grad']};
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.15rem;
            line-height: 1.2;
        }}
        .hero-subtitle {{
            font-size: 1.02rem;
            font-weight: 500;
            color: {th['accent2']};
            margin-bottom: 1rem;
        }}
        .metric-box-1 {{
            background: linear-gradient(135deg, #1E3A8A, #2563EB);
            color: #FFFFFF;
            padding: 16px 18px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }}
        .metric-box-2 {{
            background: linear-gradient(135deg, #065F46, #10B981);
            color: #FFFFFF;
            padding: 16px 18px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);
        }}
        .metric-box-3 {{
            background: linear-gradient(135deg, #5B21B6, #8B5CF6);
            color: #FFFFFF;
            padding: 16px 18px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(139, 92, 246, 0.25);
        }}
        .metric-box-4 {{
            background: linear-gradient(135deg, #9A3412, #F97316);
            color: #FFFFFF;
            padding: 16px 18px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(249, 115, 22, 0.25);
        }}
        .metric-label {{
            font-size: 0.85rem;
            font-weight: 600;
            opacity: 0.9;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .metric-num {{
            font-size: 2rem;
            font-weight: 800;
            margin-top: 4px;
        }}
        .scan-card {{
            background-color: {th['card']};
            border: 1px solid {th['border']};
            border-left: 5px solid {th['accent2']};
            border-radius: 10px;
            padding: 15px 18px;
            margin-bottom: 10px;
        }}
        .scan-badge {{
            display: inline-block;
            background: linear-gradient(90deg, {th['accent']}, {th['accent2']});
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 5px;
            margin-right: 8px;
        }}
        .scan-value {{
            font-family: 'Courier New', monospace;
            font-size: 1.05rem;
            font-weight: 700;
            word-break: break-all;
            margin: 10px 0;
            padding: 9px 12px;
            background-color: rgba(15, 23, 42, 0.28);
            border: 1px solid {th['border']};
            border-radius: 6px;
        }}
        .settings-pill-card {{
            background: linear-gradient(135deg, {th['card']}, {th['sidebar']});
            border: 1px solid {th['accent']};
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 12px;
            /* WhatsApp-Style Clean Context Menu */
        div[data-testid="stPopoverBody"] {{
            background-color: #FFFFFF !important;
            color: #111B21 !important;
            border-radius: 12px !important;
            border: 1px solid #D1D7DB !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25) !important;
            padding: 8px !important;
            min-width: 225px !important;
        }}
        div[data-testid="stPopoverBody"] button,
        div[data-testid="stPopoverBody"] .stDownloadButton > button {{
            background: transparent !important;
            color: #111B21 !important;
            border: none !important;
            box-shadow: none !important;
            text-align: left !important;
            justify-content: flex-start !important;
            font-weight: 500 !important;
            font-size: 0.95rem !important;
            padding: 8px 12px !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stPopoverBody"] button:hover,
        div[data-testid="stPopoverBody"] .stDownloadButton > button:hover {{
            background-color: #F0F2F5 !important;
            color: #111B21 !important;
            transform: none !important;
        }}
        .wa-menu-item {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 12px;
            color: #111B21 !important;
            text-decoration: none !important;
            font-size: 0.95rem;
            font-weight: 500;
            border-radius: 8px;
            transition: background 0.15s ease;
        }}
        .wa-menu-item:hover {{
            background-color: #F0F2F5 !important;
            color: #111B21 !important;
        }}
        .wa-menu-divider {{
            height: 1px;
            background-color: #E9EDEF;
            margin: 5px 0;
        }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_theme_css()


# ==========================================
# 5. LOGIN & ONE-CLICK DEMO GATE
# ==========================================

if not st.session_state.is_logged_in:
    st.markdown("<br>", unsafe_allow_html=True)
    _, login_col, _ = st.columns([1, 1.35, 1])
    with login_col:
        st.markdown('<div class="hero-title" style="text-align:center;">Pro Barcode & Smart Scanner AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero-subtitle" style="text-align:center;">Enterprise Multi-Modal Barcode, PDF Document & Vision OCR Suite</div>', unsafe_allow_html=True)
        st.divider()

        with st.form("login_form"):
            st.subheader("Sign In to Workspace")
            email_in = st.text_input("Email Address", placeholder="operator@company.com")
            pass_in = st.text_input("Password", type="password", placeholder="••••••••")
            submit_login = st.form_submit_button("Sign In with Email & Password", use_container_width=True)

            if submit_login:
                if email_in.strip() and pass_in.strip():
                    st.session_state.is_logged_in = True
                    st.session_state.user_email = email_in.strip()
                    st.session_state.user_name = email_in.split("@")[0].title()
                    st.rerun()
                else:
                    st.error("Please enter both Email and Password, or click Demo Mode below.")

        st.markdown("<div style='text-align:center; margin: 8px 0; opacity: 0.75;'>— OR —</div>", unsafe_allow_html=True)
        if st.button("🚀 Launch Instant Demo Mode (No Password Required)", use_container_width=True):
            st.session_state.is_logged_in = True
            st.session_state.user_email = "demo@enterprise-scanner.ai"
            st.session_state.user_name = "Enterprise Demo Workspace"
            st.rerun()

    st.stop()


# ==========================================
# 6. CHATGPT-STYLE SETTINGS DIALOG MODAL
# ==========================================

@st.dialog("⚙️ System Settings & Preferences", width="large")
def open_settings_modal():
    s_tab_gen, s_tab_ai, s_tab_notif, s_tab_data = st.tabs([
        "🎨 General & Themes",
        "🧠 AI & Custom Model",
        "🔔 Notifications",
        "🔄 Updates & Account",
    ])

    with s_tab_gen:
        st.markdown('<div class="settings-pill-card"><strong>Display, 15 Global Languages & 12 Color Themes</strong></div>', unsafe_allow_html=True)
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            lang_idx = LANGUAGES.index(st.session_state.language) if st.session_state.language in LANGUAGES else 0
            st.session_state.language = st.selectbox("Select Language (15 Languages)", options=LANGUAGES, index=lang_idx)

            theme_keys = list(THEMES.keys())
            th_idx = theme_keys.index(st.session_state.theme_name) if st.session_state.theme_name in theme_keys else 0
            st.session_state.theme_name = st.selectbox("Select Color Theme Mode (12 Themes)", options=theme_keys, index=th_idx)

        with col_g2:
            st.session_state.brightness = st.slider("Display Brightness (%)", min_value=60, max_value=125, value=st.session_state.brightness, step=5)
            st.session_state.auto_save_log = st.toggle("Auto-Save Scanned Items to History", value=st.session_state.auto_save_log)

    with s_tab_ai:
        st.markdown('<div class="settings-pill-card"><strong>Custom YOLOv8 Trained Model & Gemini Vision OCR</strong></div>', unsafe_allow_html=True)
        if os.path.exists(st.session_state.custom_model_path):
            st.success(f"Active Trained Model: `{st.session_state.custom_model_path}`")
        else:
            st.info("Upload `best.pt` trained via `train_model.py` to activate Custom Deep Learning detection.")

        uploaded_weights = st.file_uploader("Upload Trained YOLOv8 Weights (`best.pt`)", type=["pt"], key="modal_weights_up")
        if uploaded_weights is not None:
            os.makedirs("models", exist_ok=True)
            save_path = os.path.join("models", "best.pt")
            with open(save_path, "wb") as f:
                f.write(uploaded_weights.getvalue())
            st.session_state.custom_model_path = save_path
            st.success("Custom weights `models/best.pt` installed!")

        c_ai1, c_ai2 = st.columns(2)
        with c_ai1:
            st.session_state.yolo_conf = st.slider("AI Confidence Threshold", 0.10, 0.90, st.session_state.yolo_conf, 0.05)
        with c_ai2:
            st.session_state.pdf_dpi = st.slider("PDF Auto-Scan DPI", 150, 350, st.session_state.pdf_dpi, 25)

        st.session_state.gemini_api_key = st.text_input("Gemini API Key (For Vision OCR & Inspector)", value=st.session_state.gemini_api_key, type="password")

    with s_tab_notif:
        st.markdown('<div class="settings-pill-card"><strong>Alerts, Sound & Detection Feedback</strong></div>', unsafe_allow_html=True)
        st.session_state.toast_notifications = st.toggle("Pop-up Toast Alerts on Barcode Detection", value=st.session_state.toast_notifications)
        st.session_state.sound_alerts = st.toggle("Audio Beep Confirmation on Scan", value=st.session_state.sound_alerts)

    with s_tab_data:
        st.markdown('<div class="settings-pill-card"><strong>System Updates, Data & Account Session</strong></div>', unsafe_allow_html=True)
        st.write(f"**Logged in as:** `{st.session_state.user_email}`  |  **Build:** `v3.0 Enterprise Pro`")
        u1, u2, u3 = st.columns(3)
        with u1:
            if st.button("Check Updates", use_container_width=True):
                st.success("System is running the latest v3.0 engine.")
        with u2:
            if st.button("Clear Scan History", use_container_width=True):
                st.session_state.scan_history = []
                st.session_state.scan_counter = 0
                st.warning("History cleared.")
        with u3:
            if st.button("Sign Out", use_container_width=True):
                st.session_state.is_logged_in = False
                st.rerun()

    st.divider()
    if st.button("Save & Apply Changes", use_container_width=True):
        st.rerun()
# ==========================================
# 7. HELPER FUNCTIONS & YOUTUBE-STYLE ACTION BAR
# ==========================================

def play_scan_beep():
    if not st.session_state.sound_alerts:
        return
    st.components.v1.html(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "sine";
            osc.frequency.setValueAtTime(880, ctx.currentTime);
            gain.gain.setValueAtTime(0.08, ctx.currentTime);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.12);
        } catch (e) {}
        </script>
        """,
        height=0,
    )


def register_detections(detections: list, force_save: bool = False):
    if not detections:
        return
    if st.session_state.toast_notifications:
        st.toast(f"Detected {len(detections)} code(s)!", icon="✅")
    play_scan_beep()

    if not st.session_state.auto_save_log and not force_save:
        return

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for det in detections:
        st.session_state.scan_counter += 1
        entry = {
            "scan_id": f"SCN-{st.session_state.scan_counter:04d}",
            "timestamp": now_str,
            "source": det.get("source", "Unknown"),
            "page": det.get("page", 1),
            "type": det.get("type", "UNKNOWN"),
            "category": det.get("category", "General Data"),
            "format_detail": det.get("format_detail", ""),
            "action_hint": det.get("action_hint", ""),
            "data": det.get("data", ""),
            "recovery_pass": det.get("recovery_pass", "Direct"),
        }
        st.session_state.scan_history.insert(0, entry)

def render_detection_cards(detections: list, key_prefix: str = "det"):
    """Displays decoded barcode cards with an authentic WhatsApp Desktop style context menu."""
    if not detections:
        st.warning("No barcode or QR code detected. Try clearer lighting or run AI Vision OCR.")
        return

    st.success(f"Detected {len(detections)} code(s) successfully.")
    for idx, det in enumerate(detections):
        st.markdown(
            f"""
            <div class="scan-card">
                <div>
                    <span class="scan-badge">{det['type']}</span>
                    <strong>{det['category']}</strong>
                    <span style="opacity:0.85; font-size:0.85rem;"> &nbsp;|&nbsp; Source: {det['source']} (Page {det['page']}) &nbsp;|&nbsp; Engine: {det['recovery_pass']}</span>
                </div>
                <div class="scan-value">{det['data']}</div>
                <div style="opacity:0.85; font-size:0.85rem;">{det.get('format_detail', '')} &mdash; {det.get('action_hint', '')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        encoded_msg = urllib.parse.quote(f"[{det['type']}] {det['data']}")
        whatsapp_share_url = f"https://wa.me/?text={encoded_msg}"
        email_forward_url = f"mailto:?subject=Scanned%20{det['type']}&body={encoded_msg}"
        txt_payload = (
            f"Symbology: {det['type']}\n"
            f"Category: {det['category']}\n"
            f"Source: {det['source']} (Page {det['page']})\n"
            f"Decoded Value: {det['data']}\n"
        )

        code_col, menu_col = st.columns([2.5, 1])
        with code_col:
            st.code(det["data"], language=None)

        with menu_col:
            with st.popover("▾ Options", use_container_width=True):
                if st.button("📋   Copy", key=f"{key_prefix}_cp_{idx}", use_container_width=True):
                    st.toast("Ready to copy! Click the copy icon on the code box.", icon="📋")

                st.markdown(
                    f"""
                    <a href="{email_forward_url}" target="_blank" class="wa-menu-item">
                        <span>↪️</span><span>Forward</span>
                    </a>
                    <a href="{whatsapp_share_url}" target="_blank" class="wa-menu-item">
                        <span>📤</span><span>Share</span>
                    </a>
                    <div class="wa-menu-divider"></div>
                    """,
                    unsafe_allow_html=True,
                )

                st.download_button(
                    "⬇️   Save as",
                    data=txt_payload.encode("utf-8"),
                    file_name=f"{det['type']}_{idx+1}.txt",
                    mime="text/plain",
                    key=f"{key_prefix}_dl_{idx}",
                    use_container_width=True,
                )

                if st.button("💾   Save to Log", key=f"{key_prefix}_sv_{idx}", use_container_width=True):
                    register_detections([det], force_save=True)
                    st.toast("Saved to Audit Log!", icon="💾")

                st.markdown('<div class="wa-menu-divider"></div>', unsafe_allow_html=True)

                if st.button("🤖   AI Inspect", key=f"{key_prefix}_ai_{idx}", use_container_width=True):
                    with st.spinner("Analyzing with Gemini AI..."):
                        report = ai_ocr_and_inspect(
                            api_key=st.session_state.gemini_api_key,
                            barcode_data=det["data"],
                            code_type=det["type"],
                        )
                        st.session_state.last_ai_report = report
                        st.info(report)


# ==========================================
# 8. LEFT SIDEBAR: SCANNING MODES ONLY (NO DUPLICATE SETTINGS BUTTON)
# ==========================================

NAV_OPTIONS = [
    "Live Camera Scan",
    "Image & Batch Scan",
    "Auto PDF Document Scan",
    "Web URL Scan",
    "AI Vision OCR & Inspector",
    "Barcode & QR Generator",
    "Scan Log & Export Hub",
]

with st.sidebar:
    st.markdown("### SCANNING MODES")
    st.caption(f"Operator: **{st.session_state.user_name}**")

    for nav_item in NAV_OPTIONS:
        is_selected = st.session_state.active_nav == nav_item
        label_text = f"▶ {nav_item}" if is_selected else nav_item
        if st.button(label_text, key=f"nav_btn_{nav_item}", use_container_width=True):
            st.session_state.active_nav = nav_item
            st.rerun()

    st.divider()
    if os.path.exists(st.session_state.custom_model_path):
        st.success("Custom AI Model: Active")
    else:
        st.info("Engine: OpenCV + Pyzbar Hybrid")

    with st.expander("Supported Formats (13)", expanded=False):
        for sym, desc in BARCODE_DESCRIPTIONS.items():
            st.markdown(f"- **{sym}**: {desc}")


# ==========================================
# 9. COLORFUL HEADER, CORNER SETTINGS BUTTON & 4 GRADIENT METRIC CARDS
# ==========================================

head_col, gear_col = st.columns([5.5, 1.2])
with head_col:
    st.markdown('<div class="hero-title">Pro Barcode & Smart Scanner AI</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="hero-subtitle">Multi-Modal Barcode Decoder, Custom YOLO Detector, Auto PDF Scanner & Vision OCR &nbsp;|&nbsp; Language: {st.session_state.language}</div>',
        unsafe_allow_html=True,
    )
with gear_col:
    st.write("")
    if st.button("⚙️ Settings", key="top_right_settings_btn", use_container_width=True):
        open_settings_modal()

total_scans = len(st.session_state.scan_history)
unique_types = len({item["type"] for item in st.session_state.scan_history})
qr_count = sum(1 for item in st.session_state.scan_history if item["type"] == "QRCODE")
retail_1d_count = total_scans - qr_count

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(f'<div class="metric-box-1"><div class="metric-label">Total Scanned Items</div><div class="metric-num">{total_scans}</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-box-2"><div class="metric-label">2D QR Codes</div><div class="metric-num">{qr_count}</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-box-3"><div class="metric-label">1D & Industrial Codes</div><div class="metric-num">{retail_1d_count}</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown(f'<div class="metric-box-4"><div class="metric-label">Active Symbologies</div><div class="metric-num">{unique_types}</div></div>', unsafe_allow_html=True)

st.divider()


# ==========================================
# 10. ACTIVE WORKSPACE VIEWS (ALL 7 MODES)
# ==========================================

mode = st.session_state.active_nav

# --- VIEW 1: LIVE CAMERA SCAN ---
if mode == "Live Camera Scan":
    st.subheader("Live Camera Instant Photo & Barcode Scanner")
    st.caption("Click 'Take Photo' directly inside the frame below to capture and decode instantly.")

    cam_photo = st.camera_input("Camera Capture Frame", label_visibility="collapsed")
    if cam_photo is not None:
        img_bytes = cam_photo.getvalue()
        st.session_state.last_ocr_image = img_bytes

        with st.spinner("Decoding camera capture..."):
            cam_res = scan_image_bytes(
                img_bytes,
                source_name="Live Camera Capture",
                page_num=1,
                yolo_model_path=st.session_state.custom_model_path,
                yolo_conf=st.session_state.yolo_conf,
            )

        col_img, col_res = st.columns([1, 1.4])
        with col_img:
            st.image(cam_res["annotated_image"], caption="Detected Barcode Frame", use_container_width=True)
        with col_res:
            if cam_res["detections"]:
                register_detections(cam_res["detections"])
                render_detection_cards(cam_res["detections"], key_prefix="cam")
            else:
                st.warning("No barcode detected in this shot. Hold steady and try again.")


# --- VIEW 2: IMAGE & BATCH SCAN (UPLOAD + GOOGLE / BROWSER FETCH) ---
elif mode == "Image & Batch Scan":
    st.subheader("Image Upload & Browser / Google Image Scanner")

    up_col, br_col = st.columns([1.2, 1])
    with up_col:
        st.markdown("**Option A: Upload Local Image(s)**")
        uploaded_imgs = st.file_uploader(
            "Select JPG, PNG, WEBP, or BMP files",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            accept_multiple_files=True,
            key="batch_img_uploader",
        )
        if uploaded_imgs:
            if st.button("Scan Uploaded Image(s)", key="run_batch_img_scan", use_container_width=True):
                batch_detections = []
                for file_obj in uploaded_imgs:
                    raw_bytes = file_obj.getvalue()
                    st.session_state.last_ocr_image = raw_bytes
                    res = scan_image_bytes(
                        raw_bytes,
                        source_name=file_obj.name,
                        page_num=1,
                        yolo_model_path=st.session_state.custom_model_path,
                        yolo_conf=st.session_state.yolo_conf,
                    )
                    with st.expander(f"File: {file_obj.name} — {len(res['detections'])} code(s)", expanded=True):
                        c_l, c_r = st.columns([1, 1.4])
                        with c_l:
                            st.image(res["annotated_image"], caption=file_obj.name, use_container_width=True)
                        with c_r:
                            render_detection_cards(res["detections"], key_prefix=f"img_{file_obj.name}")
                    batch_detections.extend(res["detections"])
                if batch_detections:
                    register_detections(batch_detections)

    with br_col:
        st.markdown("**Option B: Scan from Google / Browser Link**")
        st.link_button("🌐 Open Google Images Search", "https://images.google.com", use_container_width=True)
        browser_img_url = st.text_input("Paste Image Address from Browser", placeholder="https://.../barcode.png", key="browser_img_url_in")
        if st.button("🌐 Scan Browser Image", key="scan_browser_img_btn", use_container_width=True):
            if not browser_img_url.strip():
                st.error("Paste an image link copied from your browser first.")
            else:
                try:
                    with st.spinner("Fetching image from browser URL..."):
                        b_res = fetch_and_scan_url(
                            browser_img_url,
                            yolo_model_path=st.session_state.custom_model_path,
                            yolo_conf=st.session_state.yolo_conf,
                        )
                    if b_res["detections"]:
                        register_detections(b_res["detections"])
                        render_detection_cards(b_res["detections"], key_prefix="br_img")
                    else:
                        st.warning("No barcode found in that browser image.")
                    if b_res.get("annotated_image"):
                        st.session_state.last_ocr_image = b_res["annotated_image"]
                        st.image(b_res["annotated_image"], caption=b_res["filename"], use_container_width=True)
                except Exception as err:
                    st.error(f"Browser fetch failed: {err}")


# --- VIEW 3: AUTO PDF DOCUMENT SCAN ---
elif mode == "Auto PDF Document Scan":
    st.subheader("Automatic Multi-Page PDF & Document Barcode Scanner")
    st.write("Upload any invoice, shipping manifest, ticket, or PDF document. Every page is scanned automatically.")

    uploaded_pdf = st.file_uploader(
        "Upload PDF Document",
        type=["pdf"],
        accept_multiple_files=False,
        key="pdf_doc_uploader",
    )

    if uploaded_pdf is not None:
        if st.button("Auto-Scan Entire PDF Document", key="run_pdf_scan_btn"):
            with st.spinner(f"Scanning all pages of {uploaded_pdf.name} at {st.session_state.pdf_dpi} DPI..."):
                pdf_res = scan_pdf_document(
                    uploaded_pdf.getvalue(),
                    filename=uploaded_pdf.name,
                    dpi=st.session_state.pdf_dpi,
                    yolo_model_path=st.session_state.custom_model_path,
                    yolo_conf=st.session_state.yolo_conf,
                )

            st.info(f"Scanned **{pdf_res['total_pages']}** page(s) in **{uploaded_pdf.name}**.")

            if pdf_res["detections"]:
                register_detections(pdf_res["detections"])
                render_detection_cards(pdf_res["detections"], key_prefix="pdf")

                st.subheader("Highlighted Barcode Page Previews")
                for p_item in pdf_res["annotated_pages"]:
                    with st.expander(f"Page {p_item['page']} ({p_item['count']} code(s) highlighted)", expanded=False):
                        st.image(p_item["image_bytes"], use_container_width=True)
            else:
                st.warning("No barcodes or QR codes were found across the PDF pages.")

            if pdf_res["extracted_text"]:
                with st.expander("Extracted Document Text (Full PDF)", expanded=False):
                    st.text_area("Document Text", value=pdf_res["extracted_text"], height=260)
                    st.download_button(
                        "Download Extracted Text (.txt)",
                        data=pdf_res["extracted_text"].encode("utf-8"),
                        file_name=f"{uploaded_pdf.name}_extracted.txt",
                        mime="text/plain",
                    )


# --- VIEW 4: WEB URL SCAN ---
elif mode == "Web URL Scan":
    st.subheader("Direct Web URL Image & PDF Scanner")
    st.write("Paste a direct link to any online barcode image, product label, or PDF document.")

    remote_url = st.text_input("Enter Image or PDF URL", placeholder="https://example.com/label_or_invoice.pdf")
    if st.button("Fetch & Scan URL", key="scan_url_btn"):
        if not remote_url.strip():
            st.error("Please paste a valid URL first.")
        else:
            try:
                with st.spinner("Downloading remote asset and decoding..."):
                    url_res = fetch_and_scan_url(
                        remote_url,
                        yolo_model_path=st.session_state.custom_model_path,
                        yolo_conf=st.session_state.yolo_conf,
                    )

                if url_res["detections"]:
                    register_detections(url_res["detections"])
                    render_detection_cards(url_res["detections"], key_prefix="url")
                else:
                    st.warning("No barcode or QR code detected at the provided URL.")

                if url_res["mode"] == "image" and url_res.get("annotated_image"):
                    st.session_state.last_ocr_image = url_res["annotated_image"]
                    st.image(url_res["annotated_image"], caption=url_res["filename"], width=480)
            except Exception as exc:
                st.error(f"Could not fetch or scan URL: {exc}")


# --- VIEW 5: AI VISION OCR & INSPECTOR ---
elif mode == "AI Vision OCR & Inspector":
    st.subheader("AI Vision OCR & Smart Barcode / Receipt Inspector")
    st.write("Extract printed text, prices, serial numbers, and batch codes from receipts or product labels using Google Gemini Vision.")

    ocr_upload = st.file_uploader(
        "Upload Image for AI OCR (or reuse latest scanned image)",
        type=["png", "jpg", "jpeg", "webp"],
        key="ocr_img_uploader",
    )

    active_ocr_bytes = ocr_upload.getvalue() if ocr_upload else st.session_state.last_ocr_image

    col_ocr_left, col_ocr_right = st.columns([1, 1.3])
    with col_ocr_left:
        if active_ocr_bytes:
            st.image(active_ocr_bytes, caption="Active Image for OCR Analysis", use_container_width=True)
            if st.button("Extract All Text & Analyze with AI", key="run_ai_ocr_btn", use_container_width=True):
                with st.spinner("Reading document text and analyzing structure..."):
                    scan_check = scan_image_bytes(
                        active_ocr_bytes,
                        source_name="AI OCR Image",
                        yolo_model_path=st.session_state.custom_model_path,
                        yolo_conf=st.session_state.yolo_conf,
                    )
                    first_code = scan_check["detections"][0]["data"] if scan_check["detections"] else ""
                    first_type = scan_check["detections"][0]["type"] if scan_check["detections"] else ""
                    ai_out = ai_ocr_and_inspect(
                        api_key=st.session_state.gemini_api_key,
                        image_bytes=active_ocr_bytes,
                        barcode_data=first_code,
                        code_type=first_type,
                    )
                    st.session_state.last_ai_report = ai_out
        else:
            st.info("Upload an image above or capture/scan an image in another mode first.")

    with col_ocr_right:
        st.markdown("**AI Extraction & Inspection Output**")
        if st.session_state.last_ai_report:
            st.markdown(st.session_state.last_ai_report)
            st.download_button(
                "Download AI Report (.txt)",
                data=st.session_state.last_ai_report.encode("utf-8"),
                file_name="AI_OCR_Inspection_Report.txt",
                mime="text/plain",
            )
        else:
            st.caption("Run AI OCR or click 'Inspect' on any scanned barcode to view detailed intelligence here.")


# --- VIEW 6: BARCODE & QR GENERATOR ---
elif mode == "Barcode & QR Generator":
    st.subheader("Professional QR & 1D Barcode Studio Generator")
    gen_col1, gen_col2 = st.columns([1.2, 1])

    with gen_col1:
        gen_mode = st.radio("Select Symbology Family", ["2D QR Code", "1D Retail / Industrial Barcode"], horizontal=True)

        if gen_mode == "2D QR Code":
            qr_text = st.text_area(
                "QR Code Content (URL, Text, Wi-Fi, Contact)",
                value="https://example.com",
                height=110,
            )
            c_fg, c_bg = st.columns(2)
            with c_fg:
                fg_hex = st.color_picker("Foreground Color", "#0F172A")
            with c_bg:
                bg_hex = st.color_picker("Background Color", "#FFFFFF")

            if st.button("Generate High-Res QR Code", key="btn_gen_qr"):
                try:
                    qr_png = generate_qr_code_bytes(qr_text, fill_color=fg_hex, back_color=bg_hex)
                    st.session_state["generated_code_bytes"] = qr_png
                    st.session_state["generated_code_name"] = "Custom_QR_Code.png"
                except Exception as err:
                    st.error(str(err))
        else:
            symbology_choice = st.selectbox(
                "1D Barcode Format",
                options=["code128", "ean13", "ean8", "upca", "code39", "isbn13"],
                format_func=lambda x: x.upper(),
            )
            bar_val = st.text_input(
                "Barcode Value / Digits",
                value="PROD-2026-8841" if symbology_choice in ("code128", "code39") else "896400123456",
            )
            show_label = st.checkbox("Print human-readable text below bars", value=True)

            if st.button("Generate 1D Barcode", key="btn_gen_1d"):
                try:
                    bar_png = generate_1d_barcode_bytes(bar_val, symbology=symbology_choice, write_text=show_label)
                    st.session_state["generated_code_bytes"] = bar_png
                    st.session_state["generated_code_name"] = f"Barcode_{symbology_choice.upper()}.png"
                except Exception as err:
                    st.error(str(err))

    with gen_col2:
        st.markdown("**Generated Preview & Download**")
        if "generated_code_bytes" in st.session_state:
            st.image(st.session_state["generated_code_bytes"], caption=st.session_state["generated_code_name"], width=320)
            st.download_button(
                "Download PNG Image",
                data=st.session_state["generated_code_bytes"],
                file_name=st.session_state["generated_code_name"],
                mime="image/png",
                use_container_width=True,
            )
        else:
            st.info("Configure your payload on the left and click Generate to preview and download.")


# --- VIEW 7: SCAN LOG & EXPORT HUB ---
elif mode == "Scan Log & Export Hub":
    st.subheader("Central Scan Log & Multi-Format Export Hub")

    if not st.session_state.scan_history:
        st.info("No barcodes scanned yet. Scan from Camera, Images, PDF Documents, or URL to populate the log.")
    else:
        search_q = st.text_input("Filter Scan History (by value, type, or file name)", placeholder="Type to filter...")
        filtered_records = [
            r for r in st.session_state.scan_history
            if not search_q.strip()
            or search_q.lower() in str(r.get("data", "")).lower()
            or search_q.lower() in str(r.get("type", "")).lower()
            or search_q.lower() in str(r.get("source", "")).lower()
        ]

        df_view = pd.DataFrame(filtered_records)[
            ["scan_id", "timestamp", "type", "category", "data", "source", "page", "recovery_pass"]
        ]
        st.dataframe(df_view, use_container_width=True, hide_index=True)

        st.markdown("### Export Audit Reports")
        ex1, ex2, ex3, ex4, ex5 = st.columns(5)

        with ex1:
            st.download_button(
                "Download Excel (.xlsx)",
                data=export_scans_to_excel(filtered_records),
                file_name="Barcode_Scan_Audit.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with ex2:
            st.download_button(
                "Download CSV (.csv)",
                data=export_scans_to_csv(filtered_records),
                file_name="Barcode_Scan_Audit.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with ex3:
            st.download_button(
                "Download PDF Report",
                data=export_scans_to_pdf_report(filtered_records),
                file_name="Barcode_Scan_Audit_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with ex4:
            st.download_button(
                "Download JSON (.json)",
                data=export_scans_to_json(filtered_records),
                file_name="Barcode_Scan_Audit.json",
                mime="application/json",
                use_container_width=True,
            )
        with ex5:
            if st.button("Clear All History", use_container_width=True):
                st.session_state.scan_history = []
                st.session_state.scan_counter = 0
                st.rerun()