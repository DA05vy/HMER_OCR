"""Giao diện Web Streamlit: Nhận dạng và Giải Toán Viết Tay (HMER)."""
from __future__ import annotations

import html
import json
from pathlib import Path

from PIL import Image
import streamlit as st

from hmer.canvas_component import decode_data_url, drawing_canvas
from hmer.image_ops import has_ink, ink_array, ink_to_tensor, tensor_to_pil
from hmer.inference import Recognizer
from hmer.solver import MathSolver

SOURCE_DIR = Path(__file__).resolve().parent

_UI = {
    "dark": {
        "scheme": "dark", "page": "#111312", "surface": "#181B19", "elevated": "#212523",
        "hover": "#2A2F2C", "dz": "#1D2823", "accent": "#2E7D5B",
        "alert_bg": "#162C21", "alert_bd": "rgba(63,143,107,.35)", "alert_fg": "#E4F2EA",
        "code_bg": "#232825", "code_fg": "#E6ECE8",
        "bd": "rgba(244,245,244,.10)", "bd_s": "rgba(244,245,244,.20)",
        "fg": "#F4F5F4", "fg2": "#A7B0AB", "muted": "#7C8680",
        "bulb_bg": "#212523", "bulb_bd": "rgba(244,245,244,.16)", "bulb_hv": "#2A2F2C",
        "bulb_svg": (
            "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 256 256' "
            "fill='none' stroke='%239BA49F' stroke-width='18' stroke-linecap='round' stroke-linejoin='round'%3E"
            "%3Cpath d='M78.7,167A79.5,79.5,0,0,1,48,104.5C47.8,61.1,82.7,25,126.1,24a80,80,0,0,1,51.3,142.9A24.2,24.2,0,0,0,168,186v6a8,8,0,0,1-8,8H96a8,8,0,0,1-8-8v-6A24.4,24.4,0,0,0,78.7,167Z'/%3E"
            "%3Cline x1='96' y1='224' x2='160' y2='224'/%3E%3Cline x1='112' y1='244' x2='144' y2='244'/%3E%3C/svg%3E"
        ),
    },
    "light": {
        "scheme": "light", "page": "#F7F7F5", "surface": "#FFFFFF", "elevated": "#ECEEE9",
        "hover": "#E2E5DE", "dz": "#EEF6F1", "accent": "#1E5A3F",
        "alert_bg": "#EAF5EE", "alert_bd": "rgba(30,90,63,.24)", "alert_fg": "#153D2B",
        "code_bg": "#ECEEE9", "code_fg": "#1E3A2C",
        "bd": "rgba(20,23,21,.10)", "bd_s": "rgba(20,23,21,.22)",
        "fg": "#141715", "fg2": "#4A544E", "muted": "#6B756F",
        "bulb_bg": "#FFF7DF", "bulb_bd": "rgba(217,155,24,.45)", "bulb_hv": "#FDEEC4",
        "bulb_svg": (
            "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 256 256' "
            "fill='none' stroke='%23C98208' stroke-width='18' stroke-linecap='round' stroke-linejoin='round'%3E"
            "%3Cline x1='128' y1='12' x2='128' y2='28'/%3E%3Cline x1='46' y1='46' x2='58' y2='58'/%3E"
            "%3Cline x1='210' y1='46' x2='198' y2='58'/%3E%3Cline x1='20' y1='118' x2='36' y2='118'/%3E"
            "%3Cline x1='236' y1='118' x2='220' y2='118'/%3E"
            "%3Cpath fill='%23F5B73B' fill-opacity='0.32' stroke='none' d='M78.7,167A79.5,79.5,0,0,1,48,104.5C47.8,61.1,82.7,25,126.1,24a80,80,0,0,1,51.3,142.9A24.2,24.2,0,0,0,168,186v6H88v-6A24.4,24.4,0,0,0,78.7,167Z'/%3E"
            "%3Cpath d='M78.7,167A79.5,79.5,0,0,1,48,104.5C47.8,61.1,82.7,25,126.1,24a80,80,0,0,1,51.3,142.9A24.2,24.2,0,0,0,168,186v6a8,8,0,0,1-8,8H96a8,8,0,0,1-8-8v-6A24.4,24.4,0,0,0,78.7,167Z'/%3E"
            "%3Cline x1='96' y1='224' x2='160' y2='224'/%3E%3Cline x1='112' y1='244' x2='144' y2='244'/%3E%3C/svg%3E"
        ),
    },
}

_BOARDS = {
    "blackboard": {
        "bg": "#1E4D37", "grid": "rgba(255,255,255,.06)", "border": "3px solid #5B432F",
        "shadow": "inset 0 1px 0 rgba(255,255,255,.06), 0 8px 24px rgba(0,0,0,.22)",
        "fg": "#F4F7F5", "strong": "#FCE8A6", "math": "#FFFFFF", "tshadow": "0 0 1px rgba(255,255,255,.20)",
        "code_bg": "rgba(255,255,255,.10)", "code_bd": "rgba(255,255,255,.22)",
        "btn_bg": "#1E4D37", "btn_bd": "#6E523A", "btn_hv": "#255D43",
        "btn_svg": (
            "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24' "
            "fill='none' stroke='%23F4F7F5' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E"
            "%3Cpath fill='%23F4F7F5' fill-opacity='0.22' d='M15.5 3.5l5 5-10 10H5.5v-5z'/%3E"
            "%3Cpath d='M15.5 3.5l5 5-10 10H5.5v-5z'/%3E"
            "%3Cpath d='M13 6l5 5'/%3E"
            "%3Cpath d='M4 20.5h7' stroke-dasharray='2 2.5'/%3E%3C/svg%3E"
        ),
    },
    "whiteboard": {
        "bg": "#FFFFFF", "grid": "rgba(20,23,21,.06)", "border": "2px solid #CFD6D2",
        "shadow": "0 4px 16px rgba(20,23,21,.06)",
        "fg": "#141715", "strong": "#1E5A3F", "math": "#141715", "tshadow": "none",
        "code_bg": "#F2F4F1", "code_bd": "rgba(20,23,21,.18)",
        "btn_bg": "#FFFFFF", "btn_bd": "#B9C3BD", "btn_hv": "#F0F3F1",
        "btn_svg": (
            "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='22' height='22' viewBox='0 0 24 24' "
            "fill='none' stroke='%23141715' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E"
            "%3Cpath d='M17 3a2.83 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z'/%3E"
            "%3Cpath d='M15 5l4 4'/%3E%3C/svg%3E"
        ),
    },
}


def inject_theme(ui_mode: str = "dark", board_theme: str = "blackboard") -> None:
    """Nạp CSS tách biệt cho chế độ giao diện (Dark/Light) và kiểu bảng (Xanh/Trắng)."""
    u = _UI["light" if ui_mode == "light" else "dark"]
    b = _BOARDS["whiteboard" if board_theme == "whiteboard" else "blackboard"]
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500&family=Manrope:wght@400;500;600&family=Patrick+Hand&display=swap');
        :root {{
            color-scheme: {u["scheme"]};
            --bg-page: {u["page"]}; --bg-surface: {u["surface"]}; --bg-elevated: {u["elevated"]};
            --bg-hover: {u["hover"]}; --dz-over: {u["dz"]}; --accent: {u["accent"]};
            --alert-bg: {u["alert_bg"]}; --alert-bd: {u["alert_bd"]}; --alert-fg: {u["alert_fg"]};
            --code-bg: {u["code_bg"]}; --code-fg: {u["code_fg"]};
            --bd: {u["bd"]}; --bd-s: {u["bd_s"]};
            --fg: {u["fg"]}; --fg2: {u["fg2"]}; --muted: {u["muted"]};
        }}
        html, body, [class*="css"], .stApp {{
            font-family: 'Manrope', sans-serif !important;
            background-color: var(--bg-page) !important; color: var(--fg) !important;
        }}
        code, pre, [data-testid="stMetricValue"] {{
            font-family: 'Geist Mono', monospace !important; font-variant-numeric: tabular-nums !important;
        }}
        code {{
            background-color: var(--code-bg) !important; color: var(--code-fg) !important;
            border: 1px solid var(--bd) !important; border-radius: 5px !important; padding: 1px 6px !important;
        }}
        .stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {{ color: var(--fg) !important; }}
        [data-testid="stCaptionContainer"] p {{ color: var(--fg2) !important; }}

        /* Sửa lỗi Tooltip chữ đen trên nền đen ở Light mode */
        [data-testid="stTooltipContent"], [data-baseweb="tooltip"], [data-baseweb="tooltip"] > div {{
            background-color: #181B19 !important; color: #F4F5F4 !important;
            border: 1px solid rgba(244,245,244,.16) !important; border-radius: 8px !important;
        }}
        [data-testid="stTooltipContent"] *, [data-testid="stTooltipContent"] p,
        [data-testid="stTooltipContent"] [data-testid="stMarkdownContainer"] p,
        [data-baseweb="tooltip"] *, [data-baseweb="tooltip"] p,
        [data-baseweb="tooltip"] [data-testid="stMarkdownContainer"] p {{ color: #F4F5F4 !important; }}

        /* Header, nút mở/đóng sidebar (>>, <<) & bố cục */
        header[data-testid="stHeader"] {{ background-color: var(--bg-page) !important; border-bottom: 1px solid var(--bd) !important; }}
        header[data-testid="stHeader"] button, header[data-testid="stHeader"] button span,
        header[data-testid="stHeader"] [data-testid="stIconMaterial"], header[data-testid="stHeader"] svg {{ color: var(--fg2) !important; }}
        [data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] *,
        [data-testid="collapsedControl"] button, [data-testid="collapsedControl"] button *,
        [data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] button * {{
            color: var(--fg) !important; opacity: 1 !important;
        }}
        [data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button {{
            background-color: var(--bg-elevated) !important; border: 1px solid var(--bd) !important; border-radius: 8px !important;
        }}
        [data-testid="stExpandSidebarButton"]:hover, [data-testid="collapsedControl"] button:hover,
        [data-testid="stSidebarCollapseButton"] button:hover {{ background-color: var(--bg-hover) !important; }}
        [data-testid="stHeaderActionElements"] {{ display: none !important; }}
        .block-container {{ max-width: 1120px !important; padding: 4.5rem 24px 48px 24px !important; }}

        .app-kicker {{ font-size: 13px; color: var(--fg2); margin-bottom: 2px; }}
        .app-meta {{ font-family: 'Geist Mono', monospace; font-size: 12px; color: var(--muted); }}
        .app-title {{ font-size: 28px; line-height: 36px; font-weight: 600; letter-spacing: -.02em; color: var(--fg); margin: 0; }}
        .section-label {{ font-size: 13px; font-weight: 500; color: var(--fg2); margin: 0 0 8px 0; }}
        .section-heading {{ font-size: 20px; font-weight: 600; color: var(--fg); margin: 24px 0 12px 0; }}

        /* Tabs tách rộng, không viền ngoài, không rung */
        [role="tablist"], [data-baseweb="tab-list"] {{
            display: inline-flex !important; width: fit-content !important; gap: 32px !important;
            padding: 0 0 4px 0 !important; margin: 10px 0 18px 0 !important;
            background: transparent !important; border: none !important; box-shadow: none !important;
        }}
        [role="tablist"]::after, [data-baseweb="tab-border"] {{ display: none !important; }}
        [data-baseweb="tab-highlight"], .react-aria-SelectionIndicator {{
            height: 3px !important; border-radius: 999px !important; background-color: var(--accent) !important;
        }}
        [role="tab"], [data-testid="stTab"], [data-baseweb="tab"] {{
            background: transparent !important; border: none !important; box-shadow: none !important;
            padding: 10px 4px !important; margin: 0 !important; height: auto !important;
            color: var(--fg2) !important; font-weight: 500 !important;
        }}
        [role="tab"] p, [role="tab"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stTab"] p, [data-baseweb="tab"] p, [data-baseweb="tab"] [data-testid="stMarkdownContainer"] p {{
            font-size: 15px !important; line-height: 22px !important; margin: 0 !important;
            color: var(--fg2) !important; font-weight: inherit !important;
        }}
        [role="tab"]:hover p, [role="tab"][aria-selected="true"] p,
        [role="tab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stTab"][aria-selected="true"] p, [data-testid="stTab"][data-selected="true"] p,
        [data-baseweb="tab"][aria-selected="true"] p, [data-baseweb="tab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p {{
            color: var(--fg) !important;
        }}
        [role="tab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][data-selected="true"] {{
            font-weight: 600 !important;
        }}

        /* Crater Dropzone, Checkbox, Alert & Widgets */
        @keyframes craterLand {{
            0% {{ transform: scale(1.02,.94) translateY(3px); }}
            40% {{ transform: scale(.99,1.02) translateY(-1px); }}
            100% {{ transform: scale(1,1) translateY(0); }}
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--bg-surface) !important; border: 1.5px dashed var(--bd-s) !important;
            border-radius: 14px !important; padding: 20px 24px !important; color: var(--fg) !important;
            transition: background-color 180ms ease, border-color 180ms ease, transform 200ms ease !important;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{ background-color: var(--dz-over) !important; border-color: var(--accent) !important; transform: scale(1.008) !important; }}
        [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzoneInstructions"] span {{ color: var(--fg2) !important; }}
        [data-testid="stFileUploaderDropzone"] button, .stButton > button, [data-testid="stBaseButton-secondary"] {{
            background-color: var(--bg-elevated) !important; color: var(--fg) !important;
            border: 1px solid var(--bd-s) !important; border-radius: 8px !important; font-weight: 500 !important;
        }}
        [data-testid="stFileUploaderDropzone"] button *, .stButton > button p, [data-testid="stBaseButton-secondary"] p {{ color: var(--fg) !important; }}
        [data-testid="stFileUploaderDropzone"] button:hover, .stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {{ background-color: var(--bg-hover) !important; }}
        [data-testid="stFileUploaderFile"] {{
            background-color: var(--bg-elevated) !important; border: 1px solid var(--bd) !important;
            border-radius: 10px !important; padding: 8px 12px !important; animation: craterLand 320ms ease !important;
        }}
        [data-testid="stFileUploaderFile"] * {{ color: var(--fg) !important; }}

        [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label p {{ color: var(--fg) !important; }}
        [data-testid="stCheckbox"] label > span:first-child {{
            background-color: var(--bg-elevated) !important; border: 1.5px solid var(--bd-s) !important; border-radius: 6px !important;
        }}
        [data-testid="stCheckbox"] input:checked + div, [data-testid="stCheckbox"] label:has(input:checked) > span:first-child {{
            background-color: var(--accent) !important; border-color: var(--accent) !important;
        }}
        [data-testid="stCheckbox"] label svg {{ fill: #FFFFFF !important; color: #FFFFFF !important; }}
        [data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg {{
            color: var(--fg2) !important; stroke: var(--fg2) !important; fill: none !important; opacity: 1 !important;
        }}
        [data-testid="stAlert"], [data-testid="stAlertContainer"], div[role="alert"] {{
            background-color: var(--alert-bg) !important; border: 1px solid var(--alert-bd) !important;
            border-radius: 10px !important; color: var(--alert-fg) !important;
        }}
        [data-testid="stAlert"] p, [data-testid="stAlert"] span, div[role="alert"] p, div[role="alert"] span {{ color: var(--alert-fg) !important; }}
        [data-testid="stAlert"] code, div[role="alert"] code {{ background-color: rgba(127,127,127,.14) !important; color: var(--alert-fg) !important; border: none !important; }}

        section[data-testid="stSidebar"] {{ background-color: var(--bg-surface) !important; border-right: 1px solid var(--bd) !important; }}
        [data-testid="stTextInputRootElement"], .stTextInput [data-baseweb="input"], .stTextInput [data-baseweb="base-input"] {{
            background-color: var(--bg-surface) !important; border-color: var(--bd-s) !important; border-radius: 8px !important;
        }}
        .stTextInput input, [data-testid="stTextInputRootElement"] input {{
            background-color: var(--bg-surface) !important; color: var(--fg) !important;
            caret-color: var(--fg) !important; font-family: 'Geist Mono', monospace !important;
        }}
        [data-testid="stSlider"] [data-testid="stThumbValue"], [data-testid="stMetricValue"] {{ color: var(--fg) !important; }}
        [data-testid="stMetric"] {{
            background-color: var(--bg-surface) !important; border: 1px solid var(--bd) !important;
            border-radius: 12px !important; padding: 16px !important;
        }}
        [data-testid="stMetricLabel"] p {{ color: var(--fg2) !important; }}

        /* Hai nút icon góc phải: Phấn/Bút đổi bảng & Bóng đèn đổi Sáng/Tối (đặt sau .stButton để không bị ghi đè) */
        .st-key-btn_board_theme, .st-key-btn_board_theme [data-testid="stButton"],
        .st-key-btn_theme_bulb, .st-key-btn_theme_bulb [data-testid="stButton"] {{
            display: flex !important; justify-content: flex-end !important; width: 100% !important;
        }}
        .st-key-btn_board_theme button,
        .st-key-btn_board_theme [data-testid="stBaseButton-secondary"],
        .st-key-btn_theme_bulb button,
        .st-key-btn_theme_bulb [data-testid="stBaseButton-secondary"] {{
            margin-left: auto !important; width: 44px !important; min-width: 44px !important;
            height: 44px !important; min-height: 44px !important;
            padding: 0 !important; border-radius: 12px !important;
            background-repeat: no-repeat !important; background-position: center !important; background-size: 22px 22px !important;
        }}
        .st-key-btn_board_theme button,
        .st-key-btn_board_theme [data-testid="stBaseButton-secondary"] {{
            background-color: {b["btn_bg"]} !important; border: 2px solid {b["btn_bd"]} !important;
            background-image: url("{b["btn_svg"]}") !important;
        }}
        .st-key-btn_board_theme button:hover,
        .st-key-btn_board_theme [data-testid="stBaseButton-secondary"]:hover {{ background-color: {b["btn_hv"]} !important; }}
        .st-key-btn_theme_bulb button,
        .st-key-btn_theme_bulb [data-testid="stBaseButton-secondary"] {{
            background-color: {u["bulb_bg"]} !important; border: 1px solid {u["bulb_bd"]} !important;
            background-image: url("{u["bulb_svg"]}") !important;
        }}
        .st-key-btn_theme_bulb button:hover,
        .st-key-btn_theme_bulb [data-testid="stBaseButton-secondary"]:hover {{ background-color: {u["bulb_hv"]} !important; }}

        /* Bảng Lời giải từng bước: theo lựa chọn Bảng xanh / Bảng trắng độc lập */
        @keyframes chalkReveal {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
        [class*="st-key-solution_board_"] {{
            background-color: {b["bg"]} !important;
            background-image: linear-gradient(to right, {b["grid"]} 1px, transparent 1px),
                              linear-gradient(to bottom, {b["grid"]} 1px, transparent 1px) !important;
            background-size: 32px 32px !important; border: {b["border"]} !important;
            border-radius: 10px !important; padding: 22px 28px !important; margin-top: 8px !important;
            box-shadow: {b["shadow"]} !important; animation: chalkReveal 280ms ease !important;
        }}
        [class*="st-key-solution_board_"] p, [class*="st-key-solution_board_"] li,
        [class*="st-key-solution_board_"] h1, [class*="st-key-solution_board_"] h2,
        [class*="st-key-solution_board_"] h3, [class*="st-key-solution_board_"] h4 {{
            font-family: 'Patrick Hand', cursive !important; color: {b["fg"]} !important;
            font-size: 20px !important; line-height: 1.65 !important; text-shadow: {b["tshadow"]};
        }}
        [class*="st-key-solution_board_"] strong, [class*="st-key-solution_board_"] h3, [class*="st-key-solution_board_"] h4 {{
            color: {b["strong"]} !important; font-weight: 500 !important;
        }}
        [class*="st-key-solution_board_"] code {{
            background-color: {b["code_bg"]} !important; color: {b["math"]} !important;
            border: 1px dashed {b["code_bd"]} !important; border-radius: 6px !important; padding: 1px 7px !important;
        }}
        [class*="st-key-solution_board_"] .katex, [class*="st-key-solution_board_"] .katex * {{ color: {b["math"]} !important; }}
        [class*="st-key-solution_board_"] .katex-display {{ margin: 10px 0 !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def read_checkpoint_source_hint(ckpt_path: Path) -> str | None:
    args_file = ckpt_path.parent / "train_args.json"
    if not args_file.is_file():
        return None
    try:
        return json.loads(args_file.read_text(encoding="utf-8")).get("source")
    except Exception:
        return None


def resolve_default_checkpoint() -> Path:
    preferred = SOURCE_DIR / "checkpoints_kaggle" / "best.pt"
    if preferred.is_file():
        return preferred
    candidates = [p for p in sorted(SOURCE_DIR.glob("checkpoints*/*.pt")) if p.is_file()]
    for p in candidates:
        if read_checkpoint_source_hint(p) in {"kaggle", "mixed", "labels"}:
            return p
    return candidates[0] if candidates else preferred


@st.cache_resource(show_spinner="Đang nạp mô hình CRNN")
def load_recognizer(checkpoint_path: str, device: str) -> Recognizer:
    return Recognizer(checkpoint_path, device=device, beam_width=10)


@st.cache_resource
def get_solver() -> MathSolver:
    return MathSolver()


def render_solution_board(result, board_key: str) -> None:
    if result.error:
        st.error(f"Không thể phân tích cú pháp biểu thức. {result.error}")
        st.caption("Chỉnh sửa lại công thức ở ô phía trên rồi nhấn Enter để giải lại")
        return
    with st.container(key=f"solution_board_{board_key}"):
        st.markdown(result.to_markdown())


def render_recognition_and_solution(
    image: Image.Image, recognizer: Recognizer, solver: MathSolver, *,
    beam_width: int, denoise: bool, binarize: bool, state_prefix: str, image_signature: str,
) -> None:
    ink = ink_array(image, denoise=denoise, binarize=binarize)
    if not has_ink(ink):
        st.info("Chưa phát hiện nét mực trên ảnh. Hãy viết rõ nét hơn hoặc kiểm tra lại ảnh đầu vào")
        return

    preview_img = tensor_to_pil(ink_to_tensor(ink, recognizer.config.img_height))
    rec = recognizer.recognize(image, beam_width=beam_width, denoise=denoise, binarize=binarize)

    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.markdown('<p class="section-label">Ảnh đầu vào</p>', unsafe_allow_html=True)
        st.image(image, width="stretch")
    with col_proc:
        note = "Gaussian và Otsu" if (denoise and binarize) else "Đảo màu và cắt sát vùng mực"
        st.markdown(f'<p class="section-label">Ảnh sau tiền xử lý ({note}, {preview_img.height} × {preview_img.width} px)</p>', unsafe_allow_html=True)
        st.image(preview_img, width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("Chuỗi nhận dạng", rec.text or "(trống)")
    m2.metric("Độ tin cậy", f"{rec.confidence:.1%}")
    m3.metric("Thời gian suy luận", f"{rec.elapsed_ms:.1f} ms")

    if not rec.tokens:
        st.warning("Mô hình không nhận ra ký hiệu nào. Hãy viết rõ nét, tách nhẹ ký tự hoặc thử đổi chế độ Otsu")
        return

    sig_key, expr_key = f"{state_prefix}_last_sig", f"{state_prefix}_expr_input"
    if st.session_state.get(sig_key) != image_signature:
        st.session_state[sig_key] = image_signature
        st.session_state[expr_key] = rec.text

    edited_expr = st.text_input("Công thức đưa vào bộ giải (có thể chỉnh sửa trước khi giải)", key=expr_key)
    st.markdown('<div class="section-heading">Lời giải từng bước</div>', unsafe_allow_html=True)
    target = rec.tokens if edited_expr.strip() == rec.text else edited_expr.strip()
    if not target:
        st.info("Nhập công thức để bắt đầu giải")
        return
    render_solution_board(solver.solve(target), board_key=state_prefix)


def main() -> None:
    st.set_page_config(page_title="HMER Nhận dạng và Giải Toán Viết Tay", layout="wide", initial_sidebar_state="collapsed")
    st.session_state.setdefault("ui_mode", "dark")
    st.session_state.setdefault("board_theme", "blackboard")

    with st.sidebar:
        st.markdown('<div class="section-heading" style="margin-top: 0;">Cấu hình mô hình</div>', unsafe_allow_html=True)
        ckpt_path = resolve_default_checkpoint()
        beam_width = st.slider(
            "Beam Width (CTC Decoder)", 1, 20, 10,
            help="Giá trị 1 dùng Greedy Decoding. Giá trị lớn hơn 1 dùng CTC Prefix Beam Search.",
        )
        recognizer, dev_label, num_classes = None, "Chưa nạp mô hình", 33
        if ckpt_path.is_file():
            recognizer = load_recognizer(str(ckpt_path), "auto")
            rel_ckpt = ckpt_path.relative_to(SOURCE_DIR).as_posix()
            dev_label = "GPU CUDA" if recognizer.device.type == "cuda" else "CPU"
            num_classes = len(recognizer.vocab)
            st.success(f"Trọng số: `{rel_ckpt}`\n\nThiết bị: {dev_label} · Chiều cao {recognizer.config.img_height}px · {num_classes} lớp")
            if read_checkpoint_source_hint(ckpt_path) == "font":
                st.warning("Checkpoint hiện tại huấn luyện trên dữ liệu font. Hãy đặt checkpoint viết tay tại `checkpoints_kaggle/best.pt`.")
        else:
            st.error(f"Không tìm thấy tệp checkpoint tại `{ckpt_path}`")

        st.markdown('<p class="section-label" style="margin-top: 24px;">Ký hiệu hỗ trợ</p>', unsafe_allow_html=True)
        st.markdown(
            "Số và biến: `0` đến `9`, `x`, `y`, `z`, `pi`\n\n"
            "Phép toán: `+`, `-`, `*`, `/`, `=`, `(`, `)`, số mũ `^`, giai thừa `!`\n\n"
            "Hàm và bất phương trình: `sqrt`, `sin`, `cos`, `tan`, `log`, `<`, `>`, `<=`, `>=`, `!=`"
        )
        st.caption("Mẹo viết: Đặt công thức trên một dòng, tách nhẹ các ký tự. Số mũ nên viết nhỏ và cao hơn dòng chính.")

    # Header + 2 nút độc lập: Đổi bảng (Phấn/Bút) & Đổi giao diện (Bóng đèn Tối/Sáng)
    col_head, col_board, col_bulb = st.columns([16, 1, 1], gap="small", vertical_alignment="center")
    with col_board:
        is_white = st.session_state["board_theme"] == "whiteboard"
        board_tip = "Đổi sang Bảng xanh – phấn trắng" if is_white else "Đổi sang Bảng trắng – chữ đen"
        if st.button("\u200b", key="btn_board_theme", help=board_tip):
            st.session_state["board_theme"] = "blackboard" if is_white else "whiteboard"
            st.rerun()
    with col_bulb:
        is_light = st.session_state["ui_mode"] == "light"
        bulb_tip = "Chuyển sang Chế độ tối (Dark mode)" if is_light else "Chuyển sang Chế độ sáng (Light mode)"
        if st.button("\u200b", key="btn_theme_bulb", help=bulb_tip):
            st.session_state["ui_mode"] = "dark" if is_light else "light"
            st.rerun()

    ui_mode, board_theme = st.session_state["ui_mode"], st.session_state["board_theme"]
    inject_theme(ui_mode=ui_mode, board_theme=board_theme)

    with col_head:
        st.markdown(
            f'<div class="app-kicker">HMER Math Solver <span class="app-meta">· {html.escape(dev_label)} · {num_classes} lớp</span></div>'
            '<div class="app-title" role="heading" aria-level="1">Nhận dạng và giải toán viết tay</div>',
            unsafe_allow_html=True,
        )

    tab_draw, tab_upload, tab_text = st.tabs(["Bảng viết tay", "Tải ảnh chụp", "Nhập công thức"])
    solver = get_solver()

    with tab_draw:
        canvas_res = drawing_canvas(
            width=860, height=240, stroke_width=4, theme=board_theme,
            ui_mode=ui_mode, realtime=False, debounce_ms=450, key="main_blackboard",
        )
        if recognizer is None:
            st.warning("Chưa tìm thấy checkpoint `checkpoints_kaggle/best.pt` để nhận dạng nét vẽ")
        elif canvas_res and canvas_res.get("dataUrl"):
            render_recognition_and_solution(
                decode_data_url(canvas_res["dataUrl"]), recognizer, solver,
                beam_width=beam_width, denoise=False, binarize=False,
                state_prefix="draw", image_signature=f"{canvas_res.get('nonce')}_{beam_width}",
            )

    with tab_upload:
        col_up, col_opt = st.columns([2, 1])
        with col_up:
            uploaded = st.file_uploader("Kéo thả hoặc chọn ảnh công thức (PNG, JPG, BMP, WEBP)", type=["png", "jpg", "jpeg", "bmp", "webp"])
        with col_opt:
            use_photo = st.checkbox(
                "Chế độ ảnh chụp (Gaussian và Otsu)", value=False,
                help="Khử nhiễu hạt từ camera và tách nét mực khỏi nền giấy chụp không đều sáng.",
            )
        if recognizer is None:
            st.warning("Chưa tìm thấy checkpoint `checkpoints_kaggle/best.pt` để nhận dạng ảnh")
        elif uploaded is not None:
            render_recognition_and_solution(
                Image.open(uploaded), recognizer, solver,
                beam_width=beam_width, denoise=use_photo, binarize=use_photo,
                state_prefix="upload", image_signature=f"up_{uploaded.name}_{uploaded.size}_{use_photo}_{beam_width}",
            )

    with tab_text:
        examples = ["x^2 - 5x + 6 = 0", "2x + 3 = 7", "sqrt(x) = x - 2", "1/(x - 1) = 2", "2x + 1 < 5", "sin(x) = 1/2"]
        st.markdown('<p class="section-label">Chọn nhanh ví dụ</p>', unsafe_allow_html=True)
        for col, ex in zip(st.columns(len(examples)), examples):
            if col.button(ex, width="stretch"):
                st.session_state["direct_expr"] = ex

        expr = st.text_input("Nhập biểu thức hoặc phương trình", value=st.session_state.get("direct_expr", "x^2 - 5x + 6 = 0"), key="direct_expr")
        if expr.strip():
            st.markdown('<div class="section-heading">Lời giải từng bước</div>', unsafe_allow_html=True)
            render_solution_board(solver.solve(expr.strip()), board_key="direct")


if __name__ == "__main__":
    main()