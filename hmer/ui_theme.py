"""Hệ thống giao diện HMER theo tinh thần Unslop (Dark / Light mode, chrome trung tính, điểm nhấn bảng xanh lá học sinh)."""
from __future__ import annotations

import html
import streamlit as st

ICONS = {
    "math": (
        '<svg width="16" height="16" viewBox="0 0 256 256" fill="none" stroke="currentColor" '
        'stroke-width="16" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="40" y1="88" x2="112" y2="88"/><line x1="76" y1="52" x2="76" y2="124"/>'
        '<line x1="144" y1="88" x2="216" y2="88"/><line x1="144" y1="156" x2="216" y2="156"/>'
        '<line x1="144" y1="192" x2="216" y2="192"/><line x1="52" y1="152" x2="100" y2="200"/>'
        '<line x1="100" y1="152" x2="52" y2="200"/></svg>'
    ),
}

_PALETTES = {
    "dark": {
        "bg_page": "#111312",
        "bg_surface": "#181B19",
        "bg_elevated": "#212523",
        "bg_hover": "#2A2F2C",
        "border_hairline": "rgba(244, 245, 244, 0.09)",
        "border_strong": "rgba(244, 245, 244, 0.16)",
        "text_primary": "#F4F5F4",
        "text_secondary": "#A7B0AB",
        "text_muted": "#76807A",
        "accent": "#3F8F6B",
        "accent_text": "#FFFFFF",
    },
    "light": {
        "bg_page": "#F7F7F5",
        "bg_surface": "#FFFFFF",
        "bg_elevated": "#EFEFEA",
        "bg_hover": "#E5E5DF",
        "border_hairline": "rgba(20, 23, 21, 0.09)",
        "border_strong": "rgba(20, 23, 21, 0.16)",
        "text_primary": "#141715",
        "text_secondary": "#4D5751",
        "text_muted": "#737D77",
        "accent": "#1E5A3F",
        "accent_text": "#FFFFFF",
    },
}


def inject_theme(mode: str = "dark") -> None:
    """Nạp biến màu Sáng/Tối, font Manrope + Geist Mono và sửa lỗi che header của Streamlit."""
    p = _PALETTES["light" if mode == "light" else "dark"]

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500&family=Manrope:wght@400;500;600&display=swap');

        :root {{
            --bg-page: {p["bg_page"]};
            --bg-surface: {p["bg_surface"]};
            --bg-elevated: {p["bg_elevated"]};
            --bg-hover: {p["bg_hover"]};
            --border-hairline: {p["border_hairline"]};
            --border-strong: {p["border_strong"]};
            --text-primary: {p["text_primary"]};
            --text-secondary: {p["text_secondary"]};
            --text-muted: {p["text_muted"]};
            --accent: {p["accent"]};
            --accent-text: {p["accent_text"]};
            --ease-base: cubic-bezier(0.22, 1, 0.36, 1);
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Manrope', sans-serif !important;
            font-style: normal !important;
            background-color: var(--bg-page) !important;
            color: var(--text-primary) !important;
        }}

        em, i {{
            font-style: normal !important;
        }}

        code, pre, .mono-val, [data-testid="stMetricValue"] {{
            font-family: 'Geist Mono', monospace !important;
            font-variant-numeric: tabular-nums !important;
        }}

        header[data-testid="stHeader"] {{
            background-color: var(--bg-page) !important;
            border-bottom: 1px solid var(--border-hairline) !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: var(--text-secondary) !important;
        }}
        [data-testid="stHeaderActionElements"] {{
            display: none !important;
        }}

        .block-container {{
            max-width: 1120px !important;
            padding-top: 4.5rem !important;
            padding-bottom: 48px !important;
            padding-left: 24px !important;
            padding-right: 24px !important;
        }}

        .app-header {{
            display: flex;
            flex-direction: column;
            gap: 4px;
            margin-bottom: 20px;
        }}
        .app-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
            line-height: 20px;
            font-weight: 500;
            color: var(--text-secondary);
        }}
        .app-title {{
            font-size: 28px;
            line-height: 36px;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0;
        }}
        .app-meta {{
            font-family: 'Geist Mono', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 12px;
            line-height: 16px;
            color: var(--text-muted);
        }}

        .section-label {{
            font-size: 13px;
            line-height: 20px;
            font-weight: 500;
            color: var(--text-secondary);
            margin: 0 0 8px 0;
        }}
        .section-heading {{
            font-size: 20px;
            line-height: 28px;
            font-weight: 600;
            color: var(--text-primary);
            margin: 24px 0 12px 0;
        }}

        .hmer-empty {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 14px;
            padding: 20px;
            margin-top: 16px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }}
        .hmer-empty-title {{
            font-size: 15px;
            line-height: 22px;
            font-weight: 500;
            color: var(--text-primary);
            margin: 0;
        }}
        .hmer-empty-desc {{
            font-size: 14px;
            line-height: 20px;
            color: var(--text-secondary);
            margin: 0;
        }}
        .hmer-empty-hint {{
            font-family: 'Geist Mono', monospace;
            font-size: 13px;
            line-height: 20px;
            color: var(--text-muted);
            margin: 4px 0 0 0;
        }}

        section[data-testid="stSidebar"] {{
            background-color: var(--bg-surface) !important;
            border-right: 1px solid var(--border-hairline) !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--text-primary);
        }}

        .stTabs [data-baseweb="tab-list"] {{
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 4px;
            gap: 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px !important;
            padding: 8px 12px !important;
            color: var(--text-secondary) !important;
            font-size: 14px !important;
            line-height: 20px !important;
            font-weight: 500 !important;
            transition: background-color 200ms var(--ease-base), color 200ms var(--ease-base) !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        .stRadio label, .stCheckbox label, .stSlider label, .stTextInput label, .stFileUploader label {{
            color: var(--text-secondary) !important;
            font-size: 14px !important;
        }}
        .stRadio div[role="radiogroup"] label span {{
            color: var(--text-primary) !important;
        }}

        .stButton > button {{
            background-color: var(--bg-elevated) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 8px !important;
            padding: 8px 12px !important;
            font-size: 14px !important;
            line-height: 20px !important;
            font-weight: 500 !important;
            transition: background-color 200ms var(--ease-base), transform 180ms var(--ease-base) !important;
        }}
        .stButton > button:hover {{
            background-color: var(--bg-hover) !important;
        }}
        .stButton > button:active {{
            transform: scale(0.98) !important;
        }}
        .stButton > button:focus-visible {{
            outline: 2px solid var(--accent) !important;
            outline-offset: 2px !important;
        }}

        .stTextInput input {{
            background-color: var(--bg-surface) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 8px !important;
            font-family: 'Geist Mono', monospace !important;
            font-size: 15px !important;
            line-height: 24px !important;
        }}
        .stTextInput input:focus {{
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 2px rgba(63, 143, 107, 0.25) !important;
        }}
        [data-testid="stMetric"] {{
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 12px !important;
            padding: 16px !important;
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--text-secondary) !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--text-primary) !important;
        }}
        [data-testid="stFileUploader"] {{
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 12px !important;
            padding: 16px !important;
        }}
        [data-testid="stFileUploader"] section {{
            background-color: var(--bg-elevated) !important;
            border-color: var(--border-strong) !important;
            color: var(--text-primary) !important;
        }}

        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 16px !important;
                padding-right: 16px !important;
            }}
            .app-title {{
                font-size: 24px;
                line-height: 32px;
            }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app_header(device_label: str, num_classes: int) -> None:
    """Tiêu đề gọn, không che bởi thanh header của Streamlit và không có khối giới thiệu thừa."""
    st.markdown(
        f"""
        <div class="app-header">
            <div class="app-kicker">
                {ICONS["math"]}
                <span>HMER Math Solver</span>
                <span class="app-meta">· {html.escape(device_label)} · {num_classes} lớp</span>
            </div>
            <div class="app-title" role="heading" aria-level="1">Nhận dạng và giải toán viết tay</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str, example_hint: str) -> None:
    """Trạng thái trống gọn, rõ hướng dẫn."""
    st.markdown(
        f"""
        <div class="hmer-empty">
            <p class="hmer-empty-title">{html.escape(title)}</p>
            <p class="hmer-empty-desc">{html.escape(description)}</p>
            <p class="hmer-empty-hint">{html.escape(example_hint)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )