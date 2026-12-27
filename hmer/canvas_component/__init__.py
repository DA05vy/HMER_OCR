"""Custom HTML5 Drawing Canvas component cho Streamlit (không phụ thuộc streamlit-drawable-canvas)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional

from PIL import Image
import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent
_canvas_func = components.declare_component("hmer_drawing_canvas", path=str(_FRONTEND_DIR))


def decode_data_url(data_url: str) -> Image.Image:
    """Chuyển chuỗi base64 'data:image/png;base64,...' thành ảnh PIL RGB."""
    header, encoded = data_url.split(",", 1)
    raw = base64.b64decode(encoded)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def drawing_canvas(
    *,
    width: int = 860,
    height: int = 240,
    stroke_width: int = 6,
    theme: str = "blackboard",
    ui_mode: str = "dark",
    realtime: bool = True,
    debounce_ms: int = 450,
    key: str = "hmer_canvas",
) -> Optional[dict]:
    """Hiển thị bảng vẽ HTML5 trong Streamlit.

    Trả về dict {"dataUrl": str, "strokes": int, "nonce": int} hoặc None khi bảng trống.
    """
    return _canvas_func(
        width=width,
        height=height,
        strokeWidth=stroke_width,
        theme=theme,
        uiMode=ui_mode,
        realtime=realtime,
        debounceMs=debounce_ms,
        key=key,
        default=None,
    )