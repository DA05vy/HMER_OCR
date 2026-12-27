"""Giao diện Web Streamlit: Nhận dạng & Giải Công thức Toán học Viết tay (HMER).

Hỗ trợ đồng thời:
  1. Bảng đen viết tay trực tiếp bằng chuột / bút cảm ứng (nhận dạng thời gian thực).
  2. Tải ảnh chụp vở bài tập hoặc ảnh vẽ tay (có tùy chọn lọc Gaussian + nhị phân hóa Otsu).
  3. Nhập biểu thức trực tiếp để kiểm thử Gia sư ảo SymPy.

Chạy từ thư mục `source/`:
    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import streamlit as st

from hmer.canvas_component import decode_data_url, drawing_canvas
from hmer.image_ops import has_ink, ink_array, ink_to_tensor, tensor_to_pil
from hmer.inference import Recognizer
from hmer.solver import MathSolver

SOURCE_DIR = Path(__file__).resolve().parent


def resolve_default_checkpoint() -> Path:
    """Chọn thẳng checkpoint huấn luyện trên dữ liệu viết tay thật (ưu tiên checkpoints_kaggle/best.pt)."""
    preferred = SOURCE_DIR / "checkpoints_kaggle" / "best.pt"
    if preferred.is_file():
        return preferred

    candidates = sorted(SOURCE_DIR.glob("checkpoints*/best.pt")) + sorted(SOURCE_DIR.glob("checkpoints*/*.pt"))
    for p in candidates:
        if p.is_file() and read_checkpoint_source_hint(p) in {"kaggle", "mixed", "labels"}:
            return p
    for p in candidates:
        if p.is_file():
            return p
    return preferred


def read_checkpoint_source_hint(ckpt_path: Path) -> str | None:
    args_file = ckpt_path.parent / "train_args.json"
    if not args_file.is_file():
        return None
    try:
        data = json.loads(args_file.read_text(encoding="utf-8"))
        return data.get("source")
    except Exception:
        return None


@st.cache_resource(show_spinner="Đang nạp mô hình CRNN...")
def load_recognizer(checkpoint_path: str, device: str) -> Recognizer:
    return Recognizer(checkpoint_path, device=device, beam_width=10)


@st.cache_resource
def get_solver() -> MathSolver:
    return MathSolver()


def render_recognition_and_solution(
    image: Image.Image,
    recognizer: Recognizer,
    solver: MathSolver,
    *,
    beam_width: int,
    denoise: bool,
    binarize: bool,
    state_prefix: str,
    image_signature: str,
) -> None:
    """Chạy tiền xử lý -> CRNN nhận dạng -> cho phép chỉnh sửa -> SymPy giải từng bước."""
    ink = ink_array(image, denoise=denoise, binarize=binarize)
    if not has_ink(ink):
        st.info("Chưa phát hiện nét chữ trên ảnh. Hãy viết rõ nét hơn hoặc kiểm tra lại ảnh đầu vào.")
        return

    tensor = ink_to_tensor(ink, recognizer.config.img_height, drop_outliers=binarize)
    preview_img = tensor_to_pil(tensor)
    rec = recognizer.recognize(image, beam_width=beam_width, denoise=denoise, binarize=binarize)

    col_orig, col_proc = st.columns(2)
    with col_orig:
        st.caption("Ảnh đầu vào")
        st.image(image, width="stretch")
    with col_proc:
        mode_note = "Gaussian + Otsu" if (denoise and binarize) else "Đảo màu + Cắt vùng"
        st.caption(f"Ảnh sau tiền xử lý ({mode_note}, cao {preview_img.height}×{preview_img.width} px)")
        st.image(preview_img, width="stretch")

    m1, m2, m3 = st.columns(3)
    m1.metric("Chuỗi nhận dạng (CRNN)", rec.text if rec.text else "(trống)")
    m2.metric("Độ tin cậy", f"{rec.confidence:.1%}")
    m3.metric("Thời gian suy luận", f"{rec.elapsed_ms:.1f} ms")

    if not rec.tokens:
        st.warning("Mô hình không nhận ra ký hiệu nào. Hãy viết to, rõ, tách nhẹ các ký tự hoặc thử tắt/bật Otsu.")
        return

    # Cho phép người dùng kiểm tra và chỉnh sửa nhanh chuỗi OCR trước khi giải
    sig_key = f"{state_prefix}_last_sig"
    expr_key = f"{state_prefix}_expr_input"
    if st.session_state.get(sig_key) != image_signature:
        st.session_state[sig_key] = image_signature
        st.session_state[expr_key] = rec.text

    edited_expr = st.text_input(
        "Công thức đưa vào bộ giải (có thể sửa nhanh nếu mô hình nhận nhầm ký tự):",
        key=expr_key,
    )

    st.divider()
    st.subheader("Lời giải từng bước (Gia sư ảo SymPy)")
    target = rec.tokens if edited_expr.strip() == rec.text else edited_expr.strip()
    if not target:
        st.info("Nhập công thức để giải.")
        return
    result = solver.solve(target)
    if result.error:
        st.error(f"Không thể phân tích cú pháp biểu thức: {result.error}")
        st.caption("Bạn có thể chỉnh sửa lại công thức ở ô phía trên rồi nhấn Enter để giải lại.")
    else:
        st.markdown(result.to_markdown())


def main() -> None:
    st.set_page_config(
        page_title="HMER – Nhận dạng & Giải Toán Viết Tay",
        page_icon=" ",
        # page_icon="🧮",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.title(" Hệ thống Nhận dạng & Giải Công thức Toán học Viết tay ")
    st.caption(
        "Mô hình CRNN (CNN + BiLSTM + CTC) tự xây dựng trên PyTorch kết hợp Gia sư ảo giải toán từng bước bằng SymPy."
    )

    # ---------------- Sidebar cấu hình ----------------
    with st.sidebar:
        st.header(" Cấu hình mô hình ")
        ckpt_path = resolve_default_checkpoint()
        beam_width = st.slider(
            "Beam Width (CTC Decoder)",
            min_value=1,
            max_value=20,
            value=10,
            help="1 = Greedy Decoding; > 1 = CTC Prefix Beam Search (chính xác hơn).",
        )

        recognizer: Recognizer | None = None
        if ckpt_path.is_file():
            recognizer = load_recognizer(str(ckpt_path), "auto")
            rel_ckpt = ckpt_path.relative_to(SOURCE_DIR).as_posix()
            dev_label = "GPU (CUDA)" if recognizer.device.type == "cuda" else "CPU"
            st.success(
                f"**Mô hình:** `{rel_ckpt}`\n\n"
                f"**Thiết bị:** {dev_label} | "
                f"Cao {recognizer.config.img_height}px | "
                f"{len(recognizer.vocab)} lớp"
            )
            train_src = read_checkpoint_source_hint(ckpt_path)
            if train_src == "font":
                st.warning(
                    "Checkpoint hiện tại được huấn luyện trên dữ liệu **font**. "
                    "Hãy đặt checkpoint dữ liệu thật tại `checkpoints_kaggle/best.pt`."
                )
        else:
            st.error(f"Không tìm thấy file checkpoint: `{ckpt_path}`")

        st.divider()
        st.subheader("📝 Ký hiệu hỗ trợ")
        st.markdown(
            "- Số & biến: `0–9`, dấu phẩy thập phân `,`, `x`, `y`, `z`, `pi`\n"
            "- Phép toán: `+`, `-`, `*`, `/`, `=`, `(`, `)`, số mũ `^`, giai thừa `!`\n"
            "- Hàm & BPT: `sqrt`, `sin`, `cos`, `tan`, `log`, `<`, `>`, `<=`, `>=`, `!=`"
        )
        st.caption(
            "Mẹo viết: Viết công thức trên 1 dòng, ký tự rõ và tách nhẹ nhau. "
            "Số mũ (như x²) viết nhỏ và cao hơn dòng chính."
        )

    solver = get_solver()
    tab_draw, tab_upload, tab_text = st.tabs([
        "🖍️ Bảng đen viết tay",
        "🖼️ Tải ảnh chụp / file ảnh",
        "⌨️ Nhập công thức trực tiếp",
    ])

    # ---------------- Tab 1: Bảng đen viết tay ----------------
    with tab_draw:
        board_style = st.radio(
            "Kiểu bảng vẽ",
            options=["blackboard", "whiteboard"],
            format_func=lambda v: "Bảng đen (phấn trắng)" if v == "blackboard" else "Bảng trắng (bút đen)",
            horizontal=True,
        )

        canvas_res = drawing_canvas(
            width=860,
            height=240,
            stroke_width=4,
            theme=board_style,
            realtime=False,
            debounce_ms=450,
            key="main_blackboard",
        )

        if recognizer is None:
            st.warning("Chưa tìm thấy checkpoint `checkpoints_kaggle/best.pt` để nhận dạng nét vẽ.")
        elif canvas_res and canvas_res.get("dataUrl"):
            drawn_img = decode_data_url(canvas_res["dataUrl"])
            render_recognition_and_solution(
                drawn_img,
                recognizer,
                solver,
                beam_width=beam_width,
                denoise=False,
                binarize=False,
                state_prefix="draw",
                image_signature=f"{canvas_res.get('nonce')}_{beam_width}",
            )
        else:
            st.info("Hãy dùng chuột hoặc bút cảm ứng viết một biểu thức lên bảng rồi bấm **Nhận dạng & Giải** (ví dụ: `2x + 3 = 7` hoặc `x^2 - 5x + 6 = 0`).")

    # ---------------- Tab 2: Tải ảnh lên ----------------
    with tab_upload:
        col_up, col_opt = st.columns([2, 1])
        with col_up:
            uploaded = st.file_uploader(
                "Chọn ảnh công thức toán (PNG, JPG, BMP, WEBP)",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
            )
        with col_opt:
            use_photo_preprocess = st.checkbox(
                "Chế độ ảnh chụp (Lọc Gaussian + Nhị phân hóa Otsu)",
                value=False,
                help="Khử nhiễu hạt từ camera và tách nét mực khỏi nền giấy chụp không đều sáng.",
            )

        # # Cho phép chọn nhanh ảnh mẫu có sẵn trong data/synth_preview/images để demo nhanh
        # sample_dir = SOURCE_DIR / "data" / "synth_preview" / "images"
        # sample_files = sorted(sample_dir.glob("*.png"))[:20] if sample_dir.is_dir() else []
        # chosen_sample = None
        # if uploaded is None and sample_files:
        #     labels = ["(Chưa chọn ảnh mẫu)"] + [f.name for f in sample_files]
        #     pick = st.selectbox("Hoặc chọn nhanh ảnh mẫu có sẵn để chạy thử:", labels)
        #     if pick != labels[0]:
        #         chosen_sample = sample_dir / pick

        target_img: Image.Image | None = None
        img_sig = ""
        if uploaded is not None:
            with Image.open(uploaded) as im:
                target_img = im.copy()
            img_sig = f"up_{uploaded.name}_{uploaded.size}_{use_photo_preprocess}_{beam_width}"
        # elif chosen_sample is not None:
        #     with Image.open(chosen_sample) as im:
        #         target_img = im.copy()
        #     img_sig = f"sample_{chosen_sample.name}_{use_photo_preprocess}_{beam_width}"

        if recognizer is None:
            st.warning("Chưa tìm thấy checkpoint `checkpoints_kaggle/best.pt` để nhận dạng ảnh.")
        elif target_img is not None:
            render_recognition_and_solution(
                target_img,
                recognizer,
                solver,
                beam_width=beam_width,
                denoise=use_photo_preprocess,
                binarize=use_photo_preprocess,
                state_prefix="upload",
                image_signature=img_sig,
            )
        else:
            st.info("Tải ảnh chụp vở bài tập hoặc ảnh vẽ tay từ máy tính để hệ thống nhận dạng và giải tự động.")

    # ---------------- Tab 3: Nhập công thức trực tiếp ----------------
    with tab_text:
        examples = [
            "x^2 - 5x + 6 = 0",
            "2x + 3 = 7",
            "sqrt(x) = x - 2",
            "1/(x - 1) = 2",
            "2x + 1 < 5",
            "sin(x) = 1/2",
        ]
        st.caption("Chọn nhanh ví dụ:")
        ex_cols = st.columns(len(examples))
        for col, ex in zip(ex_cols, examples):
            if col.button(ex, width="stretch"):
                st.session_state["direct_expr"] = ex

        expr = st.text_input(
            "Nhập biểu thức hoặc phương trình:",
            value=st.session_state.get("direct_expr", "x^2 - 5x + 6 = 0"),
            key="direct_expr",
        )
        if expr.strip():
            res = solver.solve(expr.strip())
            if res.error:
                st.error(res.error)
            else:
                st.markdown(res.to_markdown())


if __name__ == "__main__":
    main()
