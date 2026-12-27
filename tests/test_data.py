import numpy as np
import pytest
import torch

from hmer.data import ExpressionGenerator, FontSymbolSource, SyntheticExpressionDataset, ctc_collate
from hmer.data.synthetic import ExpressionRenderer, SymbolSource
from hmer.image_ops import has_ink, ink_array, min_ctc_frames, otsu_threshold, preprocess_image, tensor_to_pil
from hmer.vocab import DEFAULT_TOKENS, VIRTUAL_TOKENS, Vocab


class BoxSymbolSource(SymbolSource):
    """Nguồn ký hiệu giả (hình chữ nhật) để test không phụ thuộc font / dữ liệu."""

    @property
    def tokens(self):
        return set(DEFAULT_TOKENS) - VIRTUAL_TOKENS

    def sample(self, token, rng):
        arr = np.full((40, 30), 255, np.uint8)
        arr[5:35, 5:25] = 0
        return arr


def test_generator_tokens_in_vocab():
    vocab = Vocab()
    gen = ExpressionGenerator()
    rng = np.random.default_rng(0)
    for _ in range(300):
        tokens = gen.sample(rng)
        assert all(t in vocab for t in tokens)


def test_generator_respects_available_tokens():
    gen = ExpressionGenerator(available_tokens=list("0123456789") + ["+", "-", "x", "="])
    rng = np.random.default_rng(1)
    for _ in range(100):
        assert set(gen.sample(rng)) <= set("0123456789+-x=^")


def test_generator_balanced_rare_tokens():
    """Các ký hiệu từng bị hiếm (pi, sin, cos, tan, log, BPT) phải xuất hiện đủ đều."""
    from collections import Counter
    gen = ExpressionGenerator()
    rng = np.random.default_rng(42)
    counts = Counter()
    n = 2000
    for _ in range(n):
        counts.update(set(gen.sample(rng)))
    for tok in ("pi", "sin", "cos", "tan", "log", "<", ">", "<=", ">=", "!="):
        assert counts[tok] >= int(n * 0.01), f"{tok} xuất hiện quá ít: {counts[tok]}/{n}"


def test_preprocess_inverts_and_resizes():
    from PIL import Image
    img = Image.new("L", (200, 80), 255)
    img.paste(0, (50, 20, 150, 60))  # nét đen trên nền trắng
    x = preprocess_image(img, 64)
    assert x.shape[0] == 1 and x.shape[1] == 64
    assert x.max() > 0.9 and x[:, 0, 0].item() < 0.1  # nét sáng, nền tối


def test_otsu_and_photo_preprocess():
    from PIL import Image
    rng = np.random.default_rng(42)
    # Giả lập ảnh chụp giấy sáng (nền ~215 có nhiễu hạt) và nét bút tối (~35)
    arr = rng.normal(215, 10, size=(80, 220)).clip(0, 255).astype(np.uint8)
    arr[20:60, 40:180] = rng.normal(35, 10, size=(40, 140)).clip(0, 255).astype(np.uint8)
    thresh = otsu_threshold(arr)
    assert 60 <= thresh <= 190

    ink = ink_array(Image.fromarray(arr, mode="L"), denoise=True, binarize=True)
    assert has_ink(ink)
    assert set(np.unique(ink).tolist()) <= {0, 255}
    assert ink[40, 100] == 255 and ink[5, 5] == 0

    x = preprocess_image(Image.fromarray(arr, mode="L"), 64, denoise=True, binarize=True)
    assert x.shape[0] == 1 and x.shape[1] == 64
    pil_prev = tensor_to_pil(x)
    assert pil_prev.height == 64 and pil_prev.mode == "L"

    # Ảnh đồng nhất (bảng trắng trống) phải trả về không có nét chữ
    blank = np.full((60, 120), 240, dtype=np.uint8)
    blank_ink = ink_array(blank, denoise=True, binarize=True)
    assert not has_ink(blank_ink)

    # Ảnh bảng đen xanh (#14261d, độ sáng ~32) phải được chuẩn hóa nền về 0
    board = Image.new("RGB", (200, 80), (0x14, 0x26, 0x1D))
    board.paste((248, 250, 252), (40, 20, 160, 60))
    board_ink = ink_array(board, denoise=False, binarize=False)
    assert board_ink[0, 0] == 0 and board_ink[40, 100] > 240

    # Ảnh chụp giấy bị tối bóng (median < 127, trên sáng ~160, dưới tối ~50) + nét mực tối ~10
    grad = np.linspace(160, 50, 160, dtype=np.float32)[:, None] * np.ones((1, 300), dtype=np.float32)
    grad[70:76, 80:220] = 10.0  # nét mực nằm ở vùng nền tối bóng
    shadow_ink = ink_array(Image.fromarray(grad.astype(np.uint8), mode="L"), denoise=True, binarize=True)
    assert shadow_ink[73, 150] == 255 and shadow_ink[10, 10] == 0 and shadow_ink[150, 10] == 0

    # Vệt bóng ở góc trên-trái hoặc chấm bụi tách rời phải bị bỏ qua khi drop_outliers=True
    with_smudge = np.zeros((200, 400), dtype=np.uint8)
    with_smudge[4:10, 8:40] = 255      # vệt bóng góc trên-trái
    with_smudge[110:170, 30:370] = 255  # dòng công thức chính
    from hmer.image_ops import crop_to_ink
    cropped = crop_to_ink(with_smudge, drop_outliers=True)
    assert cropped.shape == (60, 340)


def test_synthetic_dataset_and_collate():
    vocab = Vocab()
    ds = SyntheticExpressionDataset(BoxSymbolSource(), vocab, size=8, deterministic=True)
    x0, ids0, text0 = ds[0]
    x0b, ids0b, _ = ds[0]
    assert torch.equal(x0, x0b) and ids0 == ids0b  # deterministic
    assert x0.shape[1] == 64
    assert x0.shape[-1] // 4 >= min_ctc_frames(ids0)
    batch = ctc_collate([ds[i] for i in range(4)])
    assert batch["images"].shape[0] == 4 and batch["images"].shape[-1] % 4 == 0
    assert batch["targets"].numel() == batch["target_lengths"].sum().item()


def test_renderer_superscript_is_raised():
    rng = np.random.default_rng(0)
    r = ExpressionRenderer(BoxSymbolSource(), augment=False)
    plain = np.asarray(r.render(["x", "2"], rng))
    sup = np.asarray(r.render(["x", "^", "2"], rng))
    assert sup.shape[0] > plain.shape[0]  # số mũ nâng lên làm ảnh cao hơn


def test_renderer_sqrt_overbar():
    rng = np.random.default_rng(0)
    r_bar = ExpressionRenderer(BoxSymbolSource(), augment=False, sqrt_overbar_prob=1.0)
    r_par = ExpressionRenderer(BoxSymbolSource(), augment=False, sqrt_overbar_prob=0.0)
    img_bar = np.asarray(r_bar.render(["sqrt", "(", "x", "+", "1", ")", "=", "2"], rng))
    img_par = np.asarray(r_par.render(["sqrt", "(", "x", "+", "1", ")", "=", "2"], rng))
    # Dạng gạch trùm đầu không vẽ 2 ngoặc và kéo gạch ngang lên phía trên -> ảnh cao hơn và hẹp hơn
    assert img_bar.shape[0] > 50 and img_bar.min() == 0
    assert img_bar.shape[1] < img_par.shape[1]


def test_font_source_if_available():
    try:
        src = FontSymbolSource()
    except RuntimeError:
        pytest.skip("Không có font trên máy")
    rng = np.random.default_rng(0)
    for tok in ["2", "x", "+", "=", "sqrt", "*"]:
        arr = src.sample(tok, rng)
        assert arr.ndim == 2 and arr.min() < 128
