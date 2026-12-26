# HMER – Nhận dạng & Giải công thức toán viết tay

Hệ thống nhận dạng ảnh công thức toán học viết tay đầu-cuối (CRNN: CNN + BiLSTM + CTC Loss tự xây dựng trên PyTorch) và giải từng bước kèm LaTeX bằng SymPy.

## Cấu trúc thư mục

```text
source/
├── hmer/                      # Package chính
│   ├── vocab.py               # Bảng từ vựng 33 lớp (32 ký hiệu + <blank>)
│   ├── config.py              # ModelConfig (lưu kèm checkpoint)
│   ├── image_ops.py           # Tiền xử lý ảnh: lọc Gaussian, nhị phân hóa Otsu, đảo màu, cắt sát, resize cao 64px
│   ├── canvas_component/      # Bảng vẽ HTML5 nhúng vào Streamlit
│   ├── models/
│   │   ├── cnn.py             # Feature Extraction (Conv2d + BatchNorm + ReLU + MaxPool)
│   │   ├── rnn.py             # Sequence Modeling (BiLSTM: nn.LSTM hoặc LSTMCellScratch)
│   │   └── crnn.py            # Ghép CNN + BiLSTM -> log_softmax cho CTC
│   ├── decoding.py            # Giải mã CTC (Greedy & Prefix Beam Search)
│   ├── metrics.py             # CER, ExpRate
│   ├── data/                  # Dataset & collate động cho CTC
│   ├── solver/
│   │   ├── normalizer.py      # Chuẩn hóa chuỗi nhận dạng -> cú pháp SymPy
│   │   └── step_solver.py     # MathSolver: giải từng bước bằng tiếng Việt + LaTeX
│   └── inference.py           # Recognizer: nạp checkpoint, nhận dạng ảnh
├── app.py                     # Giao diện Web Streamlit (bảng đen vẽ tay, tải ảnh, giải toán)
├── predict.py                 # Nhận dạng ảnh + giải (CLI)
├── solve.py                   # Chạy riêng bộ giải SymPy (CLI)
├── train.py                   # Script huấn luyện mô hình
├── generate_dataset.py        # Sinh dữ liệu ảnh biểu thức tổng hợp
└── tests/                     # Unit tests (pytest)
```

## Cài đặt & Chạy

Yêu cầu **Python 3.10 – 3.12**.

```powershell
cd source
python -m venv .venv
.venv\Scripts\activate

# Cài PyTorch (chọn bản CUDA phù hợp tại pytorch.org nếu có GPU NVIDIA)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

```
<!-- # Kiểm thử hệ thống
pytest -->


### 1. Chạy giao diện Web (Streamlit)

```powershell
python -m streamlit run app.py
```

- Tự động nạp checkpoint tại `checkpoints_kaggle/best.pt`.
- Hỗ trợ 3 tab: **Bảng đen viết tay**, **Tải ảnh chụp / file ảnh** và **Nhập công thức trực tiếp**.

<!-- ### 2. Chạy qua dòng lệnh (CLI)

**Nhận dạng ảnh và giải:**
```powershell
# Ảnh sạch / ảnh bảng vẽ
python predict.py data/synth_preview/images/000001.png --checkpoint checkpoints_kaggle/best.pt --beam-width 10

# Ảnh chụp vở bài tập (bật lọc nhiễu Gaussian + Otsu)
python predict.py anh_chup.jpg --checkpoint checkpoints_kaggle/best.pt --beam-width 10 --photo
```

**Chạy riêng bộ giải SymPy:**
```powershell
python solve.py "x^2-5x+6=0" "2x+3=7" "sqrt(x)=x-2" "1/(x-1)=2" "2x+1<5"
python solve.py --markdown "x^2+1=0"
``` -->

Dạng toán hỗ trợ: biểu thức số, rút gọn đa thức, kiểm tra đẳng thức, phương trình bậc nhất, bậc hai ($\Delta$), bậc cao (phân tích nhân tử hữu tỉ), chứa ẩn ở mẫu (ĐKXĐ), chứa căn/logarit (thử lại nghiệm), lượng giác và bất phương trình một ẩn.

## Luồng hoạt động

```mermaid
flowchart LR
    A["Ảnh viết tay / Bảng vẽ"] --> B["Tiền xử lý (đảo màu, Otsu, cao 64px)"]
    B --> C["CRNN + Giải mã CTC"]
    C --> D["Chuẩn hóa chuỗi"]
    D --> E["SymPy giải từng bước"]
```

## Giới hạn hiện tại

- **Cấu trúc 1 chiều (CTC):** Mô hình đọc đặc trưng theo trục ngang nên xử lý tốt biểu thức trên một dòng và số mũ đơn giản (`^`), chưa hỗ trợ công thức 2 chiều lồng nhau như phân số xếp dọc, căn có gạch ngang dài, tích phân hay ma trận.
- **Phạm vi ký hiệu (33 lớp):** Chỉ hỗ trợ `0–9`, biến `x, y, z`, hằng `pi`, phép toán `+ - * / = ( ) ^`, hàm `sqrt, sin, cos, tan, log`, và các dấu `<, >, <=, >=, !=`.
- **Khoảng cách miền dữ liệu:** Dữ liệu huấn luyện ghép từ các ký hiệu đơn lẻ nên có thể giảm độ chính xác với chữ viết tay dính nét liền mạch hoặc ảnh chụp thiếu sáng/nghiêng nhiều.

