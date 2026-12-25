"""HMER - Handwritten Math Expression Recognition & Solver.

Các module chính:
    hmer.vocab      : bảng từ vựng ký hiệu toán học (dùng cho CTC)
    hmer.models     : CNN + BiLSTM + CTC (CRNN) tự xây dựng
    hmer.data       : sinh dữ liệu tổng hợp, đọc dữ liệu có nhãn, collate
    hmer.decoding   : giải mã CTC (greedy, beam search)
    hmer.metrics    : CER, ExpRate
    hmer.solver     : chuẩn hóa chuỗi nhận dạng + giải toán từng bước bằng SymPy
    hmer.inference  : lớp Recognizer dùng cho dự đoán / giao diện web
"""

__version__ = "0.1.0"
