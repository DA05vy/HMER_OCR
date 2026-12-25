"""Dataset đọc ảnh biểu thức có sẵn nhãn (ảnh tự sinh ra đĩa, CROHME đã render, ảnh tự thu thập...).

Định dạng file nhãn (UTF-8), mỗi dòng:   <đường dẫn ảnh><TAB><nhãn>
    images/000001.png	2 x + 3 = 7
    images/000002.png	x^2-5x+6=0
Nhãn có thể viết cách hoặc viết liền; đường dẫn ảnh tính tương đối so với `images_root`
(mặc định là thư mục chứa file nhãn).
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

from torch.utils.data import Dataset

from ..image_ops import load_image, pad_for_ctc, preprocess_image
from ..vocab import Vocab


class LabeledImageDataset(Dataset):
    def __init__(
        self,
        labels_file: str | Path,
        vocab: Vocab,
        img_height: int = 64,
        images_root: Optional[str | Path] = None,
    ):
        labels_file = Path(labels_file)
        root = Path(images_root) if images_root else labels_file.parent
        self.vocab = vocab
        self.img_height = img_height
        self.samples: list[tuple[Path, list[str]]] = []
        skipped = 0
        with open(labels_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line.strip() or line.startswith("#"):
                    continue
                if "\t" in line:
                    path, label = line.split("\t", 1)
                else:
                    parts = line.split(maxsplit=1)
                    if len(parts) < 2:
                        skipped += 1
                        continue
                    path, label = parts
                try:
                    tokens = vocab.tokenize(label)
                except ValueError:
                    skipped += 1
                    continue
                if tokens:
                    self.samples.append((root / path, tokens))
                else:
                    skipped += 1
        if skipped:
            warnings.warn(f"{labels_file}: bỏ qua {skipped} dòng (nhãn rỗng hoặc ký hiệu ngoài từ vựng)")
        if not self.samples:
            raise RuntimeError(f"Không có mẫu hợp lệ trong {labels_file}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, tokens = self.samples[idx]
        x = pad_for_ctc(preprocess_image(load_image(path), self.img_height), tokens)
        return x, self.vocab.encode(tokens), " ".join(tokens)
