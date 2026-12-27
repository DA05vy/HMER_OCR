import math

import numpy as np
import pytest
import torch
from torch import nn

from hmer.data import ctc_collate
from hmer.decoding import beam_search_decode, collapse_ctc, greedy_decode
from hmer.metrics import character_error_rate, edit_distance, expression_accuracy
from hmer.models import CRNN, BidirectionalLSTM, reverse_padded
from hmer.vocab import Vocab


def test_vocab_tokenize_roundtrip():
    v = Vocab()
    tokens = v.tokenize("2x^2+3sqrt(x)<=7")
    assert tokens == ["2", "x", "^", "2", "+", "3", "sqrt", "(", "x", ")", "<=", "7"]
    assert v.tokenize("2 x ^ 2 + 3 sqrt ( x ) <= 7") == tokens
    assert v.tokenize("2,5+3!!=0") == ["2", ",", "5", "+", "3", "!", "!=", "0"]
    assert v.decode(v.encode(tokens)) == tokens
    assert v.blank_id == 0 and v.tokens[0] == "<blank>"
    with pytest.raises(ValueError):
        v.tokenize("2a+1")


@pytest.mark.parametrize("impl", ["torch", "scratch"])
def test_crnn_forward_shapes(impl):
    vocab = Vocab()
    model = CRNN(num_classes=len(vocab), img_height=64, cnn_out=64, rnn_hidden=32, rnn_impl=impl).eval()
    x = torch.randn(2, 1, 64, 128)
    log_probs, lengths = model(x, torch.tensor([128, 96]))
    assert log_probs.shape == (32, 2, len(vocab))
    assert lengths.tolist() == [32, 24]
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(32, 2), atol=1e-5)


def test_crnn_rejects_wrong_height():
    model = CRNN(num_classes=10, img_height=64, cnn_out=32, rnn_hidden=16)
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 32, 64))


def test_reverse_padded():
    x = torch.arange(5).float().view(5, 1, 1).repeat(1, 2, 1)  # (T=5, B=2, 1)
    out = reverse_padded(x, torch.tensor([5, 3]))
    assert out[:, 0, 0].tolist() == [4, 3, 2, 1, 0]
    assert out[:, 1, 0].tolist() == [2, 1, 0, 3, 4]  # chỉ đảo 3 bước hợp lệ


def test_scratch_lstm_matches_torch_lstm():
    """LSTM tự cài đặt phải cho kết quả giống nn.LSTM khi dùng chung trọng số."""
    torch.manual_seed(0)
    ref = BidirectionalLSTM(8, 16, 5, impl="torch").eval()
    mine = BidirectionalLSTM(8, 16, 5, impl="scratch").eval()
    mine.rnn.load_from_torch(ref.rnn)
    mine.linear.load_state_dict(ref.linear.state_dict())
    x = torch.randn(7, 3, 8)
    lengths = torch.tensor([7, 5, 2])
    with torch.no_grad():
        a, b = ref(x, lengths), mine(x, lengths)
    for i, n in enumerate(lengths.tolist()):
        assert torch.allclose(a[:n, i], b[:n, i], atol=1e-5)


def test_ctc_loss_backward():
    vocab = Vocab()
    model = CRNN(num_classes=len(vocab), cnn_out=64, rnn_hidden=32)
    batch = ctc_collate([
        (torch.rand(1, 64, 120), vocab.encode(["2", "x", "=", "4"]), "2 x = 4"),
        (torch.rand(1, 64, 80), vocab.encode(["1", "1"]), "1 1"),
    ])
    log_probs, lengths = model(batch["images"], batch["widths"])
    loss = nn.CTCLoss(blank=0, zero_infinity=True)(log_probs, batch["targets"], lengths,
                                                   batch["target_lengths"])
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_model_can_overfit_tiny_batch():
    """Kiểm tra nhanh toàn bộ pipeline học được: loss giảm mạnh trên 2 mẫu cố định."""
    torch.manual_seed(0)
    vocab = Vocab()
    model = CRNN(num_classes=len(vocab), cnn_out=64, rnn_hidden=32, dropout=0.0)
    batch = ctc_collate([
        (torch.rand(1, 64, 96), vocab.encode(["1", "+", "2"]), "1 + 2"),
        (torch.rand(1, 64, 96), vocab.encode(["x", "=", "3"]), "x = 3"),
    ])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CTCLoss(blank=0, zero_infinity=True)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        lp, lens = model(batch["images"], batch["widths"])
        loss = crit(lp, batch["targets"], lens, batch["target_lengths"])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def _one_hot_log_probs(seq, num_classes=5, eps=1e-4):
    probs = np.full((len(seq), num_classes), eps)
    for t, c in enumerate(seq):
        probs[t, c] = 1.0
    probs /= probs.sum(axis=1, keepdims=True)
    return np.log(probs)


def test_ctc_decoders():
    seq = [0, 1, 1, 0, 1, 2, 2, 0]  # -> 1 1 2
    assert collapse_ctc(seq) == [1, 1, 2]
    lp = torch.from_numpy(_one_hot_log_probs(seq)).float().unsqueeze(1)  # (T,1,C)
    assert greedy_decode(lp, torch.tensor([len(seq)])) == [[1, 1, 2]]
    ids, score = beam_search_decode(lp[:, 0], beam_width=5)
    assert ids == [1, 1, 2] and score <= 0


def test_metrics():
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert character_error_rate([["1", "+"]], [["1", "+", "2"]]) == pytest.approx(1 / 3)
    assert expression_accuracy([["a"], ["b"]], [["a"], ["c"]]) == 0.5
