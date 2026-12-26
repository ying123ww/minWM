"""CPU dispatch regressions and optional CUDA parity for fixed-length Wan attention."""

import importlib
from types import SimpleNamespace

import pytest
import torch

wan_attention = importlib.import_module("minwm.modeling.wan21.layers.attention")


class _CudaReportedTensor(torch.Tensor):
    """CPU storage with a CUDA device report for exercising the dispatch boundary."""

    @property
    def device(self):
        return torch.device("cuda")

    def to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            args = (torch.device("cpu"), *args[1:])
        return super().to(*args, **kwargs)


class _TorchProxy:
    def __init__(self):
        self.length_allocations = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def tensor(self, *args, **kwargs):
        self.length_allocations += 1
        return torch.tensor(*args, **kwargs).as_subclass(_CudaReportedTensor)


def _plain(tensor):
    return tensor.as_subclass(torch.Tensor)


def _math_attention(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), dropout_p=0):
    out_dtype = q.dtype
    q, k, v = (_plain(x).float().transpose(1, 2) for x in (q, k, v))
    repeats = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(repeats, dim=1)
    v = v.repeat_interleave(repeats, dim=1)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    scores = q @ k.transpose(-1, -2) * scale
    query_position = torch.arange(q.shape[2], device=q.device)[:, None] + k.shape[2] - q.shape[2]
    key_position = torch.arange(k.shape[2], device=k.device)[None, :]
    keep = torch.ones_like(scores, dtype=torch.bool)
    if causal:
        keep = keep & (key_position <= query_position)
    if window_size[0] != -1:
        keep = keep & (key_position >= query_position - window_size[0])
    if window_size[1] != -1:
        keep = keep & (key_position <= query_position + window_size[1])
    probabilities = torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=-1)
    probabilities = torch.nan_to_num(probabilities)
    probabilities = torch.nn.functional.dropout(probabilities, p=dropout_p, training=True)
    return (probabilities @ v).transpose(1, 2).to(out_dtype)


def _install_kernels(monkeypatch, fa3_available=False, fa3_tuple=False):
    calls = []
    proxy = _TorchProxy()
    monkeypatch.setattr(wan_attention, "torch", proxy)
    monkeypatch.setattr(wan_attention, "FLASH_ATTN_2_AVAILABLE", True)
    monkeypatch.setattr(wan_attention, "FLASH_ATTN_3_AVAILABLE", fa3_available)

    def dense(q, k, v, *, backend, **kwargs):
        calls.append((backend, "dense", q, k, v, kwargs))
        args = {key: value for key, value in kwargs.items() if key != "deterministic"}
        out = _math_attention(q, k, v, **args)
        return (out, torch.empty(0)) if backend == 3 and fa3_tuple else out

    def varlen(q, k, v, *, backend, **kwargs):
        calls.append((backend, "varlen", q, k, v, kwargs))
        cu_q = _plain(kwargs["cu_seqlens_q"]).tolist()
        cu_k = _plain(kwargs["cu_seqlens_k"]).tolist()
        args = {
            key: value
            for key, value in kwargs.items()
            if key in ("softmax_scale", "causal", "window_size", "dropout_p")
        }
        out = torch.cat(
            [
                _math_attention(
                    q[qa:qb].unsqueeze(0),
                    k[ka:kb].unsqueeze(0),
                    v[ka:kb].unsqueeze(0),
                    **args,
                ).squeeze(0)
                for qa, qb, ka, kb in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:])
            ]
        )
        return (out, torch.empty(0)) if backend == 3 else out

    for name, backend in (("flash_attn", 2), ("flash_attn_interface", 3)):
        monkeypatch.setattr(
            wan_attention,
            name,
            SimpleNamespace(
                flash_attn_func=lambda *, backend=backend, **kw: dense(backend=backend, **kw),
                flash_attn_varlen_func=lambda *, backend=backend, **kw: varlen(
                    backend=backend, **kw
                ),
            ),
            raising=False,
        )
    return calls, proxy


@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal, window, dropout", [(False, (-1, -1), 0), (True, (2, 0), 0.2)])
def test_fa2_dense_matches_reference_output_and_gradients(
    monkeypatch, input_dtype, causal, window, dropout
):
    """Dense dispatch preserves dtype, masking, scaling, GQA and non-contiguous KV."""
    calls, proxy = _install_kernels(monkeypatch)
    torch.manual_seed(8)
    q = torch.randn(2, 4, 3, 8, dtype=input_dtype).transpose(1, 2).requires_grad_()
    k = torch.randn(2, 11, 2, 8, dtype=input_dtype)[:, :7].requires_grad_()
    v = torch.randn(2, 11, 2, 8, dtype=input_dtype)[:, :7].requires_grad_()
    inputs = (q, k, v)
    references = [x.detach().clone().requires_grad_() for x in inputs]
    dtype = input_dtype if input_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    options = dict(
        q_scale=0.75,
        softmax_scale=0.2,
        causal=causal,
        window_size=window,
        dropout_p=dropout,
        deterministic=True,
    )
    torch.manual_seed(19)
    actual = wan_attention.attention(
        *(x.as_subclass(_CudaReportedTensor) for x in inputs), **options
    )
    torch.manual_seed(19)
    expected = _math_attention(
        references[0].to(dtype) * 0.75,
        references[1].to(dtype),
        references[2].to(dtype),
        softmax_scale=0.2,
        causal=causal,
        window_size=window,
        dropout_p=dropout,
    ).to(input_dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    for x, ref in zip(inputs, references):
        torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
    assert proxy.length_allocations == 0
    assert len(calls) == 1
    backend, kind, _, passed_k, passed_v, kwargs = calls[0]
    assert (backend, kind) == (2, "dense")
    assert kwargs["deterministic"] is True
    if input_dtype != torch.float32:
        assert passed_k.data_ptr() == k.data_ptr()
        assert passed_v.data_ptr() == v.data_ptr()
        assert passed_k.stride() == k.stride()
        assert passed_v.stride() == v.stride()


@pytest.mark.parametrize("fa3_tuple", [False, True])
@pytest.mark.parametrize("version, expected_backend", [(None, 3), (2, 2), (3, 3)])
def test_backend_selection_and_fa3_result_formats(
    monkeypatch, fa3_tuple, version, expected_backend
):
    calls, proxy = _install_kernels(monkeypatch, fa3_available=True, fa3_tuple=fa3_tuple)
    torch.manual_seed(11)
    q, k, v = [torch.randn(2, length, 2, 8) for length in (3, 5, 5)]
    actual = wan_attention.flash_attention(
        *(x.as_subclass(_CudaReportedTensor) for x in (q, k, v)),
        version=version,
        q_scale=0.5,
        causal=True,
        deterministic=True,
    )
    expected = _math_attention(q.bfloat16() * 0.5, k.bfloat16(), v.bfloat16(), causal=True).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == q.shape
    assert calls[0][:2] == (expected_backend, "dense")
    assert calls[0][-1]["deterministic"] is True
    assert proxy.length_allocations == 0


def test_requested_fa3_falls_back_with_warning(monkeypatch):
    calls, _ = _install_kernels(monkeypatch)
    x = torch.randn(2, 3, 2, 8).as_subclass(_CudaReportedTensor)
    with pytest.warns(UserWarning, match="Flash attention 3 is not available"):
        wan_attention.flash_attention(x, x, x, version=3)
    assert calls[0][:2] == (2, "dense")


@pytest.mark.parametrize(
    "q_dtype, k_dtype, v_dtype, cast_dtype",
    [
        (torch.float32, torch.bfloat16, torch.float16, torch.bfloat16),
        (torch.float16, torch.float32, torch.bfloat16, torch.float16),
    ],
)
def test_dense_preserves_mixed_input_dtype_conversion(
    monkeypatch, q_dtype, k_dtype, v_dtype, cast_dtype
):
    calls, _ = _install_kernels(monkeypatch)
    torch.manual_seed(15)
    inputs = [torch.randn(2, 3, 2, 8).to(dtype) for dtype in (q_dtype, k_dtype, v_dtype)]
    actual = wan_attention.flash_attention(
        *(x.as_subclass(_CudaReportedTensor) for x in inputs), dtype=cast_dtype
    )
    converted = [x.to(cast_dtype) if x.dtype == torch.float32 else x for x in inputs]
    expected = _math_attention(*(x.to(v_dtype) for x in converted)).to(q_dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == q_dtype
    assert all(x.dtype == v_dtype for x in calls[0][2:5])


@pytest.mark.parametrize("supplied_lengths", ["q", "k", "both"])
def test_explicit_lengths_keep_varlen_and_exclude_padding(monkeypatch, supplied_lengths):
    calls, _ = _install_kernels(monkeypatch)
    torch.manual_seed(13)
    q, k, v = [torch.randn(2, length, 2, 8) for length in (3, 5, 5)]
    k_lengths = [2, 5] if supplied_lengths in ("k", "both") else [5, 5]
    q_lens = (
        torch.tensor([3, 3]).as_subclass(_CudaReportedTensor)
        if supplied_lengths in ("q", "both")
        else None
    )
    k_lens = (
        torch.tensor(k_lengths).as_subclass(_CudaReportedTensor)
        if supplied_lengths in ("k", "both")
        else None
    )
    actual = wan_attention.flash_attention(
        *(x.as_subclass(_CudaReportedTensor) for x in (q, k, v)), q_lens=q_lens, k_lens=k_lens
    )
    expected = torch.cat(
        [
            _math_attention(
                q[i : i + 1].bfloat16(),
                k[i : i + 1, :length].bfloat16(),
                v[i : i + 1, :length].bfloat16(),
            )
            for i, length in enumerate(k_lengths)
        ]
    ).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls[0][:2] == (2, "varlen")
    assert calls[0][3].shape[0] == sum(k_lengths)


@pytest.mark.parametrize("kwargs", [{"dropout_p": 0.2}, {"window_size": (2, 0)}])
def test_fa3_nondefault_options_retain_existing_varlen_behavior(monkeypatch, kwargs):
    calls, _ = _install_kernels(monkeypatch, fa3_available=True)
    x = torch.randn(2, 3, 2, 8).as_subclass(_CudaReportedTensor)
    actual = wan_attention.flash_attention(x, x, x, **kwargs)
    expected = _math_attention(x.bfloat16(), x.bfloat16(), x.bfloat16()).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls[0][:2] == (3, "varlen")
    assert "dropout_p" not in calls[0][-1]
    assert "window_size" not in calls[0][-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_dense_matches_attention_math_and_gradients(version, dtype):
    """Exercise real optional kernels against FP32 math when a suitable GPU is available."""
    if not getattr(wan_attention, f"FLASH_ATTN_{version}_AVAILABLE"):
        pytest.skip(f"FlashAttention {version} is unavailable")
    torch.manual_seed(21)
    inputs = [
        torch.randn(2, length, heads, 32, device="cuda", dtype=dtype, requires_grad=True)
        for length, heads in ((7, 4), (13, 2), (13, 2))
    ]
    refs = [x.detach().float().requires_grad_() for x in inputs]
    actual = wan_attention.flash_attention(
        *inputs, causal=True, version=version, deterministic=True
    )
    expected = _math_attention(*refs, causal=True).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    for actual_input, ref_input in zip(inputs, refs):
        torch.testing.assert_close(actual_input.grad.float(), ref_input.grad, rtol=3e-2, atol=3e-2)
