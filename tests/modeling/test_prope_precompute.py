"""Prepared PRoPE geometry matches independent projections and retains camera gradients."""

import pytest
import torch

from minwm.modeling.common import prope


def _cameras(pose, focal):
    angle, tx, ty, tz = pose.unbind(-1)
    zero = torch.zeros_like(angle)
    one = torch.ones_like(angle)
    cosine, sine = angle.cos(), angle.sin()
    viewmats = torch.stack(
        [
            torch.stack([cosine, -sine, zero, tx], dim=-1),
            torch.stack([sine, cosine, zero, ty], dim=-1),
            torch.stack([zero, zero, one, tz], dim=-1),
            torch.stack([zero, zero, zero, one], dim=-1),
        ],
        dim=-2,
    )
    if focal is None:
        return viewmats, None
    fx, fy = focal.unbind(-1)
    Ks = torch.stack(
        [
            torch.stack([fx, zero, one * 0.3], dim=-1),
            torch.stack([zero, fy, one * 0.2], dim=-1),
            torch.stack([zero, zero, one], dim=-1),
        ],
        dim=-2,
    )
    return viewmats, Ks


def _apply_reference(features, matrix):
    batch, heads, length, dim = features.shape
    cameras = matrix.shape[1]
    blocks = features.reshape(batch, heads, cameras, length // cameras, dim // 4, 4)
    return torch.matmul(blocks, matrix.transpose(-1, -2)[:, None, :, None]).reshape_as(features)


def _reference(q, k, v, output, viewmats, Ks):
    if Ks is None:
        projection = viewmats
    else:
        one = torch.ones_like(Ks[..., 0, 0])
        intrinsics = torch.diag_embed(torch.stack([Ks[..., 0, 0], Ks[..., 1, 1], one, one], -1))
        projection = intrinsics @ viewmats
    inverse = torch.linalg.inv(projection)
    return (
        _apply_reference(q, projection.transpose(-1, -2)),
        _apply_reference(k, inverse),
        _apply_reference(v, inverse),
        _apply_reference(output, projection),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("head_dim", [8, 16, 32])
@pytest.mark.parametrize("with_intrinsics", [False, True])
@pytest.mark.parametrize("token_cameras", [False, True])
def test_prepared_geometry_matches_reference_and_gradients(
    dtype, head_dim, with_intrinsics, token_cameras
):
    """Nontrivial cameras work in frame/token layouts with noncontiguous Q/K/V."""
    torch.manual_seed(82)
    pose = (torch.randn(2, 2, 4, dtype=dtype) * 0.3).requires_grad_()
    focal = (torch.rand(2, 2, 2, dtype=dtype) + 0.8).requires_grad_()
    viewmats, Ks = _cameras(pose, focal if with_intrinsics else None)
    if token_cameras:
        viewmats = viewmats.repeat_interleave(3, dim=1)
        Ks = Ks.repeat_interleave(3, dim=1) if Ks is not None else None
    q, k, v, output = [
        torch.randn(2, 6, 3, head_dim, dtype=dtype).transpose(1, 2).requires_grad_()
        for _ in range(4)
    ]
    geometry = prope.prepare_prope_geometry(viewmats=viewmats, Ks=Ks)
    assert geometry.projection.device == viewmats.device
    assert geometry.projection.dtype == viewmats.dtype
    assert geometry.inverse_projection.grad_fn is not None
    prepared_qkv = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks, prope_geometry=geometry)
    prepared = (*prepared_qkv[:3], prepared_qkv[3](output))
    direct_qkv = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks)
    direct = (*direct_qkv[:3], direct_qkv[3](output))
    reference = _reference(q, k, v, output, viewmats, Ks)
    for actual, uncached, expected in zip(prepared, direct, reference):
        torch.testing.assert_close(actual, uncached, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    weights = [torch.randn_like(tensor) for tensor in prepared]
    inputs = (pose, focal, q, k, v, output)
    gradients = []
    for tensors in (prepared, direct, reference):
        loss = sum((tensor * weight).sum() for tensor, weight in zip(tensors, weights))
        gradients.append(torch.autograd.grad(loss, inputs, allow_unused=True, retain_graph=True))
    for actual, uncached, expected in zip(*gradients):
        assert (actual is None) == (uncached is None) == (expected is None)
        if actual is not None:
            torch.testing.assert_close(actual, uncached, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("with_intrinsics", [False, True])
def test_geometry_reuse_accumulates_gradients_without_rebuilding(monkeypatch, with_intrinsics):
    """Sharing camera projections across layers retains all contributions to gradients."""
    torch.manual_seed(53)
    pose = (torch.randn(1, 2, 4, dtype=torch.float64) * 0.3).requires_grad_()
    focal = (torch.rand(1, 2, 2, dtype=torch.float64) + 0.8).requires_grad_()
    viewmats, Ks = _cameras(pose, focal if with_intrinsics else None)
    geometry = prope.prepare_prope_geometry(viewmats=viewmats, Ks=Ks)

    def unexpected_preparation(**kwargs):
        raise AssertionError("Prepared geometry was recomputed")

    monkeypatch.setattr(prope, "prepare_prope_geometry", unexpected_preparation)
    actual_losses, reference_losses = [], []
    for _ in range(3):
        q, k, v, output = [torch.randn(1, 2, 6, 16, dtype=torch.float64) for _ in range(4)]
        actual_qkv = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks, prope_geometry=geometry)
        actual = (*actual_qkv[:3], actual_qkv[3](output))
        reference = _reference(q, k, v, output, viewmats, Ks)
        actual_losses.append(sum(tensor.square().sum() for tensor in actual))
        reference_losses.append(sum(tensor.square().sum() for tensor in reference))
    actual_grads = torch.autograd.grad(
        sum(actual_losses), (pose, focal), allow_unused=True, retain_graph=True
    )
    reference_grads = torch.autograd.grad(sum(reference_losses), (pose, focal), allow_unused=True)
    for actual, expected in zip(actual_grads, reference_grads):
        assert (actual is None) == (expected is None)
        if actual is not None:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_prepared_geometry_preserves_low_precision_output(dtype):
    torch.manual_seed(29)
    viewmats, Ks = _cameras(torch.randn(1, 2, 4).to(dtype) * 0.2, torch.ones(1, 2, 2).to(dtype))
    q, k, v = [torch.randn(1, 2, 4, 16).to(dtype) for _ in range(3)]
    geometry = prope.prepare_prope_geometry(viewmats=viewmats, Ks=Ks)
    actual = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks, prope_geometry=geometry)
    expected = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks)
    for left, right in zip((*actual[:3], actual[3](v)), (*expected[:3], expected[3](v))):
        assert left.dtype == dtype
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_prepared_geometry_matches_autocast_fallback():
    torch.manual_seed(41)
    viewmats, Ks = _cameras(torch.randn(1, 2, 4) * 0.2, torch.ones(1, 2, 2))
    q, k, v = [torch.randn(1, 2, 4, 16) for _ in range(3)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        geometry = prope.prepare_prope_geometry(viewmats=viewmats, Ks=Ks)
        actual = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks, prope_geometry=geometry)
        expected = prope.prope_qkv(q, k, v, viewmats=viewmats, Ks=Ks)
        for left, right in zip((*actual[:3], actual[3](v)), (*expected[:3], expected[3](v))):
            assert left.dtype == right.dtype
            torch.testing.assert_close(left, right, rtol=0, atol=0)
