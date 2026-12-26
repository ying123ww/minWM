#!/usr/bin/env python
"""Fixed-input checkpoint A/B. Math FP32 is a reference, not FlashAttention.

Loads the production packing and checkpoint policy functions verbatim via AST,
without importing distributed/model dependencies. No model weights are changed.
"""
import argparse
import ast
from contextlib import nullcontext
import functools
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts, CheckpointPolicy


def math_varlen(**kw):
    outputs = []
    for i in range(len(kw['cu_seqlens_q']) - 1):
        qs, qe = (int(x) for x in kw['cu_seqlens_q'][i:i+2])
        ks, ke = (int(x) for x in kw['cu_seqlens_k'][i:i+2])
        q, k, v = kw['q'][qs:qe], kw['k'][ks:ke], kw['v'][ks:ke]
        scores = torch.bmm(q.transpose(0, 1), k.permute(1, 2, 0)) * kw['softmax_scale']
        outputs.append(torch.bmm(scores.softmax(-1), v.transpose(0, 1)).transpose(0, 1))
    return torch.cat(outputs)


def difference(a, b):
    a, b = a.double(), b.double()
    return {'relative_l2': ((b-a).norm()/a.norm().clamp_min(1e-30)).item(),
            'norm_relative': ((b.norm()-a.norm()).abs()/a.norm().clamp_min(1e-30)).item(),
            'max_abs': (b-a).abs().max().item(),
            'equal': torch.equal(a, b),
            'cosine': torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['math', 'flash'], required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='float32')
    p.add_argument('--block-tokens', type=int, default=32)
    p.add_argument('--num-blocks', type=int, default=4)
    p.add_argument('--heads', type=int, default=2)
    p.add_argument('--head-dim', type=int, default=64)
    p.add_argument('--steps', type=int, default=7)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-4, help='Use 0 for fixed-weight repeated backward')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if min(a.steps, a.repeats, a.block_tokens, a.num_blocks, a.heads, a.head_dim) < 1:
        p.error('steps, repeats and shape dimensions must be positive')
    if a.backend == 'flash':
        if a.dtype == 'float32':
            p.error('FlashAttention 2 requires FP16/BF16; pure FP32 requires --backend math')
        if a.block_tokens * a.num_blocks < 4096:
            p.error('production MUST_SAVE branch requires num_blocks * block_tokens >= 4096')
        import flash_attn
        backend = flash_attn
    else:
        if a.dtype != 'float32':
            p.error('math reference must use float32')
        backend = SimpleNamespace(flash_attn_varlen_func=math_varlen)
    torch.manual_seed(20260914)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    source = Path(__file__).resolve().parents[2] / 'wan/modules/causal_model.py'
    raw = source.read_text()
    names = {'packed_teacher_forcing_flash_attention', '_selective_flash_checkpoint_policy'}
    tree = ast.parse(raw)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    scope = dict(torch=torch, math=math, flash_attn=backend,
                 CheckpointPolicy=CheckpointPolicy, _stage1_nvtx_range=lambda _: nullcontext())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    packed = scope['packed_teacher_forcing_flash_attention']
    policy = scope['_selective_flash_checkpoint_policy'] if a.backend == 'flash' else None
    shape = (1, 2*a.num_blocks*a.block_tokens, a.heads, a.head_dim)
    initial = [torch.randn(shape, device=a.device, dtype=torch.float32) for _ in range(3)]
    target = torch.randn(shape, device=a.device, dtype=torch.float32)
    counts = {'saved_forward': 0, 'saved_recompute': 0}

    def counted_policy(ctx, op, *args, **kwargs):
        choice = policy(ctx, op, *args, **kwargs) if policy else (
            CheckpointPolicy.MUST_SAVE if op is torch.ops.aten.bmm.default else CheckpointPolicy.PREFER_RECOMPUTE)
        if choice == CheckpointPolicy.MUST_SAVE:
            counts['saved_recompute' if ctx.is_recompute else 'saved_forward'] += 1
        return choice

    def run(mode):
        # Fresh FP32 parameters and optimizer for every trajectory, identical inputs.
        params = [torch.nn.Parameter(x.clone()) for x in initial]
        optimizer = torch.optim.AdamW(params, lr=a.lr)
        trajectory = []
        for _ in range(a.steps):
            optimizer.zero_grad(set_to_none=True)
            def loss_fn(*values):
                q, k, v = [x.to(getattr(torch, a.dtype)) for x in values]
                out = packed(q, k, v, num_blocks=a.num_blocks,
                             block_tokens=a.block_tokens, deterministic=a.deterministic)
                return (out.float()-target).square().mean()
            if mode == 'none':
                loss = loss_fn(*params)
            else:
                kwargs = {'use_reentrant': False}
                if mode == 'selective':
                    kwargs['context_fn'] = functools.partial(create_selective_checkpoint_contexts, counted_policy)
                loss = checkpoint(loss_fn, *params, **kwargs)
            loss.backward()
            grad = torch.cat([x.grad.detach().flatten() for x in params]).cpu()
            if not torch.isfinite(grad).all() or not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss or gradient')
            trajectory.append((loss.item(), grad))
            optimizer.step()
        return trajectory

    runs = {mode: [run(mode) for _ in range(a.repeats)] for mode in ['none', 'ordinary', 'selective']}
    comparisons = []
    for mode, trials in runs.items():
        for repeat, trial in enumerate(trials):
            for step, (loss, grad) in enumerate(trial):
                ref_loss, ref_grad = runs['ordinary'][0][step]
                own_loss, own_grad = trials[0][step]
                comparisons.append({'mode': mode, 'repeat': repeat, 'step': step+1,
                    'loss': loss, 'grad_norm': grad.double().norm().item(),
                    'vs_ordinary': difference(ref_grad, grad),
                    'vs_same_mode_repeat0': difference(own_grad, grad)})
    if not counts['saved_forward'] or not counts['saved_recompute']:
        raise RuntimeError('selective policy did not exercise save and replay')
    result = {'config': vars(a), 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name() if a.device.startswith('cuda') else None,
              'source_sha256': hashlib.sha256(raw.encode()).hexdigest(),
              'scope': 'isolated production packing + policy, trainable QKV; not full Stage 1 model',
              'policy': 'production flash long-sequence' if policy else 'FP32 reference saves bmm (different backend/policy)',
              'policy_counts': counts, 'comparisons': comparisons}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'output': a.output, 'policy_counts': counts,
        'max_selective_relative_l2': max(r['vs_ordinary']['relative_l2'] for r in comparisons if r['mode']=='selective'),
        'max_selective_norm_relative': max(r['vs_ordinary']['norm_relative'] for r in comparisons if r['mode']=='selective'),
        'max_repeat_relative_l2': max(r['vs_same_mode_repeat0']['relative_l2'] for r in comparisons)}, indent=2))


if __name__ == '__main__':
    main()
