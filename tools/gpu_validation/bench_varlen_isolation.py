"""Synthetic Wan/HY AR rollout comparison; source selected before importing minwm."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--source', required=True)
parser.add_argument('--family', choices=['wan', 'hy'], required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--repeats', type=int, default=10)
parser.add_argument('--warmup', type=int, default=3)
parser.add_argument('--dim', type=int, default=512)
parser.add_argument('--layers', type=int, default=4)
parser.add_argument('--size', type=int, default=32)
args = parser.parse_args()
sys.path.insert(0, args.source)
import torch
from minwm.engine.inference.loop import ARGenerationLoop
from minwm.engine.inference.samplers import EulerSolver
from minwm.sampling.schedulers import FlowMatchingScheduler

import importlib
wan_attention = importlib.import_module('minwm.modeling.wan21.layers.attention')
_original_flash = wan_attention.flash_attention

def _force_varlen(*positional, **kwargs):
    q = positional[0] if positional else kwargs['q']
    k = positional[1] if len(positional) > 1 else kwargs['k']
    if kwargs.get('q_lens') is None and kwargs.get('k_lens') is None:
        kwargs['q_lens'] = torch.full((q.shape[0],), q.shape[1], dtype=torch.int32, device=q.device)
        kwargs['k_lens'] = torch.full((k.shape[0],), k.shape[1], dtype=torch.int32, device=k.device)
    return _original_flash(*positional, **kwargs)

wan_attention.flash_attention = _force_varlen

world = int(os.environ.get('WORLD_SIZE', '1'))
rank = int(os.environ.get('RANK', '0'))
local_rank = int(os.environ.get('LOCAL_RANK', '0'))
torch.cuda.set_device(local_rank)
if world > 1:
    from minwm.distributed.sp.parallel_state import maybe_init_distributed_environment_and_model_parallel
    maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=world)
torch.manual_seed(20261023)
torch.cuda.manual_seed_all(20261023)
device = torch.device('cuda', local_rank)
dtype = torch.bfloat16
heads = args.dim // 64

if args.family == 'wan':
    from minwm.modeling.wan21.adapter import Wan21Adapter
    from minwm.modeling.wan21.causal import CausalWan21Model
    model = CausalWan21Model(dim=args.dim, ffn_dim=args.dim*4, freq_dim=64,
        text_len=128, text_dim=64, num_heads=heads, num_layers=args.layers,
        in_dim=4, out_dim=4, use_prope=True, num_frame_per_block=2).eval()
    torch.nn.init.normal_(model.head.head.weight, std=0.02)
    for block in model.blocks:
        torch.nn.init.normal_(block.self_attn.prope_o.weight, std=0.02)
    adapter = Wan21Adapter(causal=True, text_len=128, text_dim=64, dtype='bfloat16')
else:
    from minwm.modeling.hy15.adapter import HYAdapter
    from minwm.modeling.hy15.causal import ARHunyuanVideo_1_5_DiffusionTransformer
    model = ARHunyuanVideo_1_5_DiffusionTransformer(patch_size=[1,2,2],
        in_channels=4, concat_condition=True, hidden_size=args.dim, heads_num=heads,
        mm_double_blocks_depth=args.layers, mm_single_blocks_depth=0,
        rope_dim_list=[16,24,24], text_projection='linear', text_states_dim=64,
        text_states_dim_2=64, attn_mode='torch', use_prope=True).eval()
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.02)
    for block in model.double_blocks:
        torch.nn.init.normal_(block.img_mod.linear.weight, std=0.02)
        torch.nn.init.normal_(block.img_attn_prope_proj.weight, std=0.02)
    adapter = HYAdapter(task_type='t2v', text_len=128, text_dim=64, dtype='bfloat16')
model.to(device=device, dtype=dtype)
batch = {'noise':torch.randn(1,7,4,args.size,args.size,device=device,dtype=dtype),
    'initial_latent':torch.randn(1,1,4,args.size,args.size,device=device,dtype=dtype),
    'prompt_embed':torch.randn(1,128,64,device=device,dtype=dtype),
    'prompt_mask':torch.ones(1,128,device=device,dtype=torch.bool),
    'byt5_text_states':torch.zeros(1,1,64,device=device,dtype=dtype),
    'byt5_text_mask':torch.ones(1,1,device=device,dtype=torch.bool),
    'viewmats':torch.eye(4,device=device,dtype=dtype).repeat(1,7,1,1),
    'Ks':torch.eye(3,device=device,dtype=dtype).repeat(1,7,1,1)}
batch['viewmats'][...,0,3] = torch.arange(7,device=device)*0.1
pipeline = ARGenerationLoop(generator=model, vae=None, adapter=adapter,
    sampler=EulerSolver(FlowMatchingScheduler(num_inference_steps=4,shift=1.0,extra_one_step=True)),
    guidance_scale=2.0,num_frame_per_block=2)
for _ in range(args.warmup):
    pipeline.generate(batch)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
wall, events = [], []
for _ in range(args.repeats):
    if world > 1:
        torch.distributed.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    start.record()
    output = pipeline.generate(batch)['latents']
    end.record()
    torch.cuda.synchronize()
    wall.append((time.perf_counter()-t0)*1000)
    events.append(start.elapsed_time(end))
assert torch.isfinite(output).all(), 'Nonfinite rollout output'
result = {'family':args.family,'source':str(Path(args.source).resolve()),
    'synthetic':True,'vae_included':False,'real_text_encoder_included':False,
    'world_size':world,'rank':rank,'dtype':str(dtype),'dim':args.dim,'layers':args.layers,
    'latent_size':args.size,'frames':7,'prefix_frames':1,'block_frames':2,'steps':4,'cfg':2.0,
    'wall_ms':wall,'cuda_ms':events,'median_wall_ms':statistics.median(wall),
    'median_cuda_ms':statistics.median(events),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
    'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
    'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
    'output_max_abs':output.float().abs().max().item()}
path = Path(args.output)
path.with_suffix(f'.rank{rank}.json').write_text(json.dumps(result,indent=2)+'\n')
if rank == 0:
    torch.save(output.cpu(),path.with_suffix('.pt'))
    print(json.dumps(result),flush=True)
if world > 1:
    torch.distributed.destroy_process_group()
