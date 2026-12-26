"""Summarize paired timings and validate saved outputs independently of timing."""
import hashlib
import json
from pathlib import Path
import statistics
import torch

root = Path(__file__).resolve().parent
report = {'baseline_commit':json.loads((root/'manifest.json').read_text())['baseline'],
    'gpu':'NVIDIA A100-SXM4-80GB','driver':'550.90.07','torch':'2.9.1+cu128',
    'flash_attention':'2.8.3.post1','attention_head_dim':64,'workload':'synthetic random weights; BF16; B=1; 7 frames; 1 prefix frame; 2 frames/block; 4 denoising steps; CFG=2; PRoPE enabled',
    'excluded':['real checkpoints','real UMT5 encoding','VAE decode','end-to-end training throughput','production FSDP training','FlashAttention 3 on Hopper'],
    'test_results':{'repository':{'passed':605,'skipped':7},'dmd_gpu_schedule_parity':{'passed':2},'hy_kv_gpu_output_and_gradient_parity':{'passed':56}},
    'validation_notes':['The first SP attempt exceeded its 240-second harness deadline. The successful retry uses explicit project group cleanup and a 480-second deadline; model source is unchanged.', 'GPU HY reference fixtures retain exactly the original mask dispatch. FP32 and BF16 output and gradient checks use exact equality.'],
    'sp_validation_scope':'two-rank NCCL inference correctness; two measured iterations, not a scaling benchmark',
    'output_tolerance':{'rtol':0.02,'atol':0.02},'paired_results':[],'sp2':[]}

def compare(a,b):
    x,y=[torch.load(p,weights_only=True,map_location='cpu').float() for p in (a,b)]
    assert x.shape==y.shape
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    error=(x-y).abs()
    return {'shape':list(x.shape),'bitwise_equal':torch.equal(x,y),
        'max_abs_error':error.max().item(),'rmse':error.square().mean().sqrt().item(),
        'relative_l2':((x-y).norm()/x.norm()).item(),
        'within_tolerance':torch.allclose(x,y,rtol=.02,atol=.02)}

for family in ['wan','hy']:
    for dim,layers in [(512,4),(1536,8)]:
        pairs=[]
        for pair in [0,1]:
            names=[root/f'{family}-d{dim}-pair{pair}-{v}' for v in ['baseline','candidate']]
            a,b=[json.loads(p.with_suffix('.rank0.json').read_text()) for p in names]
            check=compare(*(p.with_suffix('.pt') for p in names))
            assert check['within_tolerance'],(family,dim,pair,check)
            pairs.append({'pair':pair,'baseline_ms':a['median_wall_ms'],
                'candidate_ms':b['median_wall_ms'],
                'time_reduction_percent':100*(1-b['median_wall_ms']/a['median_wall_ms']),
                'baseline_peak_allocated_mib':a['peak_allocated_mib'],
                'candidate_peak_allocated_mib':b['peak_allocated_mib'],'output_comparison':check})
        report['paired_results'].append({'family':family,'dim':dim,'layers':layers,
            'median_time_reduction_percent':statistics.median(p['time_reduction_percent'] for p in pairs),
            'pairs':pairs})
for family in ['wan','hy']:
    paths=[root/f'{family}-sp2-{v}.pt' for v in ['baseline','candidate']]
    if not all(p.exists() for p in paths):continue
    check=compare(*paths)
    assert check['within_tolerance'],(family,'sp2',check)
    single_vs_sp=compare(root/f'{family}-d512-pair0-candidate.pt',paths[1])
    baseline_single_vs_sp=compare(root/f'{family}-d512-pair0-baseline.pt',paths[0])
    report['sp2'].append({'family':family,'baseline_vs_candidate':check,
        'candidate_sp1_vs_sp2':single_vs_sp,'baseline_sp1_vs_sp2':baseline_single_vs_sp})
p=root/'wan-varlen-isolation.pt'
if p.exists():
    report['wan_varlen_isolation_vs_baseline']=compare(root/'wan-d512-pair0-baseline.pt',p)
report['script_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
