"""Run two-rank NCCL/SP correctness comparisons on both snapshots."""
import os
import signal
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for family in ['wan','hy']:
    for variant in ['baseline','candidate']:
        name=f'{family}-sp2-{variant}'
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
            str(root/'bench_sp.py'),'--source',str(root/variant),'--family',family,
            '--warmup','1','--repeats','2','--output',str(root/name)]
        print('START',name,flush=True)
        with (root/f'{name}.log').open('w') as log:
            result=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1'},start_new_session=True)
            try:
                result.wait(timeout=480)
            except subprocess.TimeoutExpired:
                os.killpg(result.pid,signal.SIGTERM)
                result.wait(timeout=20)
                raise
        print('END',name,result.returncode,flush=True)
        if result.returncode:sys.exit(result.returncode)
print('ALL_SP_COMPLETE',flush=True)
