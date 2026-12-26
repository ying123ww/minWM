"""Run serial AB/BA GPU comparisons on fixed source snapshots."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
records = []
for dim, layers, size in [(512, 4, 32), (1536, 8, 32)]:
    for family in ['wan', 'hy']:
        for pair, order in enumerate([['baseline', 'candidate'], ['candidate', 'baseline']]):
            for variant in order:
                name = f'{family}-d{dim}-pair{pair}-{variant}'
                command = [sys.executable, str(root/'bench_rollout.py'), '--source',
                    str(root/variant), '--family', family, '--dim', str(dim), '--layers', str(layers),
                    '--size', str(size), '--warmup', '3', '--repeats', '10', '--output', str(root/name)]
                print('START',name,flush=True)
                with (root/f'{name}.log').open('w') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'})
                records.append({'name':name,'command':command,'exit_code':result.returncode})
                (root/'pair-status.json').write_text(json.dumps(records,indent=2)+'\n')
                print('END',name,result.returncode,flush=True)
                if result.returncode:
                    sys.exit(result.returncode)
print('ALL_PAIRS_COMPLETE',flush=True)
