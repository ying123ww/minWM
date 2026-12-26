# WAN and HY GPU validation

These are the paired rollout, varlen, sequence-parallel and gradient checks
for the inference optimizations on this branch. Use a disposable work
directory on a GPU node. The runners write their data beside the scripts.

From the repository root, prepare the original source layout with Git.

```bash
work=$(mktemp -d)
cp tools/gpu_validation/*.py "$work/"
mkdir "$work/baseline" "$work/candidate"
git archive 2a54f4da5ffc9676c02bb61aa1a2cb22a52a84ff minwm pyproject.toml | tar -x -C "$work/baseline"
git archive HEAD minwm tests pyproject.toml | tar -x -C "$work/candidate"
```

Use the project environment and a suitable GPU allocation. The paired
runners are `run_pairs.py` and `run_sp.py`. Set `PYTHONPATH` to the
candidate tree when running the three GPU test files explicitly with
`python -m pytest "$work"/gpu_test_*.py`.
The archive contains the scripts only. Recreate model inputs, logs and
measurements separately.
