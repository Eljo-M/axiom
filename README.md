# AXIOM

**PTX · C11 · CUDA**

One signed 16-bit input pair exposed a disagreement between the GPU program and its reference. AXIOM isolates that case, rewrites the operation with a widened sum, and checks the result across 24 indexed programs.

## Measured results

The original indexed sample had one mismatch. A fresh Windows run checked **103,079,215,104** corrected results with zero mismatches and zero guard failures. Two Linux assemblers reproduced the smaller example at O3.

The two operating systems used the same RTX 5060 Laptop GPU. Some inputs are transcribed. The reproducer does not identify an upstream compiler pass.

## Verify the included evidence

Use CPython 3.12 from the repository root. This checks the file inventory and recorded results using the standard library. It makes no network requests and needs no GPU.

```sh
python -I -B -S verify.py
```

## Run the project

Open the [project guide](project/README.md) for prerequisites and live tests. Run its commands from `project/`. That directory preserves the exact source, test fixtures and evidence from this build.

## Source and experiments

- [Original program](project/diagnostic/original.ptx)
- [Correction](project/diagnostic/fixed.ptx)
- [Independent C11 reference](project/corpus/case_oracle.c)
- [Full GPU record](project/evidence/full-replay.json)
- [Linux results](project/evidence/linux-matrix.json)
