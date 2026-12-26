# AXIOM · Reproducing a signed 16-bit GPU discrepancy

A boundary case changed the result of a GPU program. This repository reproduces the failure, tests a replacement sequence against a separate C11 implementation, and supplies a Python interpreter for checking the reference itself.

At **a = b = −32,768**, the audited original returned zero where signed 16-bit arithmetic required `0xffff8000`. The original negates `a` in 16 bits and compares that result with `b`. The replacement explicitly tests whether the low 16 bits of the widened sum are zero. The result still follows signed 16-bit wraparound and sign extension.

[Original PTX](diagnostic/original.ptx) · [Corrected PTX](diagnostic/fixed.ptx) · [Deliberately inverted control](diagnostic/control.ptx) · [C11 oracle](corpus/case_oracle.c)

## Quick check

With Python 3.12 and the standard library, run from the repository root.

```text
python -I -B -S check_release.py
```

This read-only check validates input hashes, aggregate counts, the three scalar output streams and links to the fresh replay reports. It does not run GPU or native code.

## What ran

| Experiment | Scope | Observed |
| --- | --- | --- |
| Scalar reproducer | 1,395 pairs per program, source declaration and optimizer level | Original failed once per declaration at O1, O2 and O3. The corrected version matched all 11,160 results. |
| Scalar control | Predicate deliberately inverted, same inputs | 1,388 differences in every configuration. Seven pairs yielded identical branch values. |
| Indexed sample | 24 programs × 6 bands × 64 rows × 65,536 columns | One error in the original 603,979,776 comparisons. Zero after the change. |
| Full replay on Windows | Every ordered 16-bit pair for each of 24 corrected indexed programs | 103,079,215,104 comparisons, zero errors and zero guard failures. |
| Archived indexed control | Three bands per program, reversed predicates | 247,580,927 differences out of 301,989,888 comparisons. |
| Independent reference check | 36,864 boundary comparisons between Python and C11 | All agreed. The native checker localized each of 1,152 deliberately altered results. |
| Driver compilation of PTX | 3 variants × 2 source declarations × 1,395 pairs | Original differed once per declaration. Both fixed programs matched every answer. The control differed 1,388 times per declaration. |

The [new direct driver run](evidence/driver-jit.json) sends PTX text directly to the NVIDIA driver via cuModuleLoadData. It bypasses the offline ptxas executable. Both Python modes produced identical records. The six output streams and input program digests agree with the previous offline O3 run. No driver optimization level was specified. This compares two compilation routes on one device. They can share compiler internals. There is no evidence here of cross-device portability or the exact origin of the issue.

The [Linux GCC 13.3.0 check](evidence/native-linux.json) reproduced every comparison, altered-word control and refusal count from Windows GCC 15.2.0. The two builds exercise the same 36,864 points.

The [new full replay](evidence/full-replay.json) reran the minimized experiment, two transcribed scalar examples, the failing baseline, the corrected indexed sample and all 24 complete input domains. Its normalized hashes match [the earlier run](corpus/full.json). Only elapsed time was excluded. The [native check](evidence/native.json) separately tests interpretation of the records, branch occupancy, exact outputs, the first incorrect index and range refusals.

## Reproducing the failure across compilers

The [Linux matrix](evidence/linux-matrix.json) repeats the scalar test under WSL2. Both Linux ptxas 12.8.93 and 12.9.86 reproduced the original disagreement at O3 for both source declarations. Neither did so at O0. The corrected version matched all 11,160 compiled results, and each inverted control disagreed on 1,388 of 1,395 pairs. The Linux driver JIT also matched the Windows driver JIT. Ordinary and optimized Python produced identical Linux records. The same physical NVIDIA device served both systems.

To reproduce the Linux experiment, use Python 3.12 with the two pinned assemblers supplied by Triton 3.6.0, a working libcuda.so.1 and SM120 device. Run `python3 -B linux_matrix.py --out ../fresh-linux.json` from this directory. The offline command `python3 -I -B -S linux_matrix.py` verifies the existing report. The 103 billion indexed comparisons were repeated on Windows. Linux covered the scalar reproduction and C11 reference. Neither result identifies an upstream compiler pass.

## Running live checks

Use a trusted local checkout. Each command builds or executes in a fresh temporary copy, leaves the pinned evidence unchanged, and needs no downloads. The optional `--out` argument takes a new filename outside the source root.

```text
python -I -B -S check_native.py
python -I -B -S driver_jit.py
python -I -B run_gpu.py
python -I -B run_gpu.py --sample
python -I -B run_gpu.py --full
```

- The native comparison requires GCC on PATH. The driver JIT script needs Windows x64, the NVIDIA driver and the tested SM120 target. It checks the fixed and inverted implementations and allows either a correct original or the previously isolated single discrepancy. The offline evidence check additionally requires the recorded outcome.
- The minimal GPU comparison uses the system NVIDIA driver, a single SM120 device and the local pinned Triton 3.6.0 assembler in a Windows Python 3.12 virtual environment. The replay target was an RTX 5060 Laptop GPU. The assembler identity is in [the driver helper](diagnostic/cuda_driver.py).
- The sample and full modes also require NumPy 2.3.5 and GCC. The full Cartesian product took about ten minutes on the recorded device. A different compiler, driver or GPU can produce a different comparison outcome. Treat a failure as a request to inspect the evidence.
- A nonzero exit from the **historical baseline only** is expected. The wrapper requires the recorded reason and matching evidence, including the exact failing witness. Top-level commands should exit zero on the pinned configuration.

## Interpretation

[records.txt](corpus/records.txt) contains a manual reconstruction of 24 cases. Each record gives the case number, control form, comparison, first operation, true operation and false operation. The first operation receives both inputs. The comparison tests that result against the second input. Binary branch operations pair that result with the first or second input respectively. Case 2 has an unreachable true branch because the minimum of two values cannot exceed the second value.

Only cases 12 and 13 include transcribed pre- and post-transformation scalar examples. Case 8 is a local diagnostic. Both PTX source target declarations were assembled for the same SM120 hardware. These experiments establish behavior for the tested arithmetic and toolchain. They do not determine the responsible compiler stage, verify an entire compiler, evaluate general code generation, or establish cross-device portability.

## Provenance

[provenance.json](provenance.json) identifies the supplied source and evidence preserved from AXIOM-17 and AXIOM-replay-18. The top-level runners, portable checks and native cross-check are separate additions. No vendor binaries or prebuilt native libraries are included. No new license is granted for inherited work.
