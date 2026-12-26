"""Replay the minimized diagnostic or C11 corpus on one SM120 GPU in a temporary copy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(folder, script, filename, flags=(), expected_failure=False):
    output = folder / filename
    require(not output.exists(), "output must be freshly generated")
    proc = subprocess.run([sys.executable, "-B", "-O", script, *flags], cwd=folder,
                          capture_output=True, timeout=5600 if flags else 600)
    rc = proc.returncode
    if expected_failure:
        require(rc != 0 and b"counterexample in diagnostic run" in proc.stderr,
                "the known discrepancy did not reproduce as expected")
    elif rc:
        raise RuntimeError(f"{script} failed, exit {rc}\n{proc.stderr.decode(errors='replace')[-1200:]}")
    observed = json.loads(output.read_bytes())
    retained = json.loads((ROOT / folder.name / filename).read_bytes())
    # The run duration is nondeterministic. Everything else, including device,
    # PTX, cubin and output hashes, must agree on this pinned replay target.
    for item in (observed, retained):
        item.pop("elapsed_s", None)
    require(observed == retained, f"{script} diverged from pinned evidence. Check device and toolchain.")
    payload = json.dumps(observed, sort_keys=True, separators=(",", ":")).encode()
    print(f"{script} matched {filename}", file=sys.stderr, flush=True)
    return {"script": script, "record": filename, "exit": rc,
            "same_except_time": True, "normalized_sha256": hashlib.sha256(payload).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--sample", action="store_true", help="also run scalar and sampled C11 comparisons")
    group.add_argument("--full", action="store_true", help="also replay all 24 full input domains")
    p.add_argument("--out", type=Path, help="optional new report path outside this source tree")
    args = p.parse_args()
    if args.out:
        require(not args.out.resolve().is_relative_to(ROOT) and not args.out.exists(), "choose a new path outside the source tree")
    with tempfile.TemporaryDirectory(prefix="axiom-replay-") as temp:
        root = Path(temp)
        for name in ["diagnostic","corpus"]:
            dest = root / name
            dest.mkdir()
            for source in (ROOT / name).iterdir():
                if source.suffix in (".py", ".c", ".ptx", ".txt") or (name == "diagnostic" and source.name == "scalar_examples.json"):
                    shutil.copyfile(source, dest / source.name)
        checks = [run(root/"diagnostic", "replicate.py", "replay.json")]
        if args.sample or args.full:
            corpus = root / "corpus"
            checks.extend([run(corpus, "scalar_examples.py", "scalar_examples.json"),
                           run(corpus, "baseline.py", "baseline.json", expected_failure=True),
                           run(corpus, "indexed_corpus.py", "sample.json")])
            if args.full:
                checks.append(run(corpus, "indexed_corpus.py", "full.json", ["--full"]))
        payload = json.dumps({"mode":"full" if args.full else "sample" if args.sample else "diagnostic",
                              "reports":checks}, indent=2) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf8", newline="\n") as out:
                out.write(payload)
        print(payload, end="")


if __name__ == "__main__":
    main()
