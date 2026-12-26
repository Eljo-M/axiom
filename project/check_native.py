"""Differential check of the C11 reference against an independent record interpreter."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import operator
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
OPS = {"min": min, "max": max, "add": operator.add, "sub": operator.sub,
       "xor": operator.xor, "and": operator.and_, "or": operator.or_,
       "neg": lambda a, b: -a, "abs": lambda a, b: abs(a)}
PRED = {s: getattr(operator, s) for s in ("lt","le","gt","ge","eq","ne")}


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def signed(x):
    x &= 65535
    return x - 65536 if x & 32768 else x


def interpret(record, packed):
    key, form, relation, first, yes, no = record
    a, b = signed(packed >> 16), signed(packed)
    p = signed(OPS[first](a, b))
    op, kind = relation.split(".")
    expect(kind in ("s16","u16","b16"), "unknown width")
    expect(form in ("selp","bra","selp_inv","bra_inv"), "unknown control")
    args = (p,b) if kind == "s16" else (p & 65535, b & 65535)
    selected = PRED[op](*args) ^ form.endswith("_inv")
    x = signed(OPS[yes](p, a))
    y = signed(OPS[no](p, b))
    return ((x if selected else y) & 0xffffffff, selected, x != y)


def records():
    data = [line.split() for line in (ROOT / "corpus/records.txt").read_text(encoding="ascii").splitlines()]
    expect([int(rec[0]) for rec in data] == list(range(24)), "case order")
    return data


def panels():
    for record in records():
        for high in (0,1,2,3,127,255,256,0x3fff,0x4000,0x7ffe,0x7fff,0x8000,0x8001,0x8002,0xfffe,0xffff):
            for low in (0,0x7ff0,0xffe0):
                base = (high << 16) | low
                batch = [interpret(record, base+i) for i in range(32)]
                yield int(record[0]), base, batch


def test_dll(path):
    fn = ct.CDLL(str(path)).compare_case
    U, V, I = ct.c_uint32, ct.c_uint64, ct.c_int
    fn.argtypes = [I, U, U, ct.POINTER(U), ct.POINTER(V)]
    fn.restype = I
    points = corrupt = batches = 0
    for key, base, batch in panels():
        values, truths, unequal = zip(*batch)
        data = (U * len(batch))(*values)
        counts = (V * 6)()
        expect(fn(key, base, len(batch), data, counts) == 0, "C11 call")
        expect(list(counts[:3]) == [0,sum(truths),sum(unequal)], (key,base,list(counts)))
        # Exactly one wrong result must be localized to the altered element.
        at = (key+base) % len(batch)
        data[at] ^= 1
        expect(fn(key, base, len(batch), data, counts) == 0, "control call")
        expect(list(counts) == [1,sum(truths),sum(unequal),base+at,values[at],data[at]], "control witness")
        points += len(batch)
        batches += 1
        corrupt += counts[0]
    expect(fn(0, 0xffffffff, 2, data, counts) == -1, "refuse wrap")
    expect(fn(24, 0, 1, data, counts) == -2, "refuse unknown case")
    print(json.dumps(dict(records=24, checked=points, batches=batches, localized_controls=corrupt,
                          refusals=2, word_bits=16), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        expect(not args.out.exists() and not args.out.resolve().is_relative_to(ROOT), "new output outside source required")
    gcc = shutil.which("gcc")
    expect(gcc is not None, "GCC is required")
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / ("reference.dll" if sys.platform=="win32" else "reference.so")
        subprocess.run([gcc,"-O3","-Wall","-Wextra","-Werror","-shared","-std=c11",
                        *([] if sys.platform=="win32" else ["-fPIC"]),
                        str(ROOT/"corpus/case_oracle.c"),"-o",str(lib)],check=True,timeout=60)
        # A separate Python process releases the DLL before Windows removes the temporary files.
        entry = "import sys;sys.path.insert(0,sys.argv[1]);from check_native import test_dll;test_dll(sys.argv[2])"
        trial = subprocess.run([sys.executable,"-I","-B","-S","-O","-c",entry,str(ROOT),str(lib)],
                               capture_output=True,text=True,timeout=60)
        expect(trial.returncode==0,trial.stderr[-400:])
        result = json.loads(trial.stdout)
        result["cc"] = subprocess.check_output([gcc,"--version"], text=True).splitlines()[0]
    if args.out:
        with args.out.open("x",encoding="utf8",newline="\n") as out:
            out.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
