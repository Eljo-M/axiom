"""Verify source correspondence and recorded results without native tools or devices."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(key):
    return json.loads((ROOT/key).read_bytes())


def launch(folder, filename):
    entry = "import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2],run_name='__main__')"
    proc = subprocess.run([sys.executable,"-I","-B","-S","-O","-c",entry,str(ROOT/folder),str(ROOT/folder/filename)],
                          capture_output=True,text=True,timeout=30)
    need(proc.returncode==0, proc.stderr[-500:])


def main():
    for subdir,info in read("provenance.json").items():
        for item,h in info["files"].items():
            need(sha256((ROOT/subdir/item).read_bytes()).hexdigest()==h, "source or evidence changed " + item)
    launch("diagnostic", "check.py")
    launch("corpus", "audit.py")
    sys.path[:0] = [str(ROOT), str(ROOT/"diagnostic")]
    from check_native import interpret, records, panels
    from replicate import cases
    baseline = read("corpus/baseline.json")
    sample,full = read("corpus/sample.json"), read("corpus/full.json")
    need([r["id"] for r in baseline["cases"] if r["errors"]] == [8],"baseline witness missing")
    need([r["id"] for r in baseline["cases"] if r.get("mutant_failure")] == [8],"baseline control missing")
    need(not any(r.get("mutant_failure") for run in [sample,full] for r in run["cases"]),"repaired control failed")
    need(sample["totals"]["checked"]==baseline["totals"]["checked"]==24*6*64*65536,"sample coverage")
    need(full["totals"] == dict(checked=24*2**32,errors=0,guard_failures=0,
                                mutant_checked=301989888,mutant_disagreements=247580927),"full coverage")
    diag = read("diagnostic/replay.json")
    need(read("diagnostic/scalar_examples.json")==read("corpus/scalar_examples.json"),"stale scalar inputs")
    # The independent record interpreter reconstructs the expected word streams.
    rec = records()[8]
    inv = rec.copy()
    inv[1] = "selp_inv"
    packed = [(a&65535)<<16 | (b&65535) for a,b in cases()]
    good = [interpret(rec,x)[0] for x in packed]
    control = [interpret(inv,x)[0] for x in packed]
    need(len(packed)==diag["cases"]==1395 and sum(x!=y for x,y in zip(good,control))==1388,"control")
    need(good[0]==0xffff8000 and packed[0]==0x80008000,"boundary")
    for row in diag["results"]:
        observed = (control if row["variant"]=="control" else
                    [0,*good[1:]] if row["variant"]=="original" and row["level"] else good)
        need(sha256(struct.pack("<1395I",*observed)).hexdigest()==row["outputs"],"unexpected word stream")
    native = read("evidence/native.json")
    linux = read("evidence/native-linux.json")
    need(linux["cc"].startswith("gcc (Ubuntu 13.3.0") and "15.2.0" in native["cc"], "cross-build identity")
    need({k:v for k,v in linux.items() if k!="cc"}=={k:v for k,v in native.items() if k!="cc"},
         "C11 disagreement between independent builds")
    from driver_jit import validate
    jit = read("evidence/driver-jit.json")
    validate(jit)
    need(jit["device"]==diag["device"] and jit["driver"]==diag["driver_api"],"replay context")
    for run in jit["runs"]:
        previous, = [item for item in diag["results"] if item["level"]==3 and
                     item["source_target"]==run["source_target"] and item["variant"]==run["variant"]]
        need(run["outputs"]==previous["outputs"] and run["differences"]==previous["wrong"] and
             run["source"]==previous["source"],"different JIT and offline results")
    lengths = [len(batch) for _,_,batch in panels()]
    need(native["records"]==24 and native["checked"]==sum(lengths)==36864 and
         native["localized_controls"]==len(lengths)==native["batches"]==1152 and native["refusals"]==2,"C11 parity")
    import linux_matrix
    independent=read("evidence/linux-matrix.json")
    linux_matrix.check(independent)
    need(jit==independent["jit"],"direct JIT discrepancy across operating systems")
    for build in independent["builds"]:
        for current in build["result"]["runs"]:
            prior, = [row for row in diag["results"] if row["source_target"]==current["source_target"]
                      and row["variant"]==current["variant"] and row["level"]==build["level"]]
            need((current["source"],current["outputs"],current["differences"])==
                 (prior["source"],prior["outputs"],prior["wrong"]),"toolchain result drift")
    live = read("evidence/sample.json")
    need(live["mode"]=="sample" and [i["record"] for i in live["reports"]]==
         ["replay.json","scalar_examples.json","baseline.json","sample.json"],"replay inventory")
    replay=read("evidence/full-replay.json")
    need(replay["mode"]=="full" and replay["reports"][:-1]==live["reports"] and
         replay["reports"][-1]["record"]=="full.json" and
         replay["reports"][-1]["script"]=="indexed_corpus.py","missing exhaustive replay")
    for run in replay["reports"]:
        recfile=run["record"]
        item=read(("diagnostic/" if recfile=="replay.json" else "corpus/")+recfile)
        item.pop("elapsed_s",None)
        h=sha256(json.dumps(item,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        need(h==run["normalized_sha256"] and run["same_except_time"] and run["exit"]==int(recfile=="baseline.json"),"replay mismatch")
    print("PASS  Full 24-program replay and results from two Linux assemblers plus Windows and Linux JIT")


if __name__=="__main__":
    main()
