"""Cross-check scalar cases using two independently pinned Linux assembler builds."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import driver_jit as probe
from driver_jit import require

TOOLS={
    "ptxas":("12.8.93","c960a4f238b17d5c5d3c01ad2bbc1ebd2c5aecc459cb4d223bff10b45f9b8fca"),
    "ptxas-blackwell":("12.9.86","983b0e9283855979f42cebfd80d43f9b6e786eb84f03f7570bf941c4d3a3c461")
}


def linux_driver():
    driver=ct.CDLL("libcuda.so.1")
    def invoke(name,*args):
        fn=getattr(driver,name)
        fn.restype=ct.c_int
        fn.argtypes=[kind for kind,_ in args]
        rc=fn(*(value for _,value in args))
        require(rc==0,f"{name} returned {rc}")
    return invoke


def check(data):
    require(data["platform"]=="linux" and len(data["builds"])==4,"Linux matrix")
    expected=[(k,v,level) for k,v in TOOLS.items() for level in (0,3)]
    for experiment,(name,(version,h),level) in zip(data["builds"],expected,strict=True):
        require(experiment["compiler"]==name and experiment["version"]==version and
                experiment["sha256"]==h and experiment["level"]==level,"assembler drift")
        report=experiment["result"]
        probe.validate(report,"cuModuleLoadData/cubin/SM120")
        require(report["device"]==data["jit"]["device"] and report["driver"]==data["jit"]["driver"],
                "driver identity")
        require(len(experiment["images"])==6 and all(len(bytes.fromhex(x))==32 for x in experiment["images"]),
                "missing binary records")
    probe.validate(data["jit"])


def run():
    from importlib.metadata import distribution
    require(sys.platform=="linux","Linux required")
    path=distribution("triton").locate_file("triton/backends/nvidia/bin")
    call=linux_driver()
    data=dict(platform=sys.platform,jit=probe.run(call=call),builds=[])
    for name,(version,h) in TOOLS.items():
        exe=path/name
        require(sha256(exe.read_bytes()).hexdigest()==h,"unexpected compiler")
        require("V"+version in subprocess.check_output([exe,"--version"],text=True),"version")
        for level in (0,3):
            with tempfile.TemporaryDirectory(prefix="ax-asm-") as raw:
                folder=Path(raw)
                images=[]
                def compile_ptx(code):
                    (folder/"input.ptx").write_bytes(code)
                    subprocess.run([exe,"-arch=sm_120",f"-O{level}","input.ptx","-o","output.cubin"],
                                   cwd=folder,check=True,timeout=45,capture_output=True)
                    output=(folder/"output.cubin").read_bytes()
                    images.append(sha256(output).hexdigest())
                    return output
                result=probe.run(call=call,compile_ptx=compile_ptx)
                data["builds"].append(dict(compiler=name,version=version,sha256=h,level=level,
                                           images=images,result=result))
    check(data)
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(ROOT),"new external report")
        data=run()
        with args.out.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(data,indent=2)+"\n")
    else:
        data=json.loads((ROOT/"evidence/linux-matrix.json").read_bytes())
        check(data)
    for row in data["builds"]:
        print(row["version"],row["level"],[x["differences"] for x in row["result"]["runs"]])
