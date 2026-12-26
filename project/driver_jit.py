"""Run the pinned scalar PTX through the NVIDIA driver's own default JIT on Windows."""
import argparse
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"diagnostic"))
sys.path.insert(0,str(ROOT))
from cuda_driver import driver, out, I, U, P, SIZE, D
from replicate import cases, programs, reference
from check_native import records, interpret


def require(value, label):
    if not value:
        raise ValueError(label)


def words(values):
    return sha256(struct.pack("<%dI"%len(values),*values)).hexdigest()


def vectors():
    pairs = cases()
    record = records()[8]
    packed = [((a&65535)<<16)|(b&65535) for a,b in pairs]
    gold = [interpret(record,v)[0] for v in packed]
    require(gold==[reference(a,b) for a,b in pairs],"two references disagree")
    flipped = [record[0],"selp_inv",*record[2:]]
    mutant = [interpret(flipped,v)[0] for v in packed]
    return pairs,gold,mutant


def sources():
    for name,code in programs():
        for arch in (89,120):
            ptx = code.replace(b".target sm_89",b".target sm_%d"%arch)
            yield name,arch,ptx


def validate(report,expected_route="cuModuleLoadData/PTX/default"):
    pairs,gold,mutant = vectors()
    require(report["route"]==expected_route and report["cases"]==len(pairs)==1395,
            "driver case inventory")
    require(report["compute"]==[12,0] and type(report["driver"]) is int and report["driver"]>0,"hardware")
    for row,(name,arch,ptx) in zip(report["runs"],sources(),strict=True):
        require(row["variant"]==name and row["source_target"]==arch and row["guards"] is True and
                row["source"]==sha256(ptx).hexdigest(),"program changed")
        expected = mutant if name=="control" else gold
        if name=="original" and row["differences"]==1:
            require(pairs[0]==(-32768,-32768),"witness")
            expected = [0,*gold[1:]]
        require(row["outputs"]==words(expected) and
                row["differences"]==sum(x!=y for x,y in zip(gold,expected)),"unexpected answers")


def run(*,call=None,compile_ptx=None):
    pairs,gold,_ = vectors()
    if call is None:
        call=driver()
    route="cuModuleLoadData/PTX/default" if compile_ptx is None else "cuModuleLoadData/cubin/SM120"
    call("cuInit",(U,0))
    dev,major,minor,ver=I(),I(),I(),I()
    call("cuDeviceGet",out(dev),(I,0))
    call("cuDeviceComputeCapability",out(major),out(minor),(I,dev))
    call("cuDriverGetVersion",out(ver))
    require((major.value,minor.value)==(12,0),"SM120 required for this experiment")
    model=ct.create_string_buffer(256)
    call("cuDeviceGetName",(P,model),(I,256),(I,dev))
    report=dict(route=route,device=model.value.decode("ascii"),driver=ver.value,
                compute=[major.value,minor.value],cases=len(pairs),runs=[])
    with ExitStack() as close:
        ctx=P()
        call("cuDevicePrimaryCtxRetain",out(ctx),(I,dev))
        close.callback(call,"cuDevicePrimaryCtxRelease_v2",(I,dev))
        call("cuCtxSetCurrent",(P,ctx))
        close.callback(call,"cuCtxSetCurrent",(P,None))
        buf=(U*(3*len(pairs)))()
        addr=D()
        call("cuMemAlloc_v2",out(addr),(SIZE,ct.sizeof(buf)))
        close.callback(call,"cuMemFree_v2",(D,addr))
        for name,arch,ptx in sources():
            image=ptx if compile_ptx is None else compile_ptx(ptx)
            body=ct.create_string_buffer(image)
            mod,fn=P(),P()
            call("cuModuleLoadData",out(mod),(P,body))
            try:
                call("cuModuleGetFunction",out(fn),(P,mod),(ct.c_char_p,b"corpus_s16_k8"))
                for idx in range(len(pairs)):
                    buf[3*idx:3*idx+3]=[0xc71c8765,0x1133ff77,0x3589bf33]
                call("cuMemcpyHtoD_v2",(D,addr),(P,ct.addressof(buf)),(SIZE,ct.sizeof(buf)))
                dest,a,b=D(),ct.c_int16(),ct.c_int16()
                argv=(P*3)(ct.addressof(dest),ct.addressof(a),ct.addressof(b))
                for i,(a.value,b.value) in enumerate(pairs):
                    dest.value=addr.value+12*i+4
                    call("cuLaunchKernel",(P,fn),(U,1),(U,1),(U,1),(U,1),(U,1),(U,1),
                         (U,0),(P,None),(ct.POINTER(P),argv),(P,None))
                call("cuCtxSynchronize")
                call("cuMemcpyDtoH_v2",(P,ct.addressof(buf)),(D,addr),(SIZE,ct.sizeof(buf)))
                require(all(buf[i*3]==0xc71c8765 and buf[i*3+2]==0x3589bf33 for i in range(len(pairs))),
                        "guard changed")
                observed=buf[1::3]
                report["runs"].append(dict(variant=name,source_target=arch,guards=True,source=sha256(ptx).hexdigest(),
                                           outputs=words(observed),differences=sum(x!=y for x,y in zip(gold,observed))))
            finally:
                call("cuModuleUnload",(P,mod))
    validate(report,route)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    if opt.out:
        require(not opt.out.resolve().is_relative_to(ROOT) and not opt.out.exists(),"new report outside source required")
    result=run()
    if opt.out:
        with opt.out.open("x",encoding="utf8",newline="\n") as handle:
            handle.write(json.dumps(result,indent=2)+"\n")
    print([(r["variant"],r["source_target"],r["differences"]) for r in result["runs"]])
