"""Focused single-thread diagnostic for signed-16 negation + equality lowering."""
from pathlib import Path
import json, ctypes as c, hashlib, sys, subprocess, tempfile, itertools, struct
from contextlib import ExitStack
from cuda_driver import require, driver, I,U,D,P,SIZE,out,PTXAS_SHA
R=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def reference(a,b):
    # Explicit sign-extension to the output word. The one unrepresentable
    # positive magnitude wraps to -32768 under 16-bit arithmetic.
    neg=c.c_int16(-a).value
    sel=abs(neg) if neg==b else neg-b
    return c.c_uint32(c.c_int16(sel).value).value
def cases():
    x=[-32768,-32767,-32766,-257,-129,-1,0,1,127,256,32766,32767]
    cross=list(itertools.product(x,x))
    special=[(a,c.c_int16(-a+d).value) for d in (0,-1,1) for a in range(-32768,32768,157)]
    return list(dict.fromkeys(cross+special))
def programs():
    for variant in ['original','fixed','control']:
        p=R/(variant+'.ptx')
        src=p.read_bytes()
        yield variant,src
def main():
    tool=Path(sys.executable).parent.parent/'Lib/site-packages/triton/backends/nvidia/bin/ptxas.exe'
    require(sha(tool.read_bytes())==PTXAS_SHA,'assembler version mismatch')
    caseset=cases()
    oracle=[reference(a,b) for a,b in caseset]
    call=driver();call('cuInit',(U,0))
    dev=I();major=I();minor=I();ver=I()
    call('cuDeviceGet',out(dev),(I,0));call('cuDriverGetVersion',out(ver))
    call('cuDeviceComputeCapability',out(major),out(minor),(I,dev))
    require((major.value,minor.value)==(12,0),'requires SM120')
    model=c.create_string_buffer(256)
    call('cuDeviceGetName',(P,model),(I,256),(I,dev))
    report=dict(device=model.value.decode(),driver_api=ver.value,ptxas=PTXAS_SHA,cases=len(caseset),results=[])
    old=json.loads((R/'scalar_examples.json').read_bytes())['items']
    with tempfile.TemporaryDirectory(dir=R) as td, ExitStack() as st:
        ctx=P();call('cuDevicePrimaryCtxRetain',out(ctx),(I,dev))
        st.callback(call,'cuDevicePrimaryCtxRelease_v2',(I,dev))
        call('cuCtxSetCurrent',(P,ctx));st.callback(call,'cuCtxSetCurrent',(P,None))
        addr=D();data=(U*(3*len(oracle)))()
        call('cuMemAlloc_v2',out(addr),(SIZE,c.sizeof(data)));st.callback(call,'cuMemFree_v2',(D,addr))
        for variant,orig in programs():
            if variant!='control':
                require(all(e['ptx_sha256']==sha(orig) for e in old if e['name']=='k8_'+variant),'previous scalar source drift')
            for target in (89,120):
                code=orig.replace(b'.target sm_89',f'.target sm_{target}'.encode('ascii'))
                f=Path(td)/'case.ptx';bin=f.with_suffix('.cubin');f.write_bytes(code)
                for level in range(4):
                    subprocess.run([str(tool),'-arch=sm_120',f'-O{level}',f.name,'-o',bin.name],cwd=td,check=True,timeout=30,capture_output=True)
                    mod=P();fn=P();body=c.create_string_buffer(bin.read_bytes())
                    call('cuModuleLoadData',out(mod),(P,body))
                    try:
                        call('cuModuleGetFunction',out(fn),(P,mod),(c.c_char_p,b'corpus_s16_k8'))
                        for i in range(len(oracle)):data[3*i:3*i+3]=[0xdead3141,0x55886622,0x44559966]
                        call('cuMemcpyHtoD_v2',(D,addr),(P,c.addressof(data)),(SIZE,c.sizeof(data)))
                        a,b,p=c.c_int16(),c.c_int16(),D()
                        params=(P*3)(c.addressof(p),c.addressof(a),c.addressof(b))
                        for i,(a.value,b.value) in enumerate(caseset):
                            p.value=addr.value+12*i+4
                            call('cuLaunchKernel',(P,fn),(U,1),(U,1),(U,1),(U,1),(U,1),(U,1),(U,0),(P,None),(c.POINTER(P),params),(P,None))
                        call('cuCtxSynchronize')
                        call('cuMemcpyDtoH_v2',(P,c.addressof(data)),(D,addr),(SIZE,c.sizeof(data)))
                        require(all(data[3*i]==0xdead3141 and data[3*i+2]==0x44559966 for i in range(len(oracle))),'guard changed')
                        wrong=[(*caseset[i],expected,data[3*i+1]) for i,expected in enumerate(oracle) if data[3*i+1]!=expected]
                        if variant=='fixed':require(not wrong,'incorrect repair')
                        if variant=='control':require(wrong,'ineffective control')
                        report['results'].append(dict(variant=variant,level=level,source_target=target,assembled_target=120,guards=True,wrong=len(wrong),examples=wrong[:3],source=sha(code),cubin=sha(bin.read_bytes()),outputs=sha(struct.pack('<%dI'%len(oracle),*data[1::3]))))
                        print(variant,target,level,len(wrong),wrong[:1],flush=True)
                    finally:call('cuModuleUnload',(P,mod))
    (R/'replay.json').write_bytes((json.dumps(report,indent=2)+'\n').encode())
if __name__=='__main__':main()
