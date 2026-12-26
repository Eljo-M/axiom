"""Numerical comparison of three scalar PTX entries. Run on SM 12.0 with a reviewed assembler."""
from pathlib import Path
from contextlib import ExitStack
import ctypes as c, hashlib, subprocess, tempfile, sys, json, time
import numpy as np
from cuda_driver import I,U,P,D,SIZE,PTXAS_SHA,driver,out,require
ROOT=Path(__file__).resolve().parent
PIN={'source':'8c6ccfbf1ffb58325088be43518a6dc34cbf3e019beb8e282653266924b2f0e5',
     'emitted':'d4a03677f8a9ce728261acdc952aca647009cfe1fd934d83f348df17671d503c'}
sha=lambda data:hashlib.sha256(data).hexdigest()
MASK=(1<<32)-1
def sources():
    data={}
    for name,h in PIN.items():
        buf=(ROOT/(name+'.ptx')).read_bytes()
        require(sha(buf)==h,'PTX hash changed')
        data[name]=buf.decode()
    require(data['emitted'].count('setp.lt.s16 ')==1,'control requires exactly one predicate')
    data['wrong_unsigned']=data['emitted'].replace('setp.lt.s16 ','setp.lt.u16 ')
    return data

def compiled(name,code,call,st,tmp):
    p=tmp/(name+'.ptx')
    p.write_bytes(code.encode('ascii'))
    f=p.with_suffix('.cubin')
    tool=Path(sys.executable).parent.parent/'Lib/site-packages/triton/backends/nvidia/bin/ptxas.exe'
    require(sha(tool.read_bytes())==PTXAS_SHA,'assembler pin mismatch')
    target='sm_120a' if '.target sm_120a' in code else 'sm_120'
    r=subprocess.run([str(tool),'-arch='+target,'-v',p.name,'-o',f.name],capture_output=True,text=True,cwd=tmp,timeout=30)
    require(r.returncode==0,r.stderr)
    image=c.create_string_buffer(f.read_bytes())
    mod,fn=P(),P()
    call('cuModuleLoadData',out(mod),(P,image))
    st.callback(call,'cuModuleUnload',(P,mod))
    call('cuModuleGetFunction',out(fn),(P,mod),(c.c_char_p,b'axiom_s16_pred_accept'))
    return fn,dict(target=target,ptx_sha256=sha(p.read_bytes()),cubin_sha256=sha(f.read_bytes()),assembly_log=r.stderr)

def context(st):
    call=driver()
    call('cuInit',(U,0))
    dev,major,minor=I(),I(),I()
    call('cuDeviceGet',out(dev),(I,0))
    name=c.create_string_buffer(256)
    call('cuDeviceGetName',(P,name),(I,len(name)),(I,dev))
    call('cuDeviceComputeCapability',out(major),out(minor),(I,dev))
    require((major.value,minor.value)==(12,0),'SM 12.0 required')
    ctx=P()
    call('cuDevicePrimaryCtxRetain',out(ctx),(I,dev))
    st.callback(call,'cuDevicePrimaryCtxRelease_v2',(I,dev))
    call('cuCtxSetCurrent',(P,ctx))
    st.callback(call,'cuCtxSetCurrent',(P,None))
    return call,name.value.decode()

def scalar(a,b,wrong=False):
    # Direct integer semantics, including the unrepresentable signed magnitude.
    use_min=((a&65535)<(b&65535)) if wrong else a<b
    x=min(a,b) if use_min else (-32768 if a==-32768 else abs(a))
    val=x+int(a==b)
    return (~val if a<b and b!=0 else val)&MASK

def cases():
    corners=[-32768,-32767,-30000,-257,-128,-2,-1,0,1,2,127,256,257,30000,32766,32767]
    yield [(x,y) for x in corners for y in corners]
    for lane in range(4):
        for first in range(-32768,32768,4096):
            yield [(a,(0,a,-a-1,((a*19717+1207)&65535)-32768)[lane]) for a in range(first,first+4096)]

def execute():
    start=time.monotonic()
    with ExitStack() as st,tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        call,device=context(st)
        report=dict(device=device,ptxas_sha256=PTXAS_SHA,kernels={})
        addr=D()
        arr=np.empty((4096,3),dtype='u4')
        call('cuMemAlloc_v2',out(addr),(SIZE,arr.nbytes))
        st.callback(call,'cuMemFree_v2',(D,addr))
        for name,code in sources().items():
            fn,row=compiled(name,code,call,st,Path(tmp))
            ptr,va,vb=D(),c.c_int16(),c.c_int16()
            args=(P*3)(c.addressof(ptr),c.addressof(va),c.addressof(vb))
            row.update(launches=0,errors=0,guard_failures=0,differences_from_signed=0,witnesses=[])
            checked=hashlib.sha256()
            for batch in cases():
                n=len(batch)
                expected=np.array([scalar(a,b,name=='wrong_unsigned') for a,b in batch],dtype='u4')
                signed=np.array([scalar(a,b) for a,b in batch],dtype='u4')
                arr[:,0]=0x31415926
                arr[:,2]=0x27182818
                arr[:n,1]=expected^np.uint32(MASK)
                call('cuMemcpyHtoD_v2',(D,addr),(P,arr.ctypes.data),(SIZE,arr.nbytes))
                for lane,(a,b) in enumerate(batch):
                    ptr.value=addr.value+lane*12+4
                    va.value,vb.value=a,b
                    call('cuLaunchKernel',(P,fn),(U,1),(U,1),(U,1),(U,1),(U,1),(U,1),(U,0),(P,None),(c.POINTER(P),args),(P,None))
                call('cuCtxSynchronize')
                call('cuMemcpyDtoH_v2',(P,arr.ctypes.data),(D,addr),(SIZE,arr.nbytes))
                got=arr[:n,1]
                row['launches']+=n
                row['errors']+=int(np.count_nonzero(got!=expected))
                row['guard_failures']+=int(np.count_nonzero(arr[:,0]!=0x31415926)+np.count_nonzero(arr[:,2]!=0x27182818))
                row['differences_from_signed']+=int(np.count_nonzero(got!=signed))
                if len(row['witnesses'])<6:
                    for j in np.flatnonzero(got!=signed)[:6-len(row['witnesses'])]:
                        row['witnesses'].append([*batch[j],int(got[j]),int(signed[j])])
                checked.update(got.tobytes())
                require(row['errors']==row['guard_failures']==0,(name,row['errors'],row['guard_failures']))
            row['output_sha256']=checked.hexdigest()
            require((row['differences_from_signed']>0)==(name=='wrong_unsigned'),name)
            report['kernels'][name]=row
            print(name,row['launches'],row['errors'],row['differences_from_signed'],flush=True)
        require(report['kernels']['emitted']['output_sha256']==report['kernels']['source']['output_sha256'],'snippet divergence')
        report['elapsed_s']=round(time.monotonic()-start,4)
        (ROOT/'scalar.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':execute()
