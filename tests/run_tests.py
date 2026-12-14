import numpy as np, subprocess, sys, os
W,H,N = 100,76,7
rng = np.random.default_rng(1)
def gen(fmt):
    yy,xx = np.mgrid[0:H,0:W]
    planes=[]
    sub = fmt=="YUV420PS"
    np_ = 1 if fmt=="Y32" else 3
    out=[]
    for n in range(N):
        for i in range(np_):
            h,w = (H//2,W//2) if (sub and i) else (H,W)
            y,x = np.mgrid[0:h,0:w]
            base = 0.5+0.3*np.sin(x/7.0+n*0.3+i)*np.cos(y/5.0-i)
            if fmt!="RGBPS" and i: base -= 0.5
            out.append((base + rng.normal(0,0.05,(h,w))).astype(np.float32))
    return np.concatenate([a.ravel() for a in out])
cases = [
 # name, fmt, vs stages, avs script
 ("gray spatial", "Y32", ["BM3D:sigma=5"], "BM3D_CPU(src, sigma=5)"),
 ("420 spatial planes", "YUV420PS", ["BM3D:sigma=5,3,0;block_step=4,6;bm_range=7"], "BM3D_CPU(src, sigma=[5,3,0], block_step=[4,6], bm_range=7)"),
 ("444 chroma spatial", "YUV444PS", ["BM3D:sigma=4,3,3;chroma=1"], "BM3D_CPU(src, sigma=[4,3,3], chroma=true)"),
 ("rgb spatial", "RGBPS", ["BM3D:sigma=3,4,5"], "BM3D_CPU(src, sigma=[3,4,5])"),
 ("420 final", "YUV420PS", ["BM3D:sigma=5", "BM3D:clip=orig;ref=1;sigma=5"], "b=BM3D_CPU(src, sigma=5)\nBM3D_CPU(src, ref=b, sigma=5)"),
 ("420 temporal intermediate", "YUV420PS", ["BM3D:sigma=5,5,0;radius=1"], "BM3D_CPU(src, sigma=[5,5,0], radius=1)"),
 ("420 v2 radius1", "YUV420PS", ["BM3Dv2:sigma=5,3;radius=1"], "BM3Dv2_CPU(src, sigma=[5,3], radius=1)"),
 ("444 chroma v2 radius2 final", "YUV444PS", ["BM3Dv2:sigma=4;radius=2;chroma=1", "BM3Dv2:clip=orig;ref=1;sigma=4;radius=2;chroma=1"],
    "b=BM3Dv2_CPU(src, sigma=4, radius=2, chroma=true)\nBM3Dv2_CPU(src, ref=b, sigma=4, radius=2, chroma=true)"),
 ("gray v2 ps", "Y32", ["BM3D:sigma=6;radius=2;ps_num=3;ps_range=5;block_step=3","VAggregate:src=1;planes=0"], "BM3Dv2_CPU(src, sigma=6, radius=2, ps_num=3, ps_range=5, block_step=3)"),
 ("vaggregate explicit", "YUV420PS", ["BM3D:sigma=5,0,5;radius=1", "VAggregate:src=1;planes=0,2"], "BM3D_VAggregate(BM3D_CPU(src, sigma=[5,0,5], radius=1), src, planes=[0,2])"),
 ("vaggregate props", "YUV420PS", ["BM3D:sigma=5,0,5;radius=1", "VAggregate:src=1;planes=0,2"], "BM3D_VAggregate(BM3D_CPU(src, sigma=[5,0,5], radius=1), src)"),
 ("cropped input spatial", "YUV420PS", ["BM3D:sigma=5,3"], "BM3D_CPU(src.AddBorders(16,0,8,0).Crop(16,0,-8,0), sigma=[5,3])"),
 ("cropped input temporal final", "YUV444PS", ["BM3Dv2:sigma=5;radius=1;chroma=1","BM3Dv2:clip=orig;ref=1;sigma=5;radius=1;chroma=1"],
   "c=src.AddBorders(16,0,8,0).Crop(16,0,-8,0)\nb=BM3Dv2_CPU(c, sigma=5, radius=1, chroma=true)\nBM3Dv2_CPU(c, ref=b, sigma=5, radius=1, chroma=true)"),
 ("old form VAggregate(radius=1)", "YUV420PS", ["BM3Dv2:sigma=5,3;radius=1"], "BM3D_CPU(src, sigma=[5,3], radius=1).BM3D_VAggregate(radius=1)"),
 ("old form VAggregate() via props", "YUV444PS", ["BM3Dv2:sigma=4;radius=2;chroma=1"], "BM3D_CPU(src, sigma=4, radius=2, chroma=true).BM3D_VAggregate()"),
 ("old form final, MT", "Y32", ["BM3D:sigma=6;radius=2","VAggregate:src=1;planes=0","BM3D:clip=orig;ref=1;sigma=6;radius=2","VAggregate:src=1;planes=0"],
   "b=BM3D_CPU(src, sigma=6, radius=2).BM3D_VAggregate(radius=2)\nBM3D_CPU(src, ref=b, sigma=6, radius=2).BM3D_VAggregate(radius=2).Prefetch(2)"),
 ("rgb v2 radius1 MT", "RGBPS", ["BM3Dv2:sigma=3,0,5;radius=1"], "BM3Dv2_CPU(src, sigma=[3,0,5], radius=1).Prefetch(2)"),
]
fails=0
for name,fmt,vs,avs in cases:
    if vs is None: continue
    data = gen(fmt); data.tofile("in.raw")
    r1=subprocess.run(["./vshost","in.raw",str(W),str(H),str(N),fmt,"ref.raw","/tmp/b/libvsbm3dcpu.so"]+vs,capture_output=True,text=True)
    open("t.avs","w").write(avs)
    r2=subprocess.run(["./host","t.avs","in.raw",str(W),str(H),str(N),fmt,"out.raw","/tmp/b/libbm3dcpu.so"],capture_output=True,text=True)
    if r1.returncode or r2.returncode:
        print("FAIL", name, r1.stderr.strip(), "|", r2.stderr.strip()); fails+=1; continue
    a=np.fromfile("ref.raw",np.float32); b=np.fromfile("out.raw",np.float32)
    if "intermediate" in name:
        # unprocessed plane content of the intermediate is undefined/zero; compare Y,U only
        per = (H*2*3)*W + 2*(H//2*2*3)*(W//2)
        a=a.reshape(N,-1)[:, :per - (H//2*2*3)*(W//2)]; b=b.reshape(N,-1)[:, :per - (H//2*2*3)*(W//2)]
    same = a.shape==b.shape and np.array_equal(a,b)
    diff = np.abs(a-b).max() if a.shape==b.shape else "shape %s vs %s"%(a.shape,b.shape)
    changed = np.abs(b - (data if b.size==data.size else b)).mean()
    print(("PASS " if same else "FAIL ")+name, "maxdiff",diff, "mean|out-in| %.4f"%changed)
    fails += not same
print("fails:",fails); sys.exit(fails>0)
