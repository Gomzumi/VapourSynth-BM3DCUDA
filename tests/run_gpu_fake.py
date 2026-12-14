import numpy as np, subprocess, sys
sys.argv=[sys.argv[0]]
exec(open("run_tests.py").read().split("cases = [")[0])   # reuse gen(), W,H,N
cases = [
 ("gray spatial","Y32","BM3D_X(src, sigma=5)"),
 ("420 planes","YUV420PS","BM3D_X(src, sigma=[5,3,0], block_step=[4,6], bm_range=7)"),
 ("444 chroma","YUV444PS","BM3D_X(src, sigma=[4,3,3], chroma=true)"),
 ("444 chroma skip U","YUV444PS","BM3D_X(src, sigma=[4,0,3], chroma=true)"),
 ("rgb","RGBPS","BM3D_X(src, sigma=[3,4,5])"),
 ("420 final","YUV420PS","b=BM3D_X(src, sigma=5)\nBM3D_X(src, ref=b, sigma=5)"),
 ("420 intermediate","YUV420PS","BM3D_X(src, sigma=[5,5,0], radius=1)"),
 ("420 v2 legacy r1","YUV420PS","BM3Dv2_X(src, sigma=[5,3], radius=1, TM)"),
 ("444 chroma v2 r2 final","YUV444PS","b=BM3Dv2_X(src, sigma=4, radius=2, chroma=true, TM)\nBM3Dv2_X(src, ref=b, sigma=4, radius=2, chroma=true, TM)"),
 ("gray v2 ps","Y32","BM3Dv2_X(src, sigma=6, radius=2, ps_num=3, ps_range=5, block_step=3, TM)"),
 ("cropped final","YUV420PS","c=src.AddBorders(16,0,8,0).Crop(16,0,-8,0)\nb=BM3D_X(c, sigma=[5,3])\nBM3D_X(c, ref=b, sigma=[5,3])"),
 ("rgb v2 MT","RGBPS","BM3Dv2_X(src, sigma=[3,0,5], radius=1, TM).Prefetch(2)"),
 ("ROLL 420 r1 chunk4","YUV420PS","BM3Dv2_X(src, sigma=[5,3], radius=1)"),
 ("ROLL 420 r1 chunk3 cache2","YUV420PS","BM3Dv2_X(src, sigma=[5,3,0], radius=1, rolling_chunk=3, rolling_cache_chunks=2)"),
 ("ROLL gray r2 chunk2","Y32","BM3Dv2_X(src, sigma=6, radius=2, rolling_chunk=2, ps_num=3)"),
 ("ROLL 444 chroma r2 final","YUV444PS","b=BM3Dv2_X(src, sigma=4, radius=2, chroma=true)\nBM3Dv2_X(src, ref=b, sigma=4, radius=2, chroma=true, rolling_chunk=5)"),
 ("ROLL rgb r1 final MT","RGBPS","b=BM3Dv2_X(src, sigma=[3,0,5], radius=1)\nBM3Dv2_X(src, ref=b, sigma=[3,0,5], radius=1).Prefetch(2)"),
 ("ROLL reverse access","YUV420PS","BM3Dv2_X(src, sigma=[5,3], radius=1, rolling_chunk=3).Reverse()"),
 ("444 chroma MT fast=false","YUV444PS","BM3D_X(src, sigma=[4,3,3], chroma=true, FAST).Prefetch(2)"),
]
fails=0
for name,fmt,scr in cases:
    gen(fmt).tofile("in.raw")
    cpu=scr.replace("BM3D_X","BM3D_CPU").replace("BM3Dv2_X","BM3Dv2_CPU").replace(", TM","").replace(", FAST","")
    import re; cpu=re.sub(r", rolling_\w+=\d+","",cpu)
    gpu=scr.replace("BM3D_X","BM3D_CUDA").replace("BM3Dv2_X","BM3Dv2_CUDA").replace("TM",'temporal_mode="legacy"').replace("FAST","fast=false")
    outs=[]
    for s,plug,o in ((cpu,"/tmp/b/libbm3dcpu.so","a.raw"),(gpu,"./libbm3dcuda_fake.so","b.raw")):
        open("t.avs","w").write(s)
        r=subprocess.run(["./host","t.avs","in.raw",str(W),str(H),str(N),fmt,o,"/tmp/b/libbm3dcpu.so",plug] if plug!="/tmp/b/libbm3dcpu.so" else ["./host","t.avs","in.raw",str(W),str(H),str(N),fmt,o,plug],capture_output=True,text=True)
        if r.returncode: print("ERR",name,r.stderr.strip()); fails+=1; break
        outs.append(np.fromfile(o,np.float32))
    else:
        a,b=outs
        if "intermediate" in name:
            cut=(H//2*2*3)*(W//2); a=a.reshape(N,-1)[:,:-cut]; b=b.reshape(N,-1)[:,:-cut]
        ok=a.shape==b.shape and np.array_equal(a,b)
        print(("PASS " if ok else "FAIL ")+name, "" if ok else np.abs(a-b).max())
        fails+=not ok
print("fails:",fails)
