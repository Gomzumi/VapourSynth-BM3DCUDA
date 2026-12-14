// Minimal AviSynth+ host: feeds raw float planes from a file as "src",
// evaluates a script and dumps all output frames' planes (in Y,U,V / R,G,B order).
#include <avisynth.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
const AVS_Linkage* AVS_linkage = nullptr;

class RawSource : public IClip {
  VideoInfo vi; std::vector<float> data; size_t frame_elems;
  int planes[4]; int np;
public:
  RawSource(const char* path, int w, int h, int n, int pixel_type) {
    memset(&vi, 0, sizeof(vi)); vi.width=w; vi.height=h; vi.num_frames=n; vi.pixel_type=pixel_type;
    vi.fps_numerator=24; vi.fps_denominator=1;
    if (vi.IsY()) { np=1; planes[0]=PLANAR_Y; }
    else if (vi.IsPlanarRGB()) { np=3; planes[0]=PLANAR_R; planes[1]=PLANAR_G; planes[2]=PLANAR_B; }
    else { np=3; planes[0]=PLANAR_Y; planes[1]=PLANAR_U; planes[2]=PLANAR_V; }
    frame_elems=0; for(int i=0;i<np;i++) frame_elems += (size_t)pw(i)*ph(i);
    data.resize(frame_elems*n);
    FILE* f=fopen(path,"rb"); if(!f||fread(data.data(),4,data.size(),f)!=data.size()){fprintf(stderr,"read fail\n");exit(1);} fclose(f);
  }
  int pw(int i){ return i? vi.width>>vi.GetPlaneWidthSubsampling(planes[i]) : vi.width; }
  int ph(int i){ return i? vi.height>>vi.GetPlaneHeightSubsampling(planes[i]) : vi.height; }
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame f = env->NewVideoFrame(vi);
    const float* s = data.data()+frame_elems*n;
    for(int i=0;i<np;i++){ int w=pw(i),h=ph(i); float* d=(float*)f->GetWritePtr(planes[i]); int p=f->GetPitch(planes[i])/4;
      for(int y=0;y<h;y++){ memcpy(d+(size_t)y*p, s, w*4); s+=w; } }
    return f;
  }
  bool __stdcall GetParity(int){return false;}
  void __stdcall GetAudio(void*,int64_t,int64_t,IScriptEnvironment*){}
  int __stdcall SetCacheHints(int,int){return 0;}
  const VideoInfo& __stdcall GetVideoInfo(){return vi;}
};

int main(int argc, char** argv) {
  if (argc < 9) { fprintf(stderr,"usage: host script.avs in.raw w h n pixel_type(Y32|YUV444PS|YUV420PS|RGBPS) out.raw plugin...\n"); return 2; }
  std::ifstream sf(argv[1]); std::stringstream ss; ss<<sf.rdbuf();
  std::string pt=argv[6]; int ptype = pt=="Y32"?VideoInfo::CS_Y32: pt=="YUV444PS"?VideoInfo::CS_YUV444PS: pt=="YUV420PS"?VideoInfo::CS_YUV420PS: VideoInfo::CS_RGBPS;
  IScriptEnvironment* env = CreateScriptEnvironment(AVISYNTH_INTERFACE_VERSION);
  AVS_linkage = env->GetAVSLinkage();
  try {
    for (int i=8;i<argc;i++) env->Invoke("LoadPlugin", AVSValue(argv[i]));
    PClip src = new RawSource(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), ptype);
    env->SetVar("src", AVSValue(src));
    AVSValue res = env->Invoke("Eval", AVSValue(ss.str().c_str()));
    PClip c = res.AsClip(); const VideoInfo& vi = c->GetVideoInfo();
    int planes[3]; int np;
    if (vi.IsY()) { np=1; planes[0]=PLANAR_Y; } else if (vi.IsPlanarRGB()) { np=3; planes[0]=PLANAR_R; planes[1]=PLANAR_G; planes[2]=PLANAR_B; } else { np=3; planes[0]=PLANAR_Y; planes[1]=PLANAR_U; planes[2]=PLANAR_V; }
    FILE* o=fopen(argv[7],"wb");
    for (int n=0;n<vi.num_frames;n++){ PVideoFrame f=c->GetFrame(n,env);
      for(int i=0;i<np;i++){ int w=f->GetRowSize(planes[i])/4, h=f->GetHeight(planes[i]); const float* s=(const float*)f->GetReadPtr(planes[i]); int p=f->GetPitch(planes[i])/4;
        for(int y=0;y<h;y++) fwrite(s+(size_t)y*p,4,w,o); } }
    fclose(o);
    fprintf(stderr,"ok %dx%d n=%d\n", vi.width, vi.height, vi.num_frames);
  } catch (const AvisynthError& e) { fprintf(stderr,"AvisynthError: %s\n", e.msg); return 1; }
  env->DeleteScriptEnvironment();
  return 0;
}
