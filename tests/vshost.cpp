// Reference host: runs the upstream (API3) VapourSynth plugin through VapourSynth R72's C API.
// usage: vshost in.raw w h n fmt out.raw plugin.so "Func1:k=v,v;k=v" ["Func2:...;ref=prev"]
// Special arg "src=orig" in a stage sets "src" to the input clip (for VAggregate),
// "ref=prev" uses the previous stage output; stage input "clip" is previous output unless "clip=orig".
#include <VapourSynth4.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sstream>
static const VSAPI* vsapi;
struct Src { std::vector<float> data; VSVideoInfo vi; size_t fe; };
static const VSFrame* VS_CC srcGet(int n, int ar, void* inst, void**, VSFrameContext*, VSCore* core, const VSAPI*) {
  if (ar != arInitial) return nullptr;
  Src* s=(Src*)inst; VSFrame* f=vsapi->newVideoFrame(&s->vi.format, s->vi.width, s->vi.height, nullptr, core);
  const float* p=s->data.data()+s->fe*n;
  for(int i=0;i<s->vi.format.numPlanes;i++){ int w=vsapi->getFrameWidth(f,i),h=vsapi->getFrameHeight(f,i); auto st=vsapi->getStride(f,i)/4; float* d=(float*)vsapi->getWritePtr(f,i);
    for(int y=0;y<h;y++){ memcpy(d+y*st,p,w*4); p+=w; } }
  return f;
}
int main(int argc,char**argv){
  vsapi=getVapourSynthAPI(VAPOURSYNTH_API_VERSION); VSCore* core=vsapi->createCore(0);
  vsapi->setThreadCount(1, core);
  Src* s=new Src; int w=atoi(argv[2]),h=atoi(argv[3]),n=atoi(argv[4]); std::string f=argv[5];
  int cf = f=="Y32"?cfGray: f=="RGBPS"?cfRGB: cfYUV; int ssw=f=="YUV420PS", ssh=ssw;
  vsapi->queryVideoFormat(&s->vi.format, cf, stFloat, 32, ssw, ssh, core);
  s->vi.width=w; s->vi.height=h; s->vi.numFrames=n; s->vi.fpsNum=24; s->vi.fpsDen=1;
  s->fe=0; for(int i=0;i<s->vi.format.numPlanes;i++) s->fe += (size_t)(i? w>>ssw:w)*(i?h>>ssh:h);
  s->data.resize(s->fe*n); FILE* fi=fopen(argv[1],"rb"); fread(s->data.data(),4,s->data.size(),fi); fclose(fi);
  VSNode* orig=vsapi->createVideoFilter2("Src",&s->vi,srcGet,nullptr,fmParallel,nullptr,0,s,core);
  VSMap* lm=vsapi->createMap(); vsapi->mapSetData(lm,"path",argv[7],-1,dtUtf8,maReplace);
  VSMap* r=vsapi->invoke(vsapi->getPluginByID("com.vapoursynth.std",core),"LoadPlugin",lm);
  if(vsapi->mapGetError(r)){fprintf(stderr,"%s\n",vsapi->mapGetError(r));return 1;}
  VSPlugin* pl=vsapi->getPluginByID("com.wolframrhodium.bm3dcpu",core);
  VSNode* prev=orig;
  for(int a=8;a<argc;a++){
    std::string st=argv[a]; auto c=st.find(':'); std::string fn=st.substr(0,c), rest=st.substr(c+1);
    VSMap* in=vsapi->createMap(); bool clip_orig=false;
    std::stringstream ss(rest); std::string kv;
    while(std::getline(ss,kv,';')){ if(kv.empty())continue; auto e=kv.find('='); std::string k=kv.substr(0,e), v=kv.substr(e+1);
      if(k=="ref") { vsapi->mapSetNode(in,"ref",prev,maReplace); continue; }
      if(k=="src") { vsapi->mapSetNode(in,"src",orig,maReplace); continue; }
      if(k=="clip") { clip_orig=true; continue; }
      std::stringstream vs(v); std::string x;
      while(std::getline(vs,x,',')){ if(k=="sigma") vsapi->mapSetFloat(in,k.c_str(),atof(x.c_str()),maAppend); else vsapi->mapSetInt(in,k.c_str(),atoi(x.c_str()),maAppend);} }
    vsapi->mapSetNode(in,"clip",clip_orig?orig:prev,maReplace);
    VSMap* out=vsapi->invoke(pl,fn.c_str(),in);
    if(vsapi->mapGetError(out)){fprintf(stderr,"%s\n",vsapi->mapGetError(out));return 1;}
    prev=vsapi->mapGetNode(out,"clip",0,nullptr);
  }
  const VSVideoInfo* vi=vsapi->getVideoInfo(prev); FILE* o=fopen(argv[6],"wb");
  for(int k=0;k<vi->numFrames;k++){ char err[256]; const VSFrame* fr=vsapi->getFrame(k,prev,err,256); if(!fr){fprintf(stderr,"%s\n",err);return 1;}
    for(int i=0;i<vi->format.numPlanes;i++){ int pw=vsapi->getFrameWidth(fr,i),ph=vsapi->getFrameHeight(fr,i); auto st=vsapi->getStride(fr,i)/4; const float* p=(const float*)vsapi->getReadPtr(fr,i);
      for(int y=0;y<ph;y++) fwrite(p+y*st,4,pw,o);} vsapi->freeFrame(fr);}
  fclose(o); fprintf(stderr,"ok %dx%d n=%d\n",vi->width,vi->height,vi->numFrames); return 0;
}
