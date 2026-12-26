// SPDX-License-Identifier: AGPL-3.0-only
// twiddle_gpu_bench -- not a ctest. Rejected GPU twiddle table (shader twiddle_f32.comp) against the long double CPU table: time with download, max ulp, identical entries. Usage: twiddle_gpu_bench <device index> <path of twiddle_f32.spv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include "vkc/context.hh"
static std::vector<uint32_t> W;
using C = std::chrono::steady_clock; static double ms(C::time_point a){return std::chrono::duration<double,std::milli>(C::now()-a).count();}
static double ulps(float got, long double ref){ float r=(float)ref; if(r==got) return 0; float nb=std::nextafter(r,got>r?1e30f:-1e30f); double ulp=std::fabs((double)nb-(double)r); return std::fabs((double)got-(double)ref)/ulp; }
int main(int argc,char**argv){
 std::ifstream f(argv[2],std::ios::binary|std::ios::ate); size_t sz=f.tellg(); f.seekg(0); W.assign(sz/4,0); f.read((char*)W.data(),sz);
 auto ctx=vkc::Context::create(); vkc::DeviceRequirements rq; rq.force_index=atoi(argv[1]); rq.cache_dir="-"; auto dr=ctx.value()->create_device(rq); auto&dev=*dr.value();
 auto mk=[&](size_t b){vkc::BufferDesc d; d.size=b; d.memory=vkc::MemoryKind::DeviceLocal; d.usage=vkc::kStorage|vkc::kTransferSrc|vkc::kTransferDst; return std::move(dev.create_buffer(d).value());};
 vkc::KernelSet ks{"tw",{}}; vkc::KernelVariant v; v.name="t"; vkc::Spirv s; s.words=W.data(); s.count=W.size(); v.code=s; v.push_constant_bytes=8; v.storage_buffers=1; v.local_size[0]=256; ks.variants.push_back(v);
 auto k=dev.create_kernel(ks); if(!k.ok()){std::printf("kernel fail\n");return 1;}
 for(int lg: {12,16,20,22}){ uint32_t n=1u<<lg, cnt=n/2; auto b=mk((size_t)cnt*8); std::vector<float> out((size_t)cnt*2);
  double tg=1e30; for(int r=0;r<5;++r){auto t0=C::now(); uint32_t p[2]={n,cnt}; dev.run(*k.value(),{(cnt+255)/256,1,1},{b.get()},p,8); dev.download(*b,out.data(),(size_t)cnt*8); tg=std::min(tg,ms(t0));}
  double mx=0, mabs=0; size_t exact=0; for(uint32_t m=0;m<cnt;++m){ long double a=-2.0L*3.14159265358979323846264338327950288L*m/n; double e1=ulps(out[2*m],cosl(a)), e2=ulps(out[2*m+1],sinl(a)); { double a1=std::fabs((double)out[2*m]-(double)cosl(a)), a2=std::fabs((double)out[2*m+1]-(double)sinl(a)); mabs=std::max(mabs,std::max(a1,a2)); if(std::fabs((double)cosl(a))>0.1) mx=std::max(mx,e1); if(std::fabs((double)sinl(a))>0.1) mx=std::max(mx,e2);}  if(e1==0&&e2==0) ++exact; }
  double tc=1e30; std::vector<float> ref((size_t)cnt*2); for(int r=0;r<3;++r){auto t0=C::now(); for(uint32_t m=0;m<cnt;++m){ long double a=-2.0L*3.14159265358979323846264338327950288L*m/n; ref[2*m]=(float)cosl(a); ref[2*m+1]=(float)sinl(a);} tc=std::min(tc,ms(t0));}
  std::printf("dev %s n=2^%d (%u entries): CPU long double loop %.2f ms | GPU f32 (with download) %.2f ms | max error %.2f ulp (|value|>0.1), max abs error %.3g, identical entries %.2f%%\n",argv[1],lg,cnt,tc,tg,mx,mabs,100.0*exact/cnt);}
}
