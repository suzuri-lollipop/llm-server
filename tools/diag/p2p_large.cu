#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__global__ void probe(const float* src, float* dst, long n){ long i=blockIdx.x*(long)blockDim.x+threadIdx.x; if(i<n) dst[i]=src[i]; }
int main(){
  cudaSetDevice(0); cudaDeviceEnablePeerAccess(1,0);
  cudaSetDevice(1); cudaDeviceEnablePeerAccess(0,0); cudaSetDevice(0);
  long GB=1L<<30;
  for (long size : {256L<<20, 1L<<30, 4L<<30, 8L<<30}) {
    float *rem=nullptr,*loc=nullptr;
    cudaSetDevice(1); cudaError_t e=cudaMalloc(&rem,size); cudaSetDevice(0);
    if(e!=cudaSuccess){ printf("size %ldMB: peer malloc FAIL %s\n", size>>20, cudaGetErrorString(e)); continue; }
    cudaMalloc(&loc, 4096*4);
    long nfloat=size/4;
    float *h=(float*)malloc(size);
    for(long i=0;i<nfloat;i++) h[i]=(float)(i%997)*0.25f;
    cudaMemcpy(rem,h,size,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
    // probe several offsets
    int bad_total=0;
    for (long off : {0L, (long)(64<<20)/4, (long)(200<<20)/4, (long)(256<<20)/4, (long)(512<<20)/4, nfloat-4096}) {
      if(off<0||off+4096>nfloat) continue;
      cudaMemset(loc,0,4096*4);
      probe<<<16,256>>>(rem+off, loc, 4096);
      cudaDeviceSynchronize();
      float o[4096]; cudaMemcpy(o,loc,4096*4,cudaMemcpyDeviceToHost);
      int bad=0; for(int i=0;i<4096;i++) if(o[i]!=h[off+i]) bad++;
      if(bad) bad_total++;
      printf("size %5ldMB off %6ldMB: bad=%d\n", size>>20, (off*4)>>20, bad);
    }
    cudaFree(rem); cudaFree(loc); free(h);
    printf("  -> %s\n", bad_total? "FAIL":"OK");
  }
  return 0;
}
