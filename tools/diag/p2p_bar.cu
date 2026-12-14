#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
__global__ void probe(const float* src, float* dst, long n){ long i=blockIdx.x*(long)blockDim.x+threadIdx.x; if(i<n) dst[i]=src[i]; }
int main(){
  cudaSetDevice(0);
  printf("enable 0->1: %s\n", cudaGetErrorString(cudaDeviceEnablePeerAccess(1,0)));
  // allocate on device1 AFTER enabling peer (server order)
  size_t size = 20UL<<30; // 20GB
  cudaSetDevice(1);
  float* rem=nullptr; cudaError_t e=cudaMalloc(&rem,size);
  printf("peer malloc 20GB: %s ptr=%p\n", cudaGetErrorString(e), (void*)rem);
  cudaSetDevice(0);
  if(e!=cudaSuccess) return 1;
  long nfloat=size/4;
  float *loc; cudaMalloc(&loc,4096*4);
  float h[4096], o[4096];
  for(int i=0;i<4096;i++) h[i]=(float)i*0.5f;
  for (long offMB : {0L, 64L, 200L, 256L, 300L, 512L, 1024L, 4096L}) {
    long off=offMB*1024*1024/4;
    if(off+4096>nfloat) continue;
    cudaMemcpy(rem+off,h,4096*4,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
    cudaMemset(loc,0,4096*4);
    probe<<<16,256>>>(rem+off,loc,4096); cudaDeviceSynchronize();
    cudaMemcpy(o,loc,4096*4,cudaMemcpyDeviceToHost);
    int bad=0; for(int i=0;i<4096;i++) if(o[i]!=h[i]) bad++;
    printf("off %5ldMB: kernel read bad=%d\n", offMB, bad);
  }
  return 0;
}
