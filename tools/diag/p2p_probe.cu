#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ printf("ERR %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e)); } }while(0)

__global__ void copy_kernel(const float* __restrict__ src, float* __restrict__ dst, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) dst[i]=src[i];
}
__global__ void sum_kernel(const float* __restrict__ src, float* __restrict__ out, int n){
  __shared__ float s[256];
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  s[threadIdx.x]= (i<n)? src[i]:0.f; __syncthreads();
  for(int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) s[threadIdx.x]+=s[threadIdx.x+o]; __syncthreads(); }
  if(threadIdx.x==0) atomicAdd(out, s[0]);
}
int main(){
  int nd=0; cudaGetDeviceCount(&nd); printf("devices=%d\n", nd);
  if(nd<2){ printf("need 2 GPUs\n"); return 1; }
  int can01=0,can10=0;
  cudaDeviceCanAccessPeer(&can01,0,1); cudaDeviceCanAccessPeer(&can10,1,0);
  printf("canAccessPeer 0->1=%d 1->0=%d\n",can01,can10);
  CK(cudaSetDevice(0));
  cudaError_t e01=cudaDeviceEnablePeerAccess(1,0);
  printf("enablePeer(0->1)=%s\n", cudaGetErrorString(e01));
  CK(cudaSetDevice(1));
  cudaError_t e10=cudaDeviceEnablePeerAccess(0,0);
  printf("enablePeer(1->0)=%s\n", cudaGetErrorString(e10));
  CK(cudaSetDevice(0));

  const int N=1<<20; // 1M floats = 4MB
  float *h=(float*)malloc(N*4);
  for(int i=0;i<N;i++) h[i]= (float)(i%1000)*0.5f - 250.f;
  float *d0,*d1;
  CK(cudaMalloc(&d0,N*4));
  CK(cudaSetDevice(1)); CK(cudaMalloc(&d1,N*4)); CK(cudaSetDevice(0));
  printf("d0=%p d1=%p\n",(void*)d0,(void*)d1);

  // write pattern to d1 via sync Default
  CK(cudaMemcpy(d1,h,N*4,cudaMemcpyDefault));
  CK(cudaDeviceSynchronize());
  // readback d1 -> host
  float *rb=(float*)malloc(N*4);
  CK(cudaMemcpy(rb,d1,N*4,cudaMemcpyDefault));
  int bad=0; for(int i=0;i<N;i++) if(rb[i]!=h[i]) bad++;
  printf("sync H2D->d1 then D2H readback: bad=%d\n",bad);

  // simple copy kernel on dev0 reading d1 (peer) -> d0
  CK(cudaMemset(d0,0,N*4));
  copy_kernel<<<(N+255)/256,256>>>(d1,d0,N);
  cudaError_t ek=cudaGetLastError(); printf("copy_kernel launch: %s\n",cudaGetErrorString(ek));
  CK(cudaDeviceSynchronize());
  float *r0=(float*)malloc(N*4);
  CK(cudaMemcpy(r0,d0,N*4,cudaMemcpyDeviceToHost));
  bad=0; int first=-1; for(int i=0;i<N;i++) if(r0[i]!=h[i]){bad++; if(first<0)first=i;}
  printf("KERNEL peer read (d1->d0): bad=%d first=%d\n",bad,first);
  if(first>=0) printf("  expect[%d]=%f got=%f\n",first,h[first],r0[first]);

  // sum kernel reading peer
  float *sumd; CK(cudaMalloc(&sumd,4)); CK(cudaMemset(sumd,0,4));
  sum_kernel<<<(N+255)/256,256>>>(d1,sumd,N);
  CK(cudaDeviceSynchronize());
  float sums=0; CK(cudaMemcpy(&sums,sumd,4,cudaMemcpyDeviceToHost));
  double expect=0; for(int i=0;i<N;i++) expect+=h[i];
  printf("SUM kernel peer: got=%.1f expect=%.1f\n",sums,expect);

  // async D2D peer->local on dev0 stream
  cudaStream_t st; cudaStreamCreate(&st);
  CK(cudaMemsetAsync(d0,0,N*4,st));
  CK(cudaMemcpyAsync(d0,d1,N*4,cudaMemcpyDefault,st));
  CK(cudaStreamSynchronize(st));
  CK(cudaMemcpy(r0,d0,N*4,cudaMemcpyDeviceToHost));
  bad=0; for(int i=0;i<N;i++) if(r0[i]!=h[i])bad++;
  printf("async D2D Default peer->local: bad=%d\n",bad);

  // explicit cudaMemcpyPeer
  CK(cudaMemset(d0,0,N*4));
  CK(cudaMemcpyPeer(d0,0,d1,1,N*4));
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(r0,d0,N*4,cudaMemcpyDeviceToHost));
  bad=0; for(int i=0;i<N;i++) if(r0[i]!=h[i])bad++;
  printf("cudaMemcpyPeer explicit: bad=%d\n",bad);

  // async H2D to peer on dev0 stream (the warm path)
  CK(cudaMemcpyAsync(d1,h,N*4,cudaMemcpyHostToDevice,st));
  CK(cudaStreamSynchronize(st));
  CK(cudaMemcpy(rb,d1,N*4,cudaMemcpyDefault));
  bad=0; for(int i=0;i<N;i++) if(rb[i]!=h[i])bad++;
  printf("async H2D->peer (dev0 stream): bad=%d\n",bad);

  // pointer attributes
  cudaPointerAttributes a0,a1;
  cudaPointerGetAttributes(&a0,d0); cudaPointerGetAttributes(&a1,d1);
  printf("attr d0: type=%d device=%d devPointer=%p\n",(int)a0.type,a0.device,(void*)a0.devicePointer);
  printf("attr d1: type=%d device=%d devPointer=%p\n",(int)a1.type,a1.device,(void*)a1.devicePointer);
  return 0;
}
