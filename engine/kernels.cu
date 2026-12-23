// Host calls below enqueue work on the caller's capture stream.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
using bf = __nv_bfloat16;
using u32 = uint32_t;
using u8 = uint8_t;
using u64 = unsigned long long;
#define API extern "C" int
#define DONE return int(cudaPeekAtLastError())

__device__ __forceinline__ float warp_sum(float x) {
    for (int d=16; d; d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__global__ void norm_kernel(const bf* x, const bf* w, bf* y) {
    int i = blockIdx.x*896+threadIdx.x;
    float ss = 0, v[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        v[j]=float(x[i+224*j]);
        ss=fmaf(v[j],v[j],ss);
    }
    __shared__ float parts[8];
    ss=warp_sum(ss);
    if(!(threadIdx.x&31)) parts[threadIdx.x/32]=ss;
    __syncthreads();
    int lane=threadIdx.x%32;
    float a=warp_sum(lane<7 ? parts[lane] : 0.f);
    float r=rsqrtf(a*(1.f/896)+1e-6f);
    #pragma unroll
    for(int j=0;j<4;j++) {
        int off=threadIdx.x+j*224;
        y[i+224*j]=bf(v[j]*r*float(w[off]));
    }
}
API bo_norm(cudaStream_t s,int rows,bf* x,bf* w,bf* y) {
    norm_kernel<<<rows,224,0,s>>>(x,w,y); DONE;
}
__global__ void swiglu_kernel(const bf* in,bf* out) {
    int i=blockIdx.x*256+threadIdx.x;
    int src=i+(i/4864)*4864;
    float v=float(in[src]);
    out[i]=bf((v/(1.f+expf(-v)))*float(in[src+4864]));
}
API gate(cudaStream_t s,int rows,bf* x,bf* y) {
    swiglu_kernel<<<rows*19,256,0,s>>>(x,y); DONE;
}
// One warp per head handles the two halves of Qwen's non-interleaved RoPE.
__global__ void rope_kernel(int count,int width,int base,int cap,const bf* src,const bf* bias,
                            const float* trig,bf* q,bf* k,bf* v) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=count*16*32) return;
    int row=idx/512, h=(idx/32)%16, a=idx%32, t=base+row%width;
    int feature=h*64+a, p=row*1152+feature;
    float u=float(bf(float(src[p])+float(bias[feature])));
    float w=float(bf(float(src[p+32])+float(bias[feature+32])));
    float c=trig[t*64+a],z=trig[t*64+a+32];
    int off=((row/width)*cap+t)*128+(h-14)*64+a;
    bf* dst=h<14?q+row*896+feature:k+off;
    dst[0]=bf(u*c-w*z);
    dst[32]=bf(u*z+w*c);
    if(h>=14) {
        v[off]=bf(float(src[p+128])+float(bias[feature+128]));
        v[off+32]=bf(float(src[p+160])+float(bias[feature+160]));
    }
}
API rope(cudaStream_t s,int rows,int width,int base,int cap,bf* x,bf* b,float* trig,bf* q,bf* k,bf* v){
    rope_kernel<<<rows*2,256,0,s>>>(rows,width,base,cap,x,b,trig,q,k,v); DONE;
}

// Stack-specialized Wasm VM. The validator establishes this instruction
// schedule. Dynamic opcode and immediate pairs are lane-specific.
__device__ __forceinline__ u32 apply(u32 x, u32 op, u32 k){
    u32 add=x+k, sub=x-k, mul=x*k, xo=x^k;
    return op<2 ? (op ? sub : add) : (op==2 ? xo : mul);
}
__device__ __forceinline__ u32 mix(u32 x, const u8* code) {
    constexpr int rot[]={5,11,17,7,13,3,19,23};
    #pragma unroll
    for(int j=0;j<8;j++) {
        x=apply(x,code[2*j],code[2*j+1]);
        x=__funnelshift_l(x,x,rot[j]);
    }
    return x;
}
// Lower each validated opcode once per worker. Wrapping IMAD plus XOR
// covers the four operations. Keep the scalar interpreter for witnesses.
struct Program {
    u32 a[8],b[8],c[8];
    __device__ __forceinline__ Program(const u8* code) {
        #pragma unroll
        for(int j=0;j<8;j++){
            u32 op=code[2*j], k=code[2*j+1];
            a[j]=op==3?k:1u;
            b[j]=op==0?k:(op==1?0u-k:0u);
            c[j]=op==2?k:0u;
        }
    }
    __device__ __forceinline__ u32 eval(u32 x) const {
        constexpr int rot[]={5,11,17,7,13,3,19,23};
        #pragma unroll
        for(int j=0;j<8;j++){
            x=(x*a[j]+b[j])^c[j];
            x=__funnelshift_l(x,x,rot[j]);
        }
        return x;
    }
};
__global__ void verify_kernel(const u8* spec,const u8* patch,const int* first,
                              u32 total,u32* partial) {
    int lane=blockIdx.y;
    if(first[lane]>=0) return;
    u32 sum=0, bad=~0u;
    Program expected_fn(spec+lane*16), actual_fn(patch+lane*16);
    #pragma unroll 2
    for(u32 i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=gridDim.x*blockDim.x) {
        u32 expected=expected_fn.eval(i), actual=actual_fn.eval(i);
        sum+=(expected==actual);
        bad=min(bad,expected==actual?~0u:i);
    }
    for(int d=16;d;d>>=1) {
        sum+=__shfl_down_sync(~0u,sum,d);
        bad=min(bad,__shfl_down_sync(~0u,bad,d));
    }
    if(threadIdx.x%32==0) {
        int off=((lane*gridDim.x+blockIdx.x)*8+threadIdx.x/32)*2;
        partial[off]=sum; partial[off+1]=bad;
    }
}
__global__ void reduce_kernel(const u8* spec,const u8* patch,const int* first,
                              int shards,const u32* partial,u32* out) {
    int lane=blockIdx.x;
    if(first[lane]>=0) return;
    u32 sum=0,bad=~0u;
    for(int j=threadIdx.x;j<shards*8;j+=32) {
        int off=(lane*shards*8+j)*2;
        sum+=partial[off];bad=min(bad,partial[off+1]);
    }
    for(int d=16;d;d>>=1) {
        sum+=__shfl_down_sync(~0u,sum,d);
        bad=min(bad,__shfl_down_sync(~0u,bad,d));
    }
    if(threadIdx.x==0) {
        u32* row=out+lane*4;
        row[0]=sum;row[1]=bad;
        row[2]=bad==~0u?0:mix(bad,spec+lane*16);
        row[3]=bad==~0u?0:mix(bad,patch+lane*16);
    }
}
API verify(cudaStream_t s,int n,int bits,int shards,u8* spec,u8* patch,int* first,u32* partial,u32* out){
    verify_kernel<<<dim3(shards,n),256,0,s>>>(spec,patch,first,1u<<bits,partial);
    reduce_kernel<<<n,32,0,s>>>(spec,patch,first,shards,partial,out); DONE;
}

// Support order 0123456789+-^*. One thread per lane. No parallel reduction
// across categories, so ties and the fp32 CDF have a fixed ordering.
__global__ void sample_kernel(int n,int j,float temp,const float* logits,const int* vocab,
    const int* first,const float* draws,int* ids,float* tape,float* logp,u8* code) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n || first[b]>=0) return;
    int lo=j%3==0?10:(j%3==1?1:0),hi=j%3==0?14:10;
    int t=b*24+j;
    float mx=-INFINITY, sum=0;
    for(int i=lo;i<hi;i++) {
        float x=logits[16*b+i];
        tape[14*t+i]=x;
        mx=fmaxf(mx,x);
    }
    for(int i=lo;i<hi;i++) sum+=expf((logits[16*b+i]-mx)/temp);
    float cut=draws[t]*sum,acc=0;
    int pick=hi-1;
    for(int i=lo;i<hi;i++) {
        acc+=expf((logits[16*b+i]-mx)/temp);
        if(cut<acc) {pick=i;break;}
    }
    ids[t]=vocab[pick];
    logp[t]=(logits[16*b+pick]-mx)/temp-logf(sum);
    int off=b*16+(j/3)*2;
    if(j%3==0) code[off]=pick-10;
    else if(j%3==1) code[off+1]=pick*10;
    else code[off+1]+=pick;
}
API sample(cudaStream_t s,int n,int j,float temp,float* logits,int* vocab,int* first,
           float* draws,int* ids,float* tape,float* lp,u8* code){
    sample_kernel<<<(n+127)/128,128,0,s>>>(n,j,temp,logits,vocab,first,draws,ids,tape,lp,code); DONE;
}
// Observation template includes the final action token at position 0.
// Hex positions are populated from actual tool outputs, in big-endian order.
__global__ void feedback_kernel(int n,int turn,int bits,int w,const u32* results,const int* ids,
    const int* dict,const int* pattern,int* first,int* obs,float* rewards,int* active) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n || first[b]>=0) return;
    active[b]=1;
    auto r=results+4*b;
    bool ok=r[0]==(1u<<bits);
    rewards[2*b]=ok; rewards[2*b+1]=float(r[0])/float(1u<<bits);
    if(ok) {first[b]=turn;return;}
    for(int j=0;j<w;j++) {
        int v=pattern[j];
        if(j==0) v=ids[b*24+23];
        else if(v<0) {
            int idx=-1-v;
            v=dict[(r[1+idx/8]>>(28-4*(idx%8)))&15];
        }
        obs[b*w+j]=v;
    }
}
API feedback(cudaStream_t s,int n,int turn,int bits,int w,u32* res,int* ids,int* dict,
             int* pattern,int* first,int* obs,float* rewards,int* active){
    feedback_kernel<<<(n+127)/128,128,0,s>>>(n,turn,bits,w,res,ids,dict,pattern,first,obs,rewards,active); DONE;
}

__global__ void stamp_kernel(volatile u64* page,int step,int n,const int* first,const int* active){
    if(threadIdx.x || blockIdx.x) return;
    u64 time;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
    int passed=0,failed=0;
    for(int i=0;i<n;i++){passed+=first[i]>=0;failed+=step>0&&active[i]&&first[i]<0;}
    page[3*step+1]=time;page[3*step+2]=passed;page[3*step+3]=failed;
    __threadfence_system();
    page[0]=step+1;
}
API stamp(cudaStream_t s,u64* page,int step,int n,int* first,int* active){
    stamp_kernel<<<1,1,0,s>>>(page,step,n,first,active);DONE;
}
API map_page(void* host,void** device){
    auto err=cudaHostRegister(host,4096,cudaHostRegisterMapped);
    return err==cudaSuccess ? cudaHostGetDevicePointer(device,host,0) : err;
}
API graph_stats(cudaGraph_t graph,size_t* counts){
    size_t n=0; auto err=cudaGraphGetNodes(graph,nullptr,&n);
    if(err!=cudaSuccess)return err;
    auto list=new cudaGraphNode_t[n];
    err=cudaGraphGetNodes(graph,list,&n);
    if(err==cudaSuccess)for(size_t i=0;i<n;i++){
        cudaGraphNodeType t;
        err=cudaGraphNodeGetType(list[i],&t);if(err!=cudaSuccess)break;
        counts[0]++;
        if(t==cudaGraphNodeTypeKernel)counts[1]++;
        else if(t==cudaGraphNodeTypeMemset)counts[2]++;
        else counts[3]++;
    }
    delete[] list;return err;
}

// Replay just the first real failure, checking each candidate instruction on the
// corresponding reference state to isolate independent local faults. Test on input
// 0 (or 1 if already probed). The test never changes sampler support.
__global__ void debug_kernel(int n,int w,const u8* spec,const u8* patch,const u32* results,
    const int* first,const int* current,const int* dictionary,u32* visited,u32* trace,int* next){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n || first[b]>=0) return;
    constexpr int rot[]={5,11,17,7,13,3,19,23};
    const u8 *a=spec+16*b, *p=patch+16*b;
    u32 x=results[4*b+1];
    for(int j=0;j<8*w;j++) next[b*8*w+j]=current[b*8*w+j];
    for(int j=0;j<8;j++,a+=2,p+=2){
        u32 want=apply(x,a[0],a[1]),got=apply(x,p[0],p[1]);
        if(want!=got){
            int test=(visited[b]>>j)&1;
            visited[b]|=1u<<j;
            u32 y=apply(test,a[0],a[1]),z=apply(test,p[0],p[1]);
            u32* row=trace+(b*8+j)*7;
            row[0]=j+1;row[1]=x;row[2]=want;row[3]=got;
            row[4]=test;row[5]=y;row[6]=z;
            // Unit outputs in [-99,100], including signed i32 subtraction.
            int idx=((a[0]*2+test)*200+int(y)+99)*w;
            for(int k=0;k<w;k++) next[(b*8+j)*w+k]=dictionary[idx+k];
        }
        x=__funnelshift_l(want,want,rot[j]);
    }
}
API diagnose(cudaStream_t s,int n,int w,u8* spec,u8* patch,u32* results,int* first,
             int* current,int* dict,u32* visited,u32* trace,int* next){
    debug_kernel<<<(n+127)/128,128,0,s>>>(n,w,spec,patch,results,first,current,dict,visited,trace,next);
    DONE;
}
