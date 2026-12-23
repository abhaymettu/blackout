import subprocess as sp, sys, pathlib, os


def command(*args):
    p = sp.run(args, text=True, stdout=sp.PIPE, stderr=sp.STDOUT)
    print(p.stdout[-2600:], flush=True)
    p.check_returncode()


command(
    "nvidia-smi",
    "--query-gpu=name,memory.total,driver_version,compute_cap,power.limit",
    "--format=csv",
)
command("nvcc", "--version")
print("CPU", os.cpu_count(), sys.version, flush=True)
import torch

print(
    torch.__version__,
    torch.version.cuda,
    torch.cuda.get_device_properties(0),
    flush=True,
)
print(torch.ops.aten._flash_attention_forward.default._schema)
print(
    "graph APIs",
    [k for k in dir(torch.cuda.CUDAGraph) if "graph" in k or "capture" in k],
)
import importlib.metadata as md

for lib in (
    "transformers",
    "safetensors",
    "tokenizers",
    "huggingface_hub",
    "flash_attn",
    "nvidia-cuda-cupti",
):
    try:
        print(lib, md.version(lib))
    except md.PackageNotFoundError:
        print(lib, "absent")
p = pathlib.Path("/tmp/blackout_probe.cu")
p.write_text(r"""
#include <cstdio>
#include <cuda_runtime.h>
#define RUN(call) do { cudaError_t e=(call); if(e){printf("%s: %s\n",#call,cudaGetErrorString(e)); return 1;} } while(0)
__global__ void step(cudaGraphConditionalHandle h, int* p){cudaGraphSetConditional(h,++*p<3);}
__global__ void bump(int* p){++*p;}
int main(){
 int *p,x=0,r,d; cudaDeviceProp prop;
 RUN(cudaGetDeviceProperties(&prop,0)); RUN(cudaRuntimeGetVersion(&r)); RUN(cudaDriverGetVersion(&d));
 printf("runtime=%d driver=%d SM=%d bus=%d\n",r,d,prop.multiProcessorCount,prop.memoryBusWidth);
 RUN(cudaMalloc(&p,sizeof(int)));RUN(cudaMemset(p,0,4));cudaStream_t s;RUN(cudaStreamCreate(&s));
 cudaGraph_t g;cudaGraphExec_t exec;
 RUN(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
 for(int i=0;i<4;i++)bump<<<1,1,0,s>>>(p);
 RUN(cudaStreamEndCapture(s,&g));RUN(cudaGraphInstantiate(&exec,g,0));RUN(cudaGraphLaunch(exec,s));RUN(cudaStreamSynchronize(s));
 RUN(cudaMemcpy(&x,p,4,cudaMemcpyDeviceToHost));printf("fixed=%d\n",x);if(x!=4)return 2;
 RUN(cudaGraphExecDestroy(exec));RUN(cudaGraphDestroy(g));RUN(cudaMemset(p,0,4));
 RUN(cudaGraphCreate(&g,0));cudaGraphConditionalHandle h;RUN(cudaGraphConditionalHandleCreate(&h,g,1,cudaGraphCondAssignDefault));
 cudaGraphNodeParams n={};n.type=cudaGraphNodeTypeConditional;n.conditional.handle=h;n.conditional.type=cudaGraphCondTypeWhile;n.conditional.size=1;
 cudaGraphNode_t node;RUN(cudaGraphAddNode(&node,g,nullptr,nullptr,0,&n));cudaGraph_t b=n.conditional.phGraph_out[0];
 cudaKernelNodeParams k={};void* args[]={&h,&p};k.func=(void*)step;k.gridDim=k.blockDim=dim3(1);k.kernelParams=args;
 RUN(cudaGraphAddKernelNode(&node,b,nullptr,0,&k));RUN(cudaGraphInstantiate(&exec,g,0));RUN(cudaGraphLaunch(exec,s));RUN(cudaStreamSynchronize(s));
 RUN(cudaMemcpy(&x,p,4,cudaMemcpyDeviceToHost));printf("while=%d\n",x);return x!=3;
}""")
command("nvcc", "-arch=native", str(p), "-o", "/tmp/bo_probe")
command("/tmp/bo_probe")
