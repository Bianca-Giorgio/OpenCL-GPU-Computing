#ifndef KERNEL_ARGS
#define KERNEL_ARGS

#include "camminiMinimi.h"

void createKernelArgResetFlag(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams* const graphParams,
                              ResetFlagKernelConfig* const kernelConfig, const int lwsIn);
void createKernelArgBellmanFord(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                int* const numFlagElementsPerRowLocal, const int* const numGroup,
                                const int* const kernelIteration, const int lwsIn);
void createKernelArgBellmanFord2(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                 BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                 int* const kFlag, int* const kernelIteration, const int lwsIn);
void createKernelArgBellmanFord3(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                 BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                 int* const kernelIteration, const int lwsIn);

void createKernelArgFloydWarshall1(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                   const FloydWarshallGraphParams* const graphParams);
void createKernelArgFloydWarshall2(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                   const FloydWarshallGraphParams* const graphParams);
void createKernelArgFloydWarshall3Or4(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                      const FloydWarshallGraphParams* const graphParams);
    
#endif