#ifndef CAMMINI_MINIMI
#define CAMMINI_MINIMI

#include "initializeGraph.h"

#define NAME_RESET_FLAG "resetFlagOut"

void enqueueBellmanFordKernels(const BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                               const BellmanFordGraphParams* const bellmanParams, cl_event** const eventsBellmanFord,
                               cl_event* const eventBellmanFord, cl_event* const dependencyEvent, int* const kFlag,
                               const int itera);

void initializeMultipleSource(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams,
                              const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                              cl_event* const eventcallSetFlags, const cl_event* const eventReadFile, cl_event* const eventMulSrc, 
                              const int numElementsSetFlag, const size_t bytesFlag,const  size_t bytesArrayDist);

void parallelBellmanFord(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources);
int parallelBellmanFord2(GraphBuffers* const graphBuffers, const BellmanFordGraphParams* const bellmanParams,
                         const BellmanFordKernelConfig* const kernelConfig, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources, cl_event* const eventBellmanFord,
                         cl_event* const eventResetFlag, int* const kFlag, int* const kernelIteration, const int isPrint);
int parallelBellmanFord3(GraphBuffers* const graphBuffers, const BellmanFordKernelConfig* const kernelConfig,
                         const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                         cl_event* const eventBellmanFord, cl_event* const eventResetFlag, int* const kernelIteration,
                         const int itera);
void parallelBellmanFord2Or3(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                             const OpenClResources openClResources, const int version);

void parallelFloydWarshall(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                           const OpenClResources openClResources);
void parallelFloydWarshall2Or3Or4(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                  const OpenClResources openClResources, const int version);

void freeBellmanFordKernelConfig(BellmanFordKernelConfig* const kernelConfig);
void freeFloydWarshallKernelConfig(FloydWarshallKernelConfig* const kernelConfig);

#endif