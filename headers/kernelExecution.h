#ifndef KERNEL_EXECUTION
#define KERNEL_EXECUTION

#include "kernelConfig.h"

typedef struct{
    unsigned int numVertices, numEdges;
    int numEdgesPerVertex, extraEdgesZoneEnd, numEdgesExtra;
    unsigned int seed; 
    size_t preferredWorkGroupSize;
}InitGraphParams;

/* Funzioni per inizializzare il grafo e per ordinare gli archi (per vertice di destinazione o in gruppi di vertici di
destinazione) */
cl_event callInitGrafoLista(const GraphBuffers* const graphBuffers, const InitGraphParams initGraphParams,
                            const OpenClResources openClResources, const cl_mem* const handleDestVertexVerify,
                            const cl_mem* const handleEdgeWeightVerify, const cl_mem* const handleEdgeOffsetVerify,
                            const cl_kernel Kernel, const char* const kernelName, const int lwsIn);
cl_event callInitGrafoLista2(const GraphBuffers* const graphBuffers, const InitGraphParams initGraphParams, 
                             const OpenClResources openClResources, const cl_kernel Kernel, const char* const kernelName,
                             const int lwsIn);
cl_event callInitGrafoMatrice(const InitGraphParams initGraphParams, const OpenClResources openClResources,  
                              const cl_mem* const handleEdgeWeight, const cl_mem* const handleDist, const cl_kernel Kernel,
                              const char* const kernelName, const unsigned int numCols, const int lwsIn);

cl_event callOrderGroupDestVert(const GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                const OpenClResources openClResources, const cl_mem* const handleEdgeOffsetTmp,
                                const cl_mem* const handleDestVertexVerify, const cl_mem* const handleEdgeWeightVerify,
                                const cl_mem* const handleEdgeOffsetVerify, const cl_event* const dependencyEvent,
                                const size_t bytesDestVertexEdgeWeight, const int numGroup);
cl_event callOrderByDestVertex(const GraphBuffers* const graphBuffers, OpenClResources openClResources, const cl_kernel kernel,
                               const char* const kernelName, const size_t preferredWorkGroupSize,
                               const unsigned int numVertices, const int lwsIn);

// Funzioni utilizzate per il calcolo dei cammini minimi tra tutte le coppie di vertici
cl_event callSetFlags(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams,
                      const OpenClResources openClResources, const cl_kernel kernel, const char* const kernelName,
                      const size_t preferredWorkGroupSize, const int lwsIn);
cl_event callInitializeMultipleSource(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams, 
                                      const OpenClResources openClResources, const cl_event** const dependencyEvents,
                                      const cl_kernel kernel, const char* const kernelName,
                                      const size_t preferredWorkGroupSize, const int lwsIn);
cl_event callResetFlagOut(const ResetFlagKernelConfig* const resetConfig, const OpenClResources openClResources,
                          const cl_event* const dependencyEvent);
cl_event callParallelBellmanFord(const BellmanFordKernelConfig* const bellmanConfig, const OpenClResources openClResources, 
                                 const cl_event* const dependencyEvent);
cl_event callFloydWarshall(const FloydWarshallKernelConfig* const kernelConfig, const OpenClResources openClResources,
                           const cl_event* const dependencyEvent);

#endif