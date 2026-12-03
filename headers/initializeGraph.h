#ifndef INITIALIZE_GRAPH
#define INITIALIZE_GRAPH

#include "kernelExecution.h"

cl_event initGrafoLista(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                        const CommandLineArgs commandLineArgs, const OpenClResources openClResources, 
                        cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                        cl_mem* const handleEdgeOffsetVerify);
cl_event readFileInitGrafo(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData,
                           const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                           cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                           cl_mem* const handleEdgeOffsetVerify);

void initGrafoLista2(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                     const CommandLineArgs commandLineArgs, const OpenClResources openClResources);
cl_event readFileInitGrafo2(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                            const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                            size_t* const bytesRWOrderDestVertex);

void initGrafoMatrice(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                      const OpenClResources openClResources, cl_uint** const arrayEdgeWeight, unsigned int* const numColsDist);
void readFileInitGrafoMat(const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                          cl_mem* const handleDist, cl_uint** const arrayEdgeWeight, unsigned int* const numColsDist);

void createBufferGrafoLista(GraphBuffers* const graphBuffers, cl_mem* const handleEdgeOffsetTmp,
                            cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                            cl_mem* const handleEdgeOffsetVerify, const cl_context ctx, const size_t bytesDestVertexEdgeWeight,
                            const size_t bytesOffset, const size_t bytesOffsetVerify);
void initializeGraphParams(InitGraphParams* const initGraphParams, const unsigned int numVertices, const unsigned int numEdges,
                           const size_t preferredWorkGroupSize);
#endif