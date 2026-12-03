#ifndef VERIFY
#define VERIFY

#include "kernelExecution.h"

void verifyInitLista(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                     const unsigned int* const arrayEdgeOffset, const unsigned int numVertices, const unsigned int numEdges,
                     int numEdgesPerVertex, int extraEdgesZoneEnd);          
void verifyInitLista2(const cl_ushort2* const arrayDestVertexEdgeWeight, const unsigned int* const arrayEdgeOffset, 
                      const unsigned int numVertices, const unsigned int numEdges, const int numEdgesPerVertex,
                      const int extraEdgesZoneEnd);
void verifyInitMatrix(const InitGraphParams initGraphParams, const unsigned int* const mat, const unsigned int numCols);

void checkEdgeWeight(const unsigned short value, const unsigned int edge);
void checkDestVertex(int* const arrayDestVertex, const unsigned short dest, const unsigned int idEdge,
                     const int numEdgesPerVertex, const int resetArray, const unsigned short srcVert,
                     const unsigned int numVertices, const int numEdgesExtra);
int checkDuplicateEdges(int* const arrayDestVertex, const unsigned short srcVert, const unsigned short dest,
                        const int numEdgesPerVertex);
void reset(int* const arrayDestVertex, const int numEdgesPerVertex);

void orderDestVertex(cl_ushort2** const verificationData, cl_ushort2** const arrayDestVertexEdgeWeight,
                     cl_uint** const arrayEdgeOffset, const unsigned int numVertices);
void verifyOrderDestVertex(cl_ushort2** const verificationData, cl_ushort2** const arrayDestVertexEdgeWeight,
                           cl_uint** const arrayEdgeOffset, const unsigned int numVertices);
void verifyGroupedDestVertices(const cl_ushort* const arrayDestVertex, const cl_uint* const arrayEdgeOffset, const int numGroup);

void checkInitializeMultipleSource(const unsigned int* const dist, const char* const kernelName, const unsigned int numVertices,
                                   const unsigned int numCols);

void checkShortestPaths(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                        const unsigned int* const arrayEdgeOffset, const unsigned int* const dist, const unsigned int numVertices,
                        const unsigned int numCols);
void checkBellmanFord(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                      const unsigned int* const arrayEdgeOffset, const unsigned int* const dist, const unsigned int numVertices, 
                      const unsigned int numCols);
void checkFloydWarshall(const unsigned int* const matDist, const unsigned int* const edgeWeight,
                        const unsigned int numVertices, const unsigned int numCols);

void testInitMulSrc(const BellmanFordGraphParams bellmanParams, const CommandLineArgs commandLineArgs,
                    const cl_event* const dependencyEvent, const cl_command_queue q, const cl_mem handleDist,
                    const char* const kernelName, const char* const handleName, const size_t bytesFlag, const size_t bytesArrayDist);
void testBellmanFord(const CommandLineArgs commandLineArgs, const cl_event* const event,  const cl_command_queue q,
                     const cl_mem handleDist, const cl_mem handleEdgeOffset, const cl_mem handleDestVertexEdgeWeight,
                     const cl_mem handleDestVertex, const cl_mem handleEdgeWeight, const char* const kernelName,
                     const unsigned int numColsDist, const int version);
void testFloydWarshall(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                       const OpenClResources openClResources, const cl_event* const event, cl_uint** const arrayEdgeWeight,
                       const char* const kernelName, const unsigned int numColsDist);

#endif