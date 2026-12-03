#ifndef KERNEL_CONFIG
#define KERNEL_CONFIG

#include "openclUtils.h"
#include "commandLineArgs.h"

#define FLOYD_WARSHALL_BLOCK_SIZE 32

typedef struct{
    unsigned int numVertices, numEdges, numColsDist, numFlagElementsPerRowMul, numColsCounterOpGlobal;
    int numFlagsRows;
    size_t prefWorkGroupSizeBellmanFord, prefWorkGroupSizeResetFlag;
}BellmanFordGraphParams;

typedef struct{
    unsigned int numVertices, numColsDist, numColsCounterOpGlobal;
    int k, shiftAmount, blockSize, numGroup;
    size_t preferredWorkGroupSize;
}FloydWarshallGraphParams;

typedef struct {
    KernelArg *args;
    cl_kernel kernel;
    char* kernelName;
    int numArguments;
    size_t lws[2], gws[2];
}ResetFlagKernelConfig;

typedef struct {
    KernelArg *args;
    ResetFlagKernelConfig resetFlag;
    cl_kernel kernel, kernelBandWidth;
    cl_kernel* kernelExecute;
    char* kernelName;
    int numArguments;
    size_t lws, gws;
}BellmanFordKernelConfig;

typedef enum{
    FLOYD_WARSHALL_PHASE_1 = 0,
    FLOYD_WARSHALL_PHASE_2 = 1,
    FLOYD_WARSHALL_PHASE_4 = 2,
    FLOYD_WARSHALL_NO_PHASE = 3
}FloydWarshallPhase;

typedef struct {
    KernelArg *args;
    FloydWarshallPhase phase;
    cl_kernel kernel, kernelBandWidth;
    cl_kernel* kernelExecute;
    char* kernelName;
    int numArguments;
    size_t lws[2], gws[2];
}FloydWarshallKernelConfig;

void createBufferBellmanFord(GraphBuffers* const graphBuffers, const cl_context ctx, const char* const kernelName,
                             size_t bytesArrayDist, size_t bytesFlag);
void setBellmanFordKernelName(BellmanFordKernelConfig* const kernelConfig, const int version);
void configureBellmanFordWorkSizes(BellmanFordKernelConfig* const kernelConfig, BellmanFordGraphParams* const graphParams,
                                   GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                   const OpenClResources openClResources, const int version);
void setBellmanFordGraphParams(BellmanFordGraphParams* const graphParams, const CommandLineArgs commandLineArgs);

void setFloydWarshallKernelNames(FloydWarshallKernelConfig* const kernelConfig, const int version);
void configureFloydWarshallWorkSizes(FloydWarshallKernelConfig* const kernelConfig, FloydWarshallGraphParams* const graphParams,
                                     GraphBuffers* const graphBuffers, const CommandLineArgs* const commandLineArgs,
                                     const OpenClResources openClResources, const int version);
void setFloydWarshallGraphParams(FloydWarshallGraphParams* const graphParams, const CommandLineArgs* const commandLineArgs);

void setRunBellmanFord(BellmanFordKernelConfig* const kernelConfig, cl_event** const eventBellman, cl_event** const eventReset,
                       cl_event* const eventBellmanFord, cl_event* const eventResetFlag, int* const kernelIteration);
void setRunFloydWarshall(FloydWarshallKernelConfig* const kernelConfig, const FloydWarshallGraphParams* const graphParams,
                         GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources, cl_event** const event, cl_event* const eventBandWidth,
                         cl_event* const eventFloydWarshall, cl_uint* arrayEdgeWeight);

unsigned long long sumGlobalOpCounters(const cl_mem* const handleCounterOpGlobal, const cl_event* const eventBandWidth,
                                       const cl_command_queue q, const char* const kernelName, const unsigned int numRows,
                                       const unsigned int numMulCols, const unsigned int numCol, const int printMapUnMap);

#endif