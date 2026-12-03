#ifndef OPENCL_UTILS
#define OPENCL_UTILS

#include "ocl_boiler.h"

typedef enum {
    THROUGHPUT_GE,
    THROUGHPUT_ME
} ThroughputUnit;
typedef enum {
    TIMING_SINGLE_EVENT,
    TIMING_EVENT_RANGE
} KernelTimingMode;

typedef struct{
    const void* value;
    size_t bytes;
    const char* varName;
} KernelArg;

typedef struct{
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program, programBandWidthTest;
} OpenClResources;

typedef struct{
    cl_mem* handleSrcVertex;
    cl_mem* handleDestVertex;
    cl_mem* handleEdgeWeight;
    cl_mem* handleDestVertexEdgeWeight;
    cl_mem* handleEdgeOffset;
    cl_mem* handleDist;
    cl_mem* handleFlagIn;
    cl_mem* handleFlagOut;
    cl_mem* handleCounterOpGlobal;
    cl_mem* handleContinue;
} GraphBuffers;

typedef struct{
    cl_ushort *arrayDestVertex, *arrayEdgeWeight;
    cl_ushort2 *arrayDestVertexEdgeWeight;
    cl_uint* arrayEdgeOffset;
} GpuToHostGraphData;

cl_kernel createKernel(cl_program prog, const char* const kernelName);

void createBuffer(cl_mem* const handle, const cl_context ctx, const cl_mem_flags flags, const size_t bytes,
                  const char* const kernelName, const char* const handleName);                  

void* enqueueMapBuffer(const cl_command_queue q, const cl_mem handle, const cl_map_flags mapFlags, const size_t bytes,
                       const cl_event* const dependencyEvent, const char* const kernelName, const char* const handleName,
                       const int printManUnMap);
void enqueueUnmapMemObject(const cl_command_queue q, const cl_mem handle, void* buffer, const char* const kernelName,
                           const char* const handleName, const int printManUnMap);

void getDeviceInfo(const cl_device_id d, const cl_device_info name, const size_t size, void* value,
                   const char* const errorMessage);
void getKernelWorkGroupInfo(const cl_kernel kernel, const cl_device_id d, const cl_kernel_work_group_info name,
                            const size_t size, void* value, const char* const kernelName, const char* const nameGroupInfo); 
cl_ulong getDeviceLocalMem(const cl_device_id device);
cl_uint getDeviceMaxComputeUnits(const cl_device_id device);
size_t getAlignedMatrixBytes(const cl_device_id device, const size_t elementSizeBytes, unsigned int* alignedNumCols,
                             const unsigned int numRows, const unsigned int numCols);

void createKernelArgs(const KernelArg* const srcKernelArgs, KernelArg** destKernelArgs, const char* const varName,
                      const char* const funcName, const size_t bytes);
void setKernelArgs(const cl_kernel kernel, const KernelArg* const args, const int nArgs, const char* const kernelName);
void printKernelPerformance(const ThroughputUnit throughputUnit, const KernelTimingMode kernelTimingMode,
                            const cl_event* const eventStart, const cl_event* const eventEnd, const char* const kernelName,
                            const size_t bytes, const unsigned int numProcessedElements);
void printKernelPerformanceMetrics(const ThroughputUnit throughputUnit, const cl_event* const eventStartBandWidth,
                                   const cl_event* const eventEndBandWidth, const cl_event* const eventStartKernel,
                                   const cl_event* const eventEndKernel, const char* const kernelVersion,
                                   const size_t bytesKernelBandWidth, const size_t bytesKernel, 
                                   const unsigned int numProcessedElements);

#endif