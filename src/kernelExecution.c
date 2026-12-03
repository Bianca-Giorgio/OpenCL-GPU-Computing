#include <math.h>

#include "../headers/kernelExecution.h"

// Accoda il kernel initGrafoLista
cl_event callInitGrafoLista(const GraphBuffers* const graphBuffers, const InitGraphParams initGraphParams,
                            const OpenClResources openClResources, const cl_mem* const handleDestVertexVerify,
                            const cl_mem* const handleEdgeWeightVerify, const cl_mem* const handleEdgeOffsetVerify,
                            const cl_kernel Kernel, const char* const kernelName, const int lwsIn){
    
    const unsigned int numVertices      = initGraphParams.numVertices;
    const unsigned int numEdges         = initGraphParams.numEdges;
    unsigned int numLws                 = numEdges;
    const size_t preferredWorkGroupSize = initGraphParams.preferredWorkGroupSize;

    if(numEdges < numVertices) numLws = numVertices;

    const size_t lws[] = {round_mul_up(lwsIn, preferredWorkGroupSize)};
    const size_t gws[] = {round_mul_up(numLws, lws[0])};

    cl_int err;
    cl_event eventInitGraph;
        
    KernelArg args[] = {
        {handleDestVertexVerify,             sizeof(cl_mem),  "handleDestVertex"   },
        {handleEdgeWeightVerify,             sizeof(cl_mem),  "handleEdgeWeight"   },
        {handleEdgeOffsetVerify,             sizeof(cl_mem),  "handleEdgeOffset"   },
        {graphBuffers->handleEdgeOffset,     sizeof(cl_mem),  "handleEdgeOffsetOut"},
        {&numVertices,                       sizeof(cl_uint), "numVertices"        },
        {&numEdges,                          sizeof(cl_uint), "numEdges"           },
        {&initGraphParams.seed,              sizeof(cl_uint), "seed"               },
        {&initGraphParams.numEdgesPerVertex, sizeof(cl_int),  "numEdgesPerVertex"  },
        {&initGraphParams.extraEdgesZoneEnd, sizeof(cl_int),  "extraEdgesZoneEnd"  },
        {&initGraphParams.numEdgesExtra,     sizeof(cl_int),  "numEdgesExtra"      }
    };
    
    setKernelArgs(Kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    err = clEnqueueNDRangeKernel(openClResources.queue, Kernel, 1, NULL, gws, NULL, 0, NULL, &eventInitGraph);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return eventInitGraph;
}
// Accoda il kernel initGrafoLista2
cl_event callInitGrafoLista2(const GraphBuffers* const graphBuffers, const InitGraphParams initGraphParams, 
                             const OpenClResources openClResources, const cl_kernel Kernel, const char* const kernelName,
                             const int lwsIn){
                                
    const unsigned int numVertices      = initGraphParams.numVertices;
    const unsigned int numEdges         = initGraphParams.numEdges;
    unsigned int numLws                 = numEdges;
    const size_t preferredWorkGroupSize = initGraphParams.preferredWorkGroupSize;

    if(numEdges < numVertices) numLws = numVertices;

    const size_t lws[] = {round_mul_up(lwsIn, preferredWorkGroupSize)};
    const size_t gws[] = {round_mul_up(numLws, lws[0])};
    
    cl_int err;
    cl_event eventInitGraph;
        
    KernelArg args[] = {
        {graphBuffers->handleDestVertexEdgeWeight, sizeof(cl_mem),  "handleDestVertexEdgeWeight"},
        {graphBuffers->handleEdgeOffset,           sizeof(cl_mem),  "handleEdgeOffset"          },
        {&numVertices,                             sizeof(cl_uint), "numVertices"               },
        {&numEdges,                                sizeof(cl_uint), "numEdges"                  },
        {&initGraphParams.seed,                    sizeof(cl_uint), "seed"                      },
        {&initGraphParams.numEdgesPerVertex,       sizeof(cl_int),  "numEdgesPerVertex"         },
        {&initGraphParams.extraEdgesZoneEnd,       sizeof(cl_int),  "extraEdgesZoneEnd"         },
        {&initGraphParams.numEdgesExtra,           sizeof(cl_int),  "numEdgesExtra"             }
    };
    
    setKernelArgs(Kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    err = clEnqueueNDRangeKernel(openClResources.queue, Kernel, 1, NULL, gws, NULL, 0, NULL, &eventInitGraph);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return eventInitGraph;
}
// Accoda il kernel initGrafoMatrice
cl_event callInitGrafoMatrice(const InitGraphParams initGraphParams, const OpenClResources openClResources,  
                              const cl_mem* const handleEdgeWeight, const cl_mem* const handleDist, const cl_kernel Kernel,
                              const char* const kernelName, const unsigned int numCols, const int lwsIn){
    
    const unsigned int numVertices      = initGraphParams.numVertices;    
    const size_t preferredWorkGroupSize = initGraphParams.preferredWorkGroupSize;
    const size_t lws[]                  = {round_mul_up(lwsIn, preferredWorkGroupSize) , 1};
    const size_t gws[]                  = {round_mul_up(numVertices, lws[0]), round_mul_up(numVertices, lws[0])};

    cl_event eventInitGraph;
    cl_int err;

    KernelArg args[] = {
        {handleEdgeWeight,                   sizeof(cl_mem),  "handleEdgeWeight" },
        {handleDist,                         sizeof(cl_mem),  "handleDist"       },
        {&numVertices,                       sizeof(cl_uint), "numVertices"      },
        {&numCols,                           sizeof(cl_uint), "numCols"          },
        {&initGraphParams.seed,              sizeof(cl_uint), "seed"             },
        {&initGraphParams.numEdgesPerVertex, sizeof(cl_int),  "numEdgesPerVertex"},
        {&initGraphParams.numEdgesExtra,     sizeof(cl_int),  "numEdgesExtra"    }
    };

    setKernelArgs(Kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    err = clEnqueueNDRangeKernel(openClResources.queue, Kernel, 2, NULL, gws, lws, 0, NULL, &eventInitGraph);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return eventInitGraph;
}

// Accoda il kernel orderGroupDestVert
cl_event callOrderGroupDestVert(const GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                const OpenClResources openClResources, const cl_mem* const handleEdgeOffsetTmp,
                                const cl_mem* const handleDestVertexVerify, const cl_mem* const handleEdgeWeightVerify,
                                const cl_mem* const handleEdgeOffsetVerify, const cl_event* const dependencyEvent,
                                const size_t bytesDestVertexEdgeWeight, const int numGroup){
    
    const char kernelName[] = "orderGroupDestVert";
    size_t maxLocalWorkSize;

    getDeviceInfo(openClResources.device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &maxLocalWorkSize, 
                  "Errore clGetDeviceInfo CL_DEVICE_MAX_WORK_GROUP_SIZE\n");
    
    const size_t lws[] = {maxLocalWorkSize};
    const size_t gws[] = {lws[0]};

    cl_event eventKernel;
    cl_kernel kernel = createKernel(openClResources.program, kernelName);
    
    cl_ulong localMem             = getDeviceLocalMem(openClResources.device);
    size_t bytesOffsetLocal       = sizeof(cl_uint) * numGroup;
    size_t bytesOffsetVerifyLocal = sizeof(cl_uint) * commandLineArgs.numVertices;

    int numLocalEdgeOffset       = numGroup;
    int numLocalEdgeOffsetVerify = commandLineArgs.numVertices;

    if(bytesOffsetLocal >= localMem){
        numLocalEdgeOffset       = (localMem / sizeof(cl_uint)) - 1;
        bytesOffsetLocal         = numLocalEdgeOffset * sizeof(cl_uint);
        numLocalEdgeOffsetVerify = 1;
        bytesOffsetVerifyLocal   = sizeof(cl_uint);
    }
    else if(bytesOffsetLocal + bytesOffsetVerifyLocal > localMem){
        numLocalEdgeOffsetVerify = (localMem - bytesOffsetLocal) / sizeof(cl_uint);
        bytesOffsetVerifyLocal   = numLocalEdgeOffsetVerify * sizeof(cl_uint);
    }

    KernelArg args[] = {
        {handleDestVertexVerify,         sizeof(cl_mem),         "handleDestVertexVerify"         },
        {handleEdgeWeightVerify,         sizeof(cl_mem),         "handleEdgeWeightVerify"         },
        {handleEdgeOffsetVerify,         sizeof(cl_mem),         "handleEdgeOffsetVerify"         },
        {graphBuffers->handleSrcVertex,  sizeof(cl_mem),         "handleSrcVertex"                },
        {graphBuffers->handleDestVertex, sizeof(cl_mem),         "handleDestVertex"               },
        {graphBuffers->handleEdgeWeight, sizeof(cl_mem),         "handleEdgeWeight"               },
        {graphBuffers->handleEdgeOffset, sizeof(cl_mem),         "handleEdgeOffset"               },
        {handleEdgeOffsetTmp,            sizeof(cl_mem),         "handleEdgeOffsetTmp"            },
        {NULL,                           bytesOffsetLocal,       "local memory edge offset"       },
        {NULL,                           bytesOffsetVerifyLocal, "local memory edge offset verify"},
        {&commandLineArgs.numVertices,   sizeof(cl_uint),        "numVertices"                    },
        {&commandLineArgs.numEdges,      sizeof(cl_uint),        "numEdges"                       },
        {&numLocalEdgeOffset,            sizeof(cl_int),         "numLocalEdgeOffset"             },
        {&numLocalEdgeOffsetVerify,      sizeof(cl_int),         "numLocalEdgeOffsetVerify"       },
        {&numGroup,                      sizeof(cl_int),         "numGroup"                       }
    };
    
    int numEventsWaitList = 1; 
    if(dependencyEvent == NULL) numEventsWaitList = 0;
    setKernelArgs(kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    cl_int err = clEnqueueNDRangeKernel(openClResources.queue, kernel, 1, NULL, gws, lws, numEventsWaitList, dependencyEvent, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    const size_t bytes = bytesDestVertexEdgeWeight * 5 + (commandLineArgs.numVertices + numGroup) * sizeof(cl_uint);
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, &eventKernel, kernelName, bytes,
                           commandLineArgs.numEdges * 3);
    return eventKernel;
}

cl_event callOrderByDestVertex(const GraphBuffers* const graphBuffers, OpenClResources openClResources, const cl_kernel kernel,
                               const char* const kernelName, const size_t preferredWorkGroupSize,
                               const unsigned int numVertices, const int lwsIn){
    cl_event event;
    const size_t lws[]      = {preferredWorkGroupSize, lwsIn};
    const size_t gws[]      = {lws[0] * numVertices, lws[1]};
    const int numIterations = (int)ceil(log2((double) lws[0]));

    KernelArg arg[] = {
        {graphBuffers->handleDestVertexEdgeWeight, sizeof(cl_mem),                       "handleDestVertexEdgeWeight"},
        {graphBuffers->handleEdgeOffset,           sizeof(cl_mem),                       "handleEdgeOffset"          },
        {NULL,                                     sizeof(cl_ushort2) * lws[0] * lws[0], "localDestVertexPeso"       },
        {NULL,                                     sizeof(cl_uint),                      "inc"                       },
        {&numIterations,                           sizeof(cl_int),                       "numIterations"             }
    };

    setKernelArgs(kernel, arg, sizeof(arg) / sizeof(arg[0]), kernelName);

    cl_int err = clEnqueueNDRangeKernel(openClResources.queue, kernel, 2, NULL, gws, lws, 0, NULL, &event);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return event;
}


// Accoda il kernel setFlags nella command queue
cl_event callSetFlags(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams,
                      const OpenClResources openClResources, const cl_kernel kernel, const char* const kernelName,
                      const size_t preferredWorkGroupSize, const int lwsIn){
    
    const unsigned int numVertices = bellmanParams.numVertices;
    int localWorkSize              = round_mul_up(lwsIn, preferredWorkGroupSize);

    if(localWorkSize > numVertices) localWorkSize = round_mul_up(numVertices, preferredWorkGroupSize);
    
    const size_t lws[] = {localWorkSize};
    const size_t gws[] = {bellmanParams.numFlagsRows * lws[0]};

    cl_int err;
    cl_event eventKernel;
    
    KernelArg args[] = {
        {graphBuffers->handleFlagIn,              sizeof(cl_mem),  "handleFlagIn"            },
        {graphBuffers->handleFlagOut,             sizeof(cl_mem),  "handleFlagOut"           },
        {&bellmanParams.numFlagElementsPerRowMul, sizeof(cl_uint), "numFlagElementsPerRowMul"},
        {&numVertices,                            sizeof(cl_uint), "numVertices"             }
    };
    
    setKernelArgs(kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    err = clEnqueueNDRangeKernel(openClResources.queue, kernel, 1, NULL, gws, lws, 0, NULL, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return eventKernel;
}
// Accoda il kernel INITIALIZE_MULTIPLE_SOURCE nella command queue
cl_event callInitializeMultipleSource(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams, 
                                      const OpenClResources openClResources, const cl_event** const dependencyEvents,
                                      const cl_kernel kernel, const char* const kernelName,
                                      const size_t preferredWorkGroupSize, const int lwsIn){
    
    cl_event dep[2]       = {*(dependencyEvents[0]), *(dependencyEvents[1])};
    int numEventsWaitList = 2;
    if(*(dependencyEvents[1]) == NULL) numEventsWaitList = 1;

    const unsigned int numVertices = bellmanParams.numVertices;
    size_t localWorkSize           = round_mul_up(lwsIn, preferredWorkGroupSize);

    if(localWorkSize > numVertices) localWorkSize = round_mul_up(numVertices, preferredWorkGroupSize);

    const size_t lws[] = {localWorkSize};
    const size_t gws[] = {bellmanParams.numFlagsRows * lws[0]};
    
    cl_int err;
    cl_event eventKernel;
    
    KernelArg args[] = {
        {graphBuffers->handleDist,                sizeof(cl_mem),  "handleDist"              },
        {graphBuffers->handleFlagIn,              sizeof(cl_mem),  "handleFlagIn"            },
        {&numVertices,                            sizeof(cl_uint), "numVertices"             },
        {&bellmanParams.numColsDist,              sizeof(cl_uint), "numColsDist"             },
        {&bellmanParams.numFlagElementsPerRowMul, sizeof(cl_uint), "numFlagElementsPerRowMul"}
    };
    
    setKernelArgs(kernel, args, sizeof(args) / sizeof(args[0]), kernelName);

    err = clEnqueueNDRangeKernel(openClResources.queue, kernel, 1, NULL, gws, lws, numEventsWaitList, dep, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelName);

    return eventKernel;
}
// Accoda il kernel resetFlagOut1 o 3 nella command queue
cl_event callResetFlagOut(const ResetFlagKernelConfig* const resetConfig, const OpenClResources openClResources,
                          const cl_event* const dependencyEvent){

    cl_event eventKernel;

    setKernelArgs(resetConfig->kernel, resetConfig->args, resetConfig->numArguments, resetConfig->kernelName);
    cl_int err = clEnqueueNDRangeKernel(openClResources.queue, resetConfig->kernel, 2, NULL, resetConfig->gws,
                                        resetConfig->lws, 1, dependencyEvent, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", resetConfig->kernelName);

    return eventKernel;
}
// Accoda il kernel bellmanFordGPU1 o 2 o 4 nella command queue
cl_event callParallelBellmanFord(const BellmanFordKernelConfig* const bellmanConfig, const OpenClResources openClResources, 
                                 const cl_event* const dependencyEvent){

    cl_int err;
    cl_event eventKernel;
    
    setKernelArgs(*bellmanConfig->kernelExecute, bellmanConfig->args, bellmanConfig->numArguments, bellmanConfig->kernelName);
    err = clEnqueueNDRangeKernel(openClResources.queue, *bellmanConfig->kernelExecute, 1, NULL, &bellmanConfig->gws,
                                 &bellmanConfig->lws, 1, dependencyEvent, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", bellmanConfig->kernelName);

    return eventKernel;
}
// Accoda una delle versioni del kernel floydWarshall nella command queue
cl_event callFloydWarshall(const FloydWarshallKernelConfig* const kernelConfig, const OpenClResources openClResources,
                           const cl_event* const dependencyEvent){

    cl_event eventKernel;
    cl_int err;
    int numEventsWaitList = 1;

    if(dependencyEvent == NULL) numEventsWaitList = 0;
    
    setKernelArgs(*kernelConfig->kernelExecute, kernelConfig->args, kernelConfig->numArguments, kernelConfig->kernelName);
    
    err = clEnqueueNDRangeKernel(openClResources.queue, *kernelConfig->kernelExecute, 2, NULL, kernelConfig->gws,
                                 kernelConfig->lws, numEventsWaitList, dependencyEvent, &eventKernel);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s", kernelConfig->kernelName);

    return eventKernel;
}