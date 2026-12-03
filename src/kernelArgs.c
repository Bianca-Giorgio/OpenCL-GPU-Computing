#include "../headers/kernelArgs.h"

void createKernelArgResetFlag(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams* const graphParams,
                              ResetFlagKernelConfig* const kernelConfig, const int lwsIn){

    const unsigned int* const numVertices = &graphParams->numVertices;
    const int* numFlagsRows               = &graphParams->numFlagsRows;
    int localWorkSize                     = round_mul_up(lwsIn, graphParams->prefWorkGroupSizeResetFlag);

    if(localWorkSize > *numVertices) localWorkSize = round_mul_up(*numVertices, graphParams->prefWorkGroupSizeResetFlag);
    
    kernelConfig->lws[0] = localWorkSize;
    kernelConfig->lws[1] = 1;
    kernelConfig->gws[0] = kernelConfig->lws[0];
    kernelConfig->gws[1] = *numFlagsRows;

    size_t bytes = 0;
    const KernelArg* tmp;
    if(*graphBuffers->handleContinue){
        KernelArg args[] = {
            {graphBuffers->handleFlagIn,             sizeof(cl_mem),  "handleFlagIn"            },
            {graphBuffers->handleFlagOut,            sizeof(cl_mem),  "handleFlagOut"           },
            {graphBuffers->handleContinue,           sizeof(cl_mem),  "handleContinue"          },
            {numVertices,                            sizeof(cl_uint), "numVertices"             },
            {&graphParams->numFlagElementsPerRowMul, sizeof(cl_uint), "numFlagElementsPerRowMul"},
            {numFlagsRows,                           sizeof(cl_int),  "numFlagsRows"            }
        };
        bytes = sizeof(args);
        tmp = args;
    }
    else{
        KernelArg args[] = {
            {graphBuffers->handleFlagOut,            sizeof(cl_mem),  "handleFlagOut"           },
            {numVertices,                            sizeof(cl_uint), "numVertices"             },
            {&graphParams->numFlagElementsPerRowMul, sizeof(cl_uint), "numFlagElementsPerRowMul"},
            {numFlagsRows,                           sizeof(cl_int),  "numFlagsRows"            }
        };
        bytes = sizeof(args);
        tmp = args;
    }

    kernelConfig->numArguments = bytes / sizeof(tmp[0]);
    createKernelArgs(tmp, &kernelConfig->args, "kernelArg", "createKernelArgResetFlag", bytes);
}
void createKernelArgBellmanFord(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                int* const numFlagElementsPerRowLocal, const int* const numGroup,
                                const int* const kernelIteration, const int lwsIn){
    
    const unsigned int* const numVertices = &graphParams->numVertices;
    const size_t bytesLocalArrayDist      = sizeof(cl_uint) * 32 * 32;
    const size_t bytesEdgeRange           = sizeof(cl_uint) * 2;
    size_t preferredWorkGroupSize         = graphParams->prefWorkGroupSizeBellmanFord;

    cl_ulong localMem    = getDeviceLocalMem(openClResources.device);
    cl_uint computeUnits = getDeviceMaxComputeUnits(openClResources.device);

    const int workPerComputeUnit = *numGroup / computeUnits;
    int minResidentWorkGroups    = workPerComputeUnit;
    if(workPerComputeUnit > 5) minResidentWorkGroups = 5;

    *numFlagElementsPerRowLocal = 256;
    if(*numFlagElementsPerRowLocal > *numVertices) *numFlagElementsPerRowLocal = *numVertices;    

    int numFlagElementsPerRowLocalCandidate    = *numFlagElementsPerRowLocal;
    int tmpNumFlagElementsPerRowLocalCandidate = 0;
    int lastResidentWorkGroups                 = 0;

    while(1){
        const size_t bytesLocalMem = sizeof(cl_uint) * numFlagElementsPerRowLocalCandidate;
        const size_t numResidentWorkGroups  = localMem / (bytesLocalArrayDist + bytesEdgeRange + sizeof(cl_uint) + bytesLocalMem);
        if(lastResidentWorkGroups != numResidentWorkGroups){
            lastResidentWorkGroups = numResidentWorkGroups;
            tmpNumFlagElementsPerRowLocalCandidate = numFlagElementsPerRowLocalCandidate;
        }
        if(numResidentWorkGroups >= minResidentWorkGroups) break;
        if(numFlagElementsPerRowLocalCandidate - preferredWorkGroupSize > 0) numFlagElementsPerRowLocalCandidate -= preferredWorkGroupSize;
        else break;
    } 

    *numFlagElementsPerRowLocal = tmpNumFlagElementsPerRowLocalCandidate;
    const size_t bytesFlagLocal = sizeof(cl_uint) * (*numFlagElementsPerRowLocal);
    printf("Numero di flag salvati in local memory: %d\n", *numFlagElementsPerRowLocal);

    kernelConfig->lws = round_mul_up(round_mul_up(lwsIn, preferredWorkGroupSize), 32);
    kernelConfig->gws = (*numGroup) * kernelConfig->lws;

    const size_t bytesCounterOpGlobal = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint), &graphParams->numColsCounterOpGlobal,
                                                              *numGroup, (unsigned int) kernelConfig->lws);
    createBuffer(graphBuffers->handleCounterOpGlobal, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                 bytesCounterOpGlobal, kernelConfig->kernelName, "handleCounterOpGlobal");

    KernelArg tmp[] = {
        {graphBuffers->handleSrcVertex,          sizeof(cl_mem),      "handleVertSource"           },
        {graphBuffers->handleDestVertex,         sizeof(cl_mem),      "handleDestVertex"           },
        {graphBuffers->handleEdgeWeight,         sizeof(cl_mem),      "handleEdgeWeight"           },
        {graphBuffers->handleEdgeOffset,         sizeof(cl_mem),      "handleEdgeOffset"           },
        {graphBuffers->handleDist,               sizeof(cl_mem),      "handleDist"                 },
        {graphBuffers->handleFlagIn,             sizeof(cl_mem),      "handleFlagIn"               },
        {graphBuffers->handleFlagOut,            sizeof(cl_mem),      "handleFlagOut"              },
        {NULL,                                   bytesLocalArrayDist, "local memory arrayDist"     },
        {NULL,                                   bytesEdgeRange,      "local memory edgeRange"     },
        {NULL,                                   sizeof(cl_uint),     "local memory nextFlagColumn"},
        {NULL,                                   bytesFlagLocal,      "local memory flagIn"        },
        {numVertices,                            sizeof(cl_uint),     "numVertices"                },
        {&graphParams->numColsDist,              sizeof(cl_uint),     "numColsDist"                },
        {&graphParams->numFlagsRows,             sizeof(cl_int),      "numFlagsRows"               },
        {numFlagElementsPerRowLocal,             sizeof(cl_int),      "numFlagElementsPerRowLocal" },
        {&graphParams->numFlagElementsPerRowMul, sizeof(cl_uint),     "numFlagElementsPerRowMul"   },
        {graphBuffers->handleCounterOpGlobal,    sizeof(cl_mem),      "handleCounterOpGlobal"      },
        {&graphParams->numColsCounterOpGlobal,   sizeof(cl_uint),     "numColsCounterOpGlobal"     },
        {kernelIteration,                        sizeof(cl_int),      "kernelIteration"            }
    };
    
    // Calcola e restituisce il numero di argomenti che vengono creati
    const size_t bytes = sizeof(tmp);
    kernelConfig->numArguments = bytes / sizeof(tmp[0]);
    
    createKernelArgs(tmp, &kernelConfig->args, "kernelArg", "createKernelArgBellmanFord", bytes);
    createKernelArgResetFlag(graphBuffers, graphParams, &kernelConfig->resetFlag, lwsIn);

    printf("\n");
}
// Prepara gli argomenti del kernel bellmanFordGPU2 e calcola local e global work size
void createKernelArgBellmanFord2(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                 BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                 int* const kFlag, int* const kernelIteration, const int lwsIn){
    
    const unsigned int* const numVertices = &graphParams->numVertices;
    const size_t bytesEdgeRange           = sizeof(cl_uint) * 2;

    kernelConfig->lws = round_mul_up(lwsIn, graphParams->prefWorkGroupSizeBellmanFord);
    kernelConfig->gws = (*numVertices) * kernelConfig->lws;
    
    const size_t bytesCounterOpGlobal = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint), &graphParams->numColsCounterOpGlobal,
                                                              *numVertices, (unsigned int) kernelConfig->lws);
    createBuffer(graphBuffers->handleCounterOpGlobal, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                 bytesCounterOpGlobal, kernelConfig->kernelName, "handleCounterOpGlobal");

    KernelArg tmp[] = {
        {graphBuffers->handleDestVertexEdgeWeight, sizeof(cl_mem),  "handleDestVertexEdgeWeight"},
        {graphBuffers->handleEdgeOffset,           sizeof(cl_mem),  "handleEdgeOffset"          },
        {graphBuffers->handleDist,                 sizeof(cl_mem),  "handleDist"                },
        {graphBuffers->handleFlagIn,               sizeof(cl_mem),  "handleFlagIn"              },
        {graphBuffers->handleFlagOut,              sizeof(cl_mem),  "handleFlagOut"             },
        {NULL,                                     bytesEdgeRange,  "local memory edgeRange"    },
        {numVertices,                              sizeof(cl_uint), "numVertices"               },
        {&graphParams->numColsDist,                sizeof(cl_uint), "numColsDist"               },
        {&graphParams->numFlagElementsPerRowMul,   sizeof(cl_uint), "numFlagElementsPerRowMul"  },
        {kFlag,                                    sizeof(cl_int),  "kFlag"                     },
        {graphBuffers->handleCounterOpGlobal,      sizeof(cl_mem),  "handleCounterOpGlobal"     },
        {&graphParams->numColsCounterOpGlobal,     sizeof(cl_uint), "numColsCounterOpGlobal"    },
        {kernelIteration,                          sizeof(cl_int),  "kernelIteration"           }
    };
    
    const size_t bytes = sizeof(tmp);
    kernelConfig->numArguments = bytes / sizeof(tmp[0]);
    
    createKernelArgs(tmp, &kernelConfig->args, "kernelArg", "createKernelArgBellmanFord2", bytes);
    createKernelArgResetFlag(graphBuffers, graphParams, &kernelConfig->resetFlag, lwsIn);

    printf("\n");
}
// Prepara gli argomenti del kernel bellmanFordGPU3 e calcola local e global work size
void createKernelArgBellmanFord3(const GraphBuffers* const graphBuffers, BellmanFordGraphParams* const graphParams,
                                 BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                                 int* const kernelIteration, const int lwsIn){
    
    const unsigned int* const numVertices = &graphParams->numVertices;

    kernelConfig->lws = round_mul_up(lwsIn, graphParams->prefWorkGroupSizeBellmanFord);
    kernelConfig->gws = (*numVertices) * kernelConfig->lws;

    const size_t bytesCounterOpGlobal = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint), &graphParams->numColsCounterOpGlobal,
                                                              *numVertices, (unsigned int) kernelConfig->lws);
    createBuffer(graphBuffers->handleCounterOpGlobal, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                 bytesCounterOpGlobal, kernelConfig->kernelName, "handleCounterOpGlobal");

    KernelArg tmp[] = {
        {graphBuffers->handleDestVertexEdgeWeight, sizeof(cl_mem),  "handleDestVertexEdgeWeight"},
        {graphBuffers->handleEdgeOffset,           sizeof(cl_mem),  "handleEdgeOffset"          },
        {graphBuffers->handleDist,                 sizeof(cl_mem),  "handleDist"                },
        {graphBuffers->handleFlagIn,               sizeof(cl_mem),  "handleFlagIn"              },
        {graphBuffers->handleFlagOut,              sizeof(cl_mem),  "handleFlagOut"             },
        {numVertices,                              sizeof(cl_uint), "numVertices"               },
        {&graphParams->numColsDist,                sizeof(cl_uint), "numColsDist"               },
        {&graphParams->numFlagsRows,               sizeof(cl_int),  "numFlagsRows"              },
        {&graphParams->numFlagElementsPerRowMul,   sizeof(cl_uint), "numFlagElementsPerRowMul"  },
        {graphBuffers->handleCounterOpGlobal,      sizeof(cl_mem),  "handleCounterOpGlobal"     },
        {&graphParams->numColsCounterOpGlobal,     sizeof(cl_uint), "numColsCounterOpGlobal"    },
        {kernelIteration,                          sizeof(cl_int),  "kernelIteration"           }
    };
    
    const size_t bytes = sizeof(tmp);
    kernelConfig->numArguments = bytes / sizeof(tmp[0]);
    
    createKernelArgs(tmp, &kernelConfig->args, "kernelArg", "createKernelArgBellmanFord3", bytes);
    createKernelArgResetFlag(graphBuffers, graphParams, &kernelConfig->resetFlag, lwsIn);

    printf("\n");
}
void createKernelArgFloydWarshall1(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                   const FloydWarshallGraphParams* const graphParams){

    KernelArg tmp[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),  "handleDist"            },
        {&graphParams->numVertices,            sizeof(cl_uint), "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint), "numColsDist"           },
        {&graphParams->k,                      sizeof(cl_int),  "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),  "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint), "numColsCounterOpGlobal"} 
    };

    const size_t bytes         = sizeof(tmp);
    kernelConfig->numArguments = bytes / sizeof(tmp[0]);
    createKernelArgs(tmp, &kernelConfig->args, "kernelArg", "createKernelArgFloydWarshall1", bytes);
    printf("\n");

}
void createKernelArgFloydWarshall2(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                   const FloydWarshallGraphParams* const graphParams){

    const int* const blockSize = &graphParams->blockSize;

    KernelArg tmp1[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),                                "handleDist"            },
        {NULL,                                 sizeof(cl_uint) * (*blockSize) * (*blockSize), "localMatDist"          },
        {&graphParams->numVertices,            sizeof(cl_uint),                               "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint),                               "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),                                "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),                                "shiftAmount"           },
        {&graphParams->k,                      sizeof(cl_int),                                "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),                                "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint),                               "numColsCounterOpGlobal"}
    };
    KernelArg tmp2[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),                                "handleDist"            },
        {NULL,                                 sizeof(cl_uint) * (*blockSize) * (*blockSize), "localMatDist"          },
        {&graphParams->numVertices,            sizeof(cl_uint),                               "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint),                               "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),                                "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),                                "shiftAmount"           },
        {&graphParams->numGroup,               sizeof(cl_int),                                "numGroup"              },
        {&graphParams->k,                      sizeof(cl_int),                                "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),                                "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint),                               "numColsCounterOpGlobal"}
    };
    KernelArg tmp3[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),                                "handleDist"            },
        {NULL,                                 sizeof(cl_uint) * (*blockSize) * (*blockSize), "localMatDistTarget"    },
        {&graphParams->numVertices,            sizeof(cl_uint),                               "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint),                               "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),                                "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),                                "shiftAmount"           },
        {&graphParams->numGroup,               sizeof(cl_int),                                "numGroup"              },
        {&graphParams->k,                      sizeof(cl_int),                                "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),                                "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint),                               "numColsCounterOpGlobal"}
    };

    const size_t bytes1 = sizeof(tmp1);
    const size_t bytes2 = sizeof(tmp2);
    const size_t bytes3 = sizeof(tmp3);

    kernelConfig[0].numArguments = bytes1 / sizeof(tmp1[0]);
    kernelConfig[1].numArguments = bytes2 / sizeof(tmp2[0]);
    kernelConfig[2].numArguments = bytes3 / sizeof(tmp3[0]);

    createKernelArgs(tmp1, &kernelConfig[0].args, "kernelArg1", "createKernelArgFloydWarshall2", bytes1);
    createKernelArgs(tmp2, &kernelConfig[1].args, "kernelArg2", "createKernelArgFloydWarshall2", bytes2);
    createKernelArgs(tmp3, &kernelConfig[2].args, "kernelArg3", "createKernelArgFloydWarshall2", bytes3);

    printf("\n");
}
void createKernelArgFloydWarshall3Or4(const GraphBuffers* const graphBuffers, FloydWarshallKernelConfig* const kernelConfig,
                                      const FloydWarshallGraphParams* const graphParams){

    KernelArg tmp1[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),  "handleDist"            },
        {&graphParams->numVertices,            sizeof(cl_uint), "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint), "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),  "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),  "shiftAmount"           },
        {&graphParams->k,                      sizeof(cl_int),  "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),  "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint), "numColsCounterOpGlobal"}
    };
    KernelArg tmp2[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),  "handleDist"            },
        {&graphParams->numVertices,            sizeof(cl_uint), "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint), "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),  "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),  "shiftAmount"           },
        {&graphParams->numGroup,               sizeof(cl_int),  "numGroup"              },
        {&graphParams->k,                      sizeof(cl_int),  "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),  "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint), "numColsCounterOpGlobal"}
    };
    KernelArg tmp3[] = {
        {graphBuffers->handleDist,             sizeof(cl_mem),  "handleDist"            },
        {&graphParams->numVertices,            sizeof(cl_uint), "numVertices"           },
        {&graphParams->numColsDist,            sizeof(cl_uint), "numColsDist"           },
        {&graphParams->blockSize,              sizeof(cl_int),  "blockSize"             },
        {&graphParams->shiftAmount,            sizeof(cl_int),  "shiftAmount"           },
        {&graphParams->numGroup,               sizeof(cl_int),  "numGroup"              },
        {&graphParams->k,                      sizeof(cl_int),  "kVertex"               },
        {graphBuffers->handleCounterOpGlobal,  sizeof(cl_mem),  "handleCounterOpGlobal" },
        {&graphParams->numColsCounterOpGlobal, sizeof(cl_uint), "numColsCounterOpGlobal"}
    };

    const size_t bytes1 = sizeof(tmp1);
    const size_t bytes2 = sizeof(tmp2);
    const size_t bytes3 = sizeof(tmp3);

    kernelConfig[0].numArguments = bytes1 / sizeof(tmp1[0]);
    kernelConfig[1].numArguments = bytes2 / sizeof(tmp2[0]);
    kernelConfig[2].numArguments = bytes3 / sizeof(tmp3[0]);

    createKernelArgs(tmp1, &kernelConfig[0].args, "kernelArg1", "createKernelArgFloydWarshall3Or4", bytes1);
    createKernelArgs(tmp2, &kernelConfig[1].args, "kernelArg2", "createKernelArgFloydWarshall3Or4", bytes2);
    createKernelArgs(tmp3, &kernelConfig[2].args, "kernelArg3", "createKernelArgFloydWarshall3Or4", bytes3);

    printf("\n");
}