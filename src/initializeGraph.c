#include "../headers/initializeGraph.h"
#include "../headers/verify.h"

// Genera un garfo in modo deterministico
cl_event initGrafoLista(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                        const CommandLineArgs commandLineArgs, const OpenClResources openClResources, 
                        cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                        cl_mem* const handleEdgeOffsetVerify){
    
    unsigned int numVertices, numEdges;
    int printMapUnMap;

    copyCommandLineArgsToVariables(commandLineArgs, NULL, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, NULL);

    const char kernelNameInitGraph[]       = "initGrafoLista";
    const int numGroup                     = round_mul_up(numVertices, 32) / 32;
    const size_t bytesDestVertexEdgeWeight = sizeof(cl_ushort) * numEdges;
    const size_t bytesOffsetVerify         = sizeof(cl_uint) * (numVertices + 1);
    const size_t bytesOffset               = sizeof(cl_uint) * (numGroup + 1);
    
    size_t preferredWorkGroupSize;
    cl_mem handleEdgeOffsetTmp;

    createBufferGrafoLista(graphBuffers, &handleEdgeOffsetTmp, handleDestVertexVerify, handleEdgeWeightVerify,
                           handleEdgeOffsetVerify, openClResources.context, bytesDestVertexEdgeWeight, bytesOffset,
                           bytesOffsetVerify);

    cl_uint* arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset,
                                                           CL_MAP_WRITE, bytesOffset, NULL, kernelNameInitGraph, 
                                                           "handleEdgeOffset", printMapUnMap);
    for(int i = 0; i <= numGroup; i++){
        arrayEdgeOffset[i] = 0;
    }
    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, arrayEdgeOffset, kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);
    
    InitGraphParams initGraphParams;
    cl_event eventInitGraph;
    cl_kernel KernelInitGraph = createKernel(openClResources.program, kernelNameInitGraph);

    getKernelWorkGroupInfo(KernelInitGraph, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &preferredWorkGroupSize, kernelNameInitGraph, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    
    initializeGraphParams(&initGraphParams, numVertices, numEdges, preferredWorkGroupSize);
    eventInitGraph = callInitGrafoLista(graphBuffers, initGraphParams, openClResources, handleDestVertexVerify, handleEdgeWeightVerify,
                                        handleEdgeOffsetVerify, KernelInitGraph, kernelNameInitGraph, commandLineArgs.lwsIn);
    
    cl_ushort** arrayDestVertexVerify = &gpuToHostGraphData->arrayDestVertex;
    cl_ushort** arrayEdgeWeightVerify = &gpuToHostGraphData->arrayEdgeWeight;
    cl_uint** arrayEdgeOffsetVerify   = &gpuToHostGraphData->arrayEdgeOffset;
        
    // Verifica che il grafo sia stato inizializzato correttamente 
    if(commandLineArgs.testOutput){
        *arrayDestVertexVerify = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *handleDestVertexVerify, CL_MAP_READ,
                                                               bytesDestVertexEdgeWeight, &eventInitGraph, kernelNameInitGraph,
                                                               "handleDestVertexVerify", printMapUnMap);
        *arrayEdgeWeightVerify = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *handleEdgeWeightVerify, CL_MAP_READ,
                                                               bytesDestVertexEdgeWeight, &eventInitGraph, kernelNameInitGraph,
                                                               "handleEdgeWeightVerify", printMapUnMap);
        *arrayEdgeOffsetVerify = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleEdgeOffsetVerify, CL_MAP_READ, 
                                                             bytesOffsetVerify, &eventInitGraph, kernelNameInitGraph,
                                                             "handleEdgeOffsetVerify", printMapUnMap);

        verifyInitLista(*arrayDestVertexVerify, *arrayEdgeWeightVerify, *arrayEdgeOffsetVerify, numVertices, numEdges,
                        initGraphParams.numEdgesPerVertex, initGraphParams.extraEdgesZoneEnd);
        enqueueUnmapMemObject(openClResources.queue, *handleDestVertexVerify, *arrayDestVertexVerify, kernelNameInitGraph,
                              "handleDestVertexVerify", printMapUnMap);
        enqueueUnmapMemObject(openClResources.queue, *handleEdgeWeightVerify, *arrayEdgeWeightVerify, kernelNameInitGraph,
                              "handleEdgeWeightVerify", printMapUnMap);
        enqueueUnmapMemObject(openClResources.queue, *handleEdgeOffsetVerify, *arrayEdgeOffsetVerify, kernelNameInitGraph,
                              "handleEdgeOffsetVerify", printMapUnMap);
    }
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, &eventInitGraph, kernelNameInitGraph,
                           2 * bytesDestVertexEdgeWeight + bytesOffsetVerify + numEdges * sizeof(cl_uint),
                           numEdges * 2 + numGroup + numVertices + 1);
    
    arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset,
                                                  CL_MAP_READ | CL_MAP_WRITE, bytesOffset, &eventInitGraph,
                                                  kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);
    for(int i = 1; i <= numGroup; i++){
        arrayEdgeOffset[i] += arrayEdgeOffset[i - 1];
    }
    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, arrayEdgeOffset, kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);

    cl_event eventKernel = callOrderGroupDestVert(graphBuffers, commandLineArgs, openClResources, &handleEdgeOffsetTmp,
                                                  handleDestVertexVerify, handleEdgeWeightVerify, handleEdgeOffsetVerify,
                                                  &eventInitGraph, bytesDestVertexEdgeWeight, numGroup);
    clWaitForEvents(1, &eventKernel);
    clReleaseMemObject(handleEdgeOffsetTmp);
    
    if(commandLineArgs.testOutput){
        arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, CL_MAP_READ,
                                                      bytesOffset, &eventKernel, kernelNameInitGraph, "handleEdgeOffset",
                                                      printMapUnMap);
        cl_ushort* arrayDestVertex = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleDestVertex, 
                                                                   CL_MAP_READ, bytesDestVertexEdgeWeight, &eventKernel,
                                                                   kernelNameInitGraph, "handleDestVertex", printMapUnMap); 
         
        verifyGroupedDestVertices(arrayDestVertex, arrayEdgeOffset, numGroup);

        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, arrayEdgeOffset,
                              kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);      
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDestVertex, arrayDestVertex,
                              kernelNameInitGraph, "handleDestVertex", printMapUnMap);                            
    }
    return eventKernel;
}
// Recupera dal file passato come parametro tutti gli archi
cl_event readFileInitGrafo(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData,
                           const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                           cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                           cl_mem* const handleEdgeOffsetVerify){
    
    unsigned int numVertices, numEdges;
    int printMapUnMap;
    FILE* f;
    
    copyCommandLineArgsToVariables(commandLineArgs, &f, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, NULL);

    const int numGroup                     = round_mul_up(numVertices, 32) / 32;
    const size_t bytesDestVertexEdgeWeight = sizeof(cl_ushort) * numEdges;
    const size_t bytesOffsetVerify         = sizeof(cl_uint) * (numVertices + 1);
    const size_t bytesOffset               = sizeof(cl_uint) * (numGroup + 1);
    
    cl_mem handleEdgeOffsetTmp;

    createBufferGrafoLista(graphBuffers, &handleEdgeOffsetTmp, handleDestVertexVerify, handleEdgeWeightVerify,
                           handleEdgeOffsetVerify, openClResources.context, bytesDestVertexEdgeWeight, bytesOffset,
                           bytesOffsetVerify);

    cl_ushort** arrayDestVertexVerify = &gpuToHostGraphData->arrayDestVertex;
    cl_ushort** arrayEdgeWeightVerify = &gpuToHostGraphData->arrayEdgeWeight;
    cl_uint** arrayEdgeOffsetVerify   = &gpuToHostGraphData->arrayEdgeOffset;

    cl_uint* arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, CL_MAP_READ
                                                           | CL_MAP_WRITE, bytesOffset, NULL, "readFileInitGrafo",
                                                           "handleEdgeOffset", printMapUnMap);    

    *arrayDestVertexVerify = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *handleDestVertexVerify, CL_MAP_WRITE,
                                                           bytesDestVertexEdgeWeight, NULL, "readFileInitGrafo",
                                                           "handleDestVertexVerify", printMapUnMap);
    *arrayEdgeWeightVerify = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *handleEdgeWeightVerify, CL_MAP_WRITE,
                                                           bytesDestVertexEdgeWeight, NULL, "readFileInitGrafo",
                                                           "handleEdgeWeightVerify", printMapUnMap);
    *arrayEdgeOffsetVerify = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleEdgeOffsetVerify, CL_MAP_READ | CL_MAP_WRITE,
                                                         bytesOffsetVerify, NULL, "readFileInitGrafo", "handleEdgeOffsetVerify",
                                                         printMapUnMap);

    for(unsigned int i = 0; i <= numVertices; i++){
        (*arrayEdgeOffsetVerify)[i] = 0;
        if(i <= numGroup) arrayEdgeOffset[i] = 0;
    }
    
    unsigned short vertSource = 0, lastSrcVertex  = 0, destVertex = 0;
    unsigned int edgeId  = 0;
    
    while(fscanf(f, "%hu;%hu;%hu\n", &vertSource, &destVertex, &((*arrayEdgeWeightVerify)[edgeId])) == 3){
        (*arrayDestVertexVerify)[edgeId] = destVertex;
        unsigned short workGroup = destVertex / 32; 
        if(vertSource != lastSrcVertex){
            (*arrayEdgeOffsetVerify)[vertSource + 1] += (*arrayEdgeOffsetVerify)[vertSource];
            lastSrcVertex  = vertSource;
        }
        (*arrayEdgeOffsetVerify)[vertSource + 1]++;
        arrayEdgeOffset[workGroup + 1]++;
        edgeId++;
    }

    for(int i = 0; i < numGroup; i++){
        arrayEdgeOffset[i + 1] += arrayEdgeOffset[i];
    }

    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, arrayEdgeOffset,
                          "readFileInitGrafo", "handleEdgeOffset", printMapUnMap);

    enqueueUnmapMemObject(openClResources.queue, *handleDestVertexVerify, gpuToHostGraphData->arrayDestVertex,
                          "readFileInitGrafo", "handleDestVertexVerify", printMapUnMap);
    enqueueUnmapMemObject(openClResources.queue, *handleEdgeWeightVerify, gpuToHostGraphData->arrayEdgeWeight,
                          "readFileInitGrafo", "handleEdgeWeightVerify", printMapUnMap);
    enqueueUnmapMemObject(openClResources.queue, *handleEdgeOffsetVerify, gpuToHostGraphData->arrayEdgeOffset,
                          "readFileInitGrafo", "handleEdgeOffsetVerify", printMapUnMap);

    cl_event eventKernel = callOrderGroupDestVert(graphBuffers, commandLineArgs, openClResources, &handleEdgeOffsetTmp,
                                                  handleDestVertexVerify, handleEdgeWeightVerify, handleEdgeOffsetVerify,
                                                  NULL, bytesDestVertexEdgeWeight, numGroup);  
    clWaitForEvents(1, &eventKernel);
    clReleaseMemObject(handleEdgeOffsetTmp);
    
    if(commandLineArgs.testOutput){
        arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, CL_MAP_READ
                                                      | CL_MAP_WRITE, bytesOffset, NULL, "readFileInitGrafo",
                                                      "handleEdgeOffset", printMapUnMap);  
        cl_ushort* arrayDestVertex = (cl_ushort*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleDestVertex, 
                                                                   CL_MAP_READ, bytesDestVertexEdgeWeight, &eventKernel,
                                                                   "readFileInitGrafo", "handleDestVertex", printMapUnMap);   
        verifyGroupedDestVertices(arrayDestVertex, arrayEdgeOffset, numGroup);

        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, arrayEdgeOffset,
                              "readFileInitGrafo", "handleEdgeOffset", printMapUnMap);      
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDestVertex, arrayDestVertex,
                              "readFileInitGrafo", "handleDestVertex", printMapUnMap);                            
    }

    return eventKernel;
}
// Analoga a initGrafoLista, ma usa un solo array cl_ushort2 invece di due array separati
void initGrafoLista2(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                     const CommandLineArgs commandLineArgs, const OpenClResources openClResources){
    
    unsigned int numVertices, numEdges;
    int printMapUnMap;

    copyCommandLineArgsToVariables(commandLineArgs, NULL, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, NULL);

    const char kernelNameInitGraph[]       = "initGrafoLista2";
    const size_t bytesDestVertexEdgeWeight = sizeof(cl_ushort2) * numEdges;
    const size_t byteOffset                = sizeof(cl_uint) * (numVertices + 1);

    cl_event eventInitGraph;
    size_t preferredWorkGroupSize;

    InitGraphParams initGraphParams;
    cl_kernel KernelInitGraph = createKernel(openClResources.program, kernelNameInitGraph);

    createBuffer(graphBuffers->handleDestVertexEdgeWeight, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                 bytesDestVertexEdgeWeight, kernelNameInitGraph, "handleDestVertexEdgeWeight");
    createBuffer(graphBuffers->handleEdgeOffset, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                 byteOffset, kernelNameInitGraph, "handleEdgeOffset");

    getKernelWorkGroupInfo(KernelInitGraph, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &preferredWorkGroupSize, kernelNameInitGraph, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");

    initializeGraphParams(&initGraphParams, numVertices, numEdges, preferredWorkGroupSize);

    eventInitGraph = callInitGrafoLista2(graphBuffers, initGraphParams, openClResources, KernelInitGraph, kernelNameInitGraph,
                                         commandLineArgs.lwsIn);
    
    if(commandLineArgs.testOutput){
        gpuToHostGraphData->arrayDestVertexEdgeWeight = (cl_ushort2*) 
                                                        enqueueMapBuffer(openClResources.queue, 
                                                                        *graphBuffers->handleDestVertexEdgeWeight, CL_MAP_READ,
                                                                         bytesDestVertexEdgeWeight, &eventInitGraph, 
                                                                         kernelNameInitGraph, "handleDestVertexEdgeWeight", 
                                                                         printMapUnMap);
        gpuToHostGraphData->arrayEdgeOffset = (cl_uint*) 
                                              enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, 
                                                               CL_MAP_READ, byteOffset, &eventInitGraph,
                                                               kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);

        verifyInitLista2(gpuToHostGraphData->arrayDestVertexEdgeWeight, gpuToHostGraphData->arrayEdgeOffset, numVertices,
                         numEdges, initGraphParams.numEdgesPerVertex, initGraphParams.extraEdgesZoneEnd); 
        
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDestVertexEdgeWeight,
                              gpuToHostGraphData->arrayDestVertexEdgeWeight, kernelNameInitGraph, "handleDestVertexEdgeWeight",
                              printMapUnMap);
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, gpuToHostGraphData->arrayEdgeOffset,
                              kernelNameInitGraph, "handleEdgeOffset", printMapUnMap);
    }
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, &eventInitGraph, kernelNameInitGraph,
                           bytesDestVertexEdgeWeight + byteOffset, numEdges * 2 + numVertices + 1);
}
// Recupera dal file (passato come parametro) tutti gli archi
cl_event readFileInitGrafo2(GraphBuffers* const graphBuffers, GpuToHostGraphData* const gpuToHostGraphData, 
                            const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                            size_t* const bytesRWOrderDestVertex){
    
    const unsigned int numVertices         = commandLineArgs.numVertices;
    const unsigned int numEdges            = commandLineArgs.numEdges;
    const int printMapUnMap                = commandLineArgs.printMapUnMap;
    const char kernelNameOrderDestVertex[] = "orderByDestVertex";
    const size_t bytesDestVertexEdgeWeight = sizeof(cl_ushort2) * numEdges;
    const size_t byteOffset                = sizeof(cl_uint) * (numVertices + 1);

    size_t preferredWorkGroupSize;

    cl_kernel kernel = createKernel(openClResources.program, kernelNameOrderDestVertex);

    // Otteniamo la dimensione consigliata per il work-group
    getKernelWorkGroupInfo(kernel, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &preferredWorkGroupSize, kernelNameOrderDestVertex, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    
    preferredWorkGroupSize = round_mul_up(preferredWorkGroupSize, 32);
    const int lws1 = round_mul_up(commandLineArgs.lwsIn, preferredWorkGroupSize) / preferredWorkGroupSize;
    if(lws1 == 0 || (lws1 & (lws1 - 1)) != 0){
        printf("Errore lwsIn deve essere una potenza di 2\n");
        exit(1);
    }
    
    createBuffer(graphBuffers->handleDestVertexEdgeWeight, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "readFileInitGrafo2", "handleDestVertexEdgeWeight");
    createBuffer(graphBuffers->handleEdgeOffset, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 byteOffset, "readFileInitGrafo2", "handleEdgeOffset");

    cl_ushort2** arrayDestVertexEdgeWeight = &gpuToHostGraphData->arrayDestVertexEdgeWeight;
    cl_uint** arrayEdgeOffset              = &gpuToHostGraphData->arrayEdgeOffset;
    
    /* Mappa i buffer che rappresentano la coppia (vertice di destinazione, peso) e gli offset degli archi per ogni vertice 
    sorgente */
    *arrayDestVertexEdgeWeight = (cl_ushort2*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleDestVertexEdgeWeight, 
                                                                CL_MAP_WRITE, bytesDestVertexEdgeWeight, NULL,
                                                                "readFileInitGrafo2", "handleDestVertexEdgeWeight",
                                                                printMapUnMap);
    *arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, CL_MAP_READ | CL_MAP_WRITE,
                                                   byteOffset, NULL, "readFileInitGrafo2", "handleEdgeOffset", printMapUnMap);

    for(unsigned int i = 0; i <= numVertices; i++){
        (*arrayEdgeOffset)[i] = 0;
    }

    unsigned short vertSource = 0, lastSrcVertex = 0;
    unsigned int edgeId       = 0;

    // Continua a leggere gli archi finché riesce a leggere tre valori: vertice sorgente, vertice destinazione e peso dell'arco
    while(fscanf(commandLineArgs.f, "%hu;%hu;%hu\n", &vertSource, &((*arrayDestVertexEdgeWeight)[edgeId].x),
                 &((*arrayDestVertexEdgeWeight)[edgeId].y)) == 3){

        edgeId ++;
        /*  Nel file gli archi sono ordinati per vertice sorgente: prima quelli del vertice 0, poi quelli del vertice 1 e 
        così via, quando viene letto un nuovo vertice sorgente, viene inizializzato l'offset che indica la fine degli archi 
        del vertice sorgente precedente */
        if(vertSource != lastSrcVertex){
            (*arrayEdgeOffset)[vertSource + 1] = (*arrayEdgeOffset)[vertSource];
            lastSrcVertex = vertSource;
        }
        (*arrayEdgeOffset)[vertSource + 1]++;
    }

    cl_ushort2** verificationData = NULL;
    if(commandLineArgs.testOutput){                               
        verificationData = (cl_ushort2**) malloc(sizeof(cl_ushort2*) * numVertices);
        if(verificationData == NULL){
            printf("Errore malloc array verificationData\n");
            exit(1);
        }
        orderDestVertex(verificationData, arrayDestVertexEdgeWeight, arrayEdgeOffset, numVertices);
    }
    // Si fa l'unMap dei buffer GPU per forzare la scrittura
    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDestVertexEdgeWeight, *arrayDestVertexEdgeWeight,
                          "readFileInitGrafo2", "handleDestVertexEdgeWeight", printMapUnMap);
    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, *arrayEdgeOffset,
                          "readFileInitGrafo2", "handleEdgeOffset", printMapUnMap);
    
    cl_event event = callOrderByDestVertex(graphBuffers, openClResources, kernel, kernelNameOrderDestVertex,
                                           preferredWorkGroupSize, numVertices, lws1);
    clWaitForEvents(1, &event);
    const int numEdgesPerVertex = numEdges / numVertices;
    *bytesRWOrderDestVertex = sizeof(cl_uint) * numEdgesPerVertex * numEdgesPerVertex * numVertices + numEdges
                            + sizeof(cl_uint) * 2 * numVertices * lws1 * preferredWorkGroupSize;
    printKernelPerformance(THROUGHPUT_ME, TIMING_SINGLE_EVENT, NULL, &event, kernelNameOrderDestVertex,
                           *bytesRWOrderDestVertex, numEdges);

    if(commandLineArgs.testOutput){
        *arrayDestVertexEdgeWeight = (cl_ushort2*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleDestVertexEdgeWeight, 
                                                                    CL_MAP_READ, bytesDestVertexEdgeWeight, &event,
                                                                    "readFileInitGrafo2", "handleDestVertexEdgeWeight",
                                                                    printMapUnMap);
        *arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeOffset, CL_MAP_READ,
                                                       byteOffset, &event, "readFileInitGrafo2", "handleEdgeOffset",
                                                       printMapUnMap);
        verifyOrderDestVertex(verificationData, arrayDestVertexEdgeWeight, arrayEdgeOffset, numVertices);
        
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDestVertexEdgeWeight, *arrayDestVertexEdgeWeight,
                              kernelNameOrderDestVertex, "handleDestVertexEdgeWeight", printMapUnMap);
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeOffset, *arrayEdgeOffset,
                              kernelNameOrderDestVertex, "handleEdgeOffset", printMapUnMap);    
        
        for(unsigned int i = 0; i < numVertices; i++){
            free(verificationData[i]);
        }
        free(verificationData);
    }
    return event;
}
// Genera un grafo (tramite l'esecuzione del kernel initGrafoMatrice), usando una matrice di adiacenza per rappresentare gli archi
void initGrafoMatrice(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                      const OpenClResources openClResources, cl_uint** const arrayEdgeWeight, unsigned int* const numColsDist){
    
    unsigned int numVertices, numEdges;
    int printMapUnMap, lwsIn;

    copyCommandLineArgsToVariables(commandLineArgs, NULL, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, &lwsIn);

    const char kernelNameInitGraph[] = "initGrafoMatrice";
    InitGraphParams initGraphParams;
    size_t preferredWorkGroupSize;  
    const size_t bytesArrayDist = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint), numColsDist, numVertices, numVertices);

    cl_event eventInitGraph;
    cl_kernel KernelInitGraph = createKernel(openClResources.program, kernelNameInitGraph);
    cl_mem *handleEdgeWeight  = graphBuffers->handleEdgeWeight, *handleDist = graphBuffers->handleDist;
    
    // Otteniamo la dimensione consigliata per il work-group
    getKernelWorkGroupInfo(KernelInitGraph, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, 
                           sizeof(size_t), &preferredWorkGroupSize, kernelNameInitGraph, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    
    createBuffer(handleEdgeWeight, openClResources.context, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE, bytesArrayDist, 
                 kernelNameInitGraph, "handleEdgeWeight");
    createBuffer(handleDist, openClResources.context, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE, bytesArrayDist, 
                 kernelNameInitGraph, "handleDist");

    initializeGraphParams(&initGraphParams, numVertices, numEdges, preferredWorkGroupSize);
    
    eventInitGraph = callInitGrafoMatrice(initGraphParams, openClResources, handleEdgeWeight, handleDist, KernelInitGraph,
                                          kernelNameInitGraph, *numColsDist, lwsIn);
        
    if(commandLineArgs.testOutput){
        *arrayEdgeWeight = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleEdgeWeight, CL_MAP_READ,
                                                       bytesArrayDist, &eventInitGraph, kernelNameInitGraph, "handleEdgeWeight",
                                                       printMapUnMap);
        verifyInitMatrix(initGraphParams, *arrayEdgeWeight, *numColsDist);

        enqueueUnmapMemObject(openClResources.queue, *handleEdgeWeight, *arrayEdgeWeight, kernelNameInitGraph,
                              "handleEdgeWeight", printMapUnMap);
    }
    const unsigned int numElements = numVertices * numVertices * 2;
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, &eventInitGraph, kernelNameInitGraph,
                           sizeof(cl_uint) * numElements, numElements);
}
// Genera un grafo (tramite la lettura del file), usando una matrice di adiacenza per rappresentare gli archi
void readFileInitGrafoMat(const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                          cl_mem* const handleDist, cl_uint** const arrayEdgeWeight, unsigned int* const numColsDist){

    const unsigned int numVertices = commandLineArgs.numVertices;
    const int printMapUnMap        = commandLineArgs.printMapUnMap;

    const size_t bytesArrayDist = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint), numColsDist, numVertices, numVertices);
    
    createBuffer(handleDist, openClResources.context, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE, bytesArrayDist, 
                 "readFileInitGrafoMat", "handleDist");

    *arrayEdgeWeight = (cl_uint*) malloc(bytesArrayDist);
    if(*arrayEdgeWeight == NULL){
        printf("Errore malloc arrayEdgeWeight\n");
        exit(1);
    }

    cl_uint* arrayDist = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleDist, CL_MAP_WRITE, bytesArrayDist,
                                                     NULL, "readFileInitGrafoMat", "handleDist", printMapUnMap);
    unsigned int srcVertex     = 0;
    unsigned int destVertex    = 0;
    unsigned int lastSrcVertex = 0;
    unsigned int edgeWeight    = 0;
    unsigned int val           = INT_MAX;

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * (*numColsDist);
        for(unsigned int j = 0; j < numVertices; j++){
            if(i == j) val = 0;
            else val = INT_MAX;
            (*arrayEdgeWeight)[rowOffset + j] = val;
            arrayDist[rowOffset + j]          = val;
        }
    }
    unsigned int rowOffset = 0;
    while(fscanf(commandLineArgs.f, "%u;%u;%u\n", &srcVertex, &destVertex, &edgeWeight) == 3){

        if(srcVertex != lastSrcVertex){
            rowOffset      = srcVertex * (*numColsDist);
            lastSrcVertex  = srcVertex;
        }
        
        (*arrayEdgeWeight)[rowOffset + destVertex] = edgeWeight;
        arrayDist[rowOffset + destVertex]          = edgeWeight;
    }

    enqueueUnmapMemObject(openClResources.queue, *handleDist, arrayDist, "readFileInitGrafoMat", "handleDist", printMapUnMap);
}
// Crea i buffer necessari per l'algoritmo parallelo di Bellman-Ford (prima versione)
void createBufferGrafoLista(GraphBuffers* const graphBuffers, cl_mem* const handleEdgeOffsetTmp,
                            cl_mem* const handleDestVertexVerify, cl_mem* const handleEdgeWeightVerify,
                            cl_mem* const handleEdgeOffsetVerify, const cl_context ctx, const size_t bytesDestVertexEdgeWeight,
                            const size_t bytesOffset, const size_t bytesOffsetVerify){

    createBuffer(graphBuffers->handleSrcVertex, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "initGrafoLista", "handleSrcVertex");
    createBuffer(graphBuffers->handleDestVertex, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "initGrafoLista", "handleDestVertex");
    createBuffer(graphBuffers->handleEdgeWeight, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "initGrafoLista", "handleEdgeWeight");
    createBuffer(graphBuffers->handleEdgeOffset, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesOffset, "initGrafoLista", "handleEdgeOffset");
    createBuffer(handleEdgeOffsetTmp, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesOffset, "initGrafoLista", "handleEdgeOffsetTmp"); 

    createBuffer(handleDestVertexVerify, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "initGrafoLista", "handleDestVertexVerify");
    createBuffer(handleEdgeWeightVerify, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesDestVertexEdgeWeight, "initGrafoLista", "handleEdgeWeightVerify");;
    createBuffer(handleEdgeOffsetVerify, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                 bytesOffsetVerify, "initGrafoLista", "handleEdgeOffsetVerify");
}
// Imposta i parametri che vengono passati ai kernel che hanno il compito di generare un grafo
void initializeGraphParams(InitGraphParams* const initGraphParams, const unsigned int numVertices, const unsigned int numEdges,
                           const size_t preferredWorkGroupSize){

    /* Genera il seed per l'inizializzazione pseudo casuale dei pesi e calcola come distribuire gli archi tra i vertici, 
    ogni vertice riceve inizialmente numEdgesPerVertex archi, gli eventuali archi rimanenti vengono assegnati ai primi 
    numEdgesExtra vertici, poi viene calcolato l'offset */
    const unsigned int seed     = rand();
    const int numEdgesPerVertex = numEdges / numVertices;
    const int numEdgesExtra     = numEdges - (numEdgesPerVertex * numVertices);
    const int extraEdgesZoneEnd = (numEdgesPerVertex + 1) * numEdgesExtra;
    
    printf("Seed generato: %u\n", seed);

    initGraphParams->numVertices            = numVertices;
    initGraphParams->numEdges               = numEdges;
    initGraphParams->numEdgesPerVertex      = numEdgesPerVertex;
    initGraphParams->extraEdgesZoneEnd      = extraEdgesZoneEnd;
    initGraphParams->numEdgesExtra          = numEdgesExtra;
    initGraphParams->seed                   = seed;
    initGraphParams->preferredWorkGroupSize = preferredWorkGroupSize;
}