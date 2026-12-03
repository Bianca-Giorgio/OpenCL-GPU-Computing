#include <math.h>

#include "../headers/kernelConfig.h"

// Crea i buffer OpenCL comuni a tutte le implementazioni parallele dell'algortimo di Bellman-Ford
void createBufferBellmanFord(GraphBuffers* const graphBuffers, const cl_context ctx, const char* const kernelName,
                             size_t bytesArrayDist, size_t bytesFlag){

    createBuffer(graphBuffers->handleDist, ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, bytesArrayDist, kernelName, "handleDist");
    createBuffer(graphBuffers->handleFlagIn, ctx, CL_MEM_READ_WRITE /*| CL_MEM_ALLOC_HOST_PTR*/, bytesFlag, kernelName, "handleFlagIn");
    createBuffer(graphBuffers->handleFlagOut, ctx, CL_MEM_READ_WRITE /*| CL_MEM_ALLOC_HOST_PTR*/, bytesFlag, kernelName, "handleFlagOut");

}
// Imposta i nomi dei kernel OpenCL di Bellman-Ford e resetFlagOut in base alla versione dell'algoritmo
void setBellmanFordKernelName(BellmanFordKernelConfig* const kernelConfig, const int version){

    ResetFlagKernelConfig* const resetFlagConfig = &kernelConfig->resetFlag;
    const size_t bytesBellmanFord                = strlen("bellmanFordGPU1") + 1;
    const size_t bytesResetFlag                  = strlen("resetFlagOut1") + 1;

    if(kernelConfig->kernelName == NULL)    kernelConfig->kernelName    = (char*) malloc(bytesBellmanFord);
    if(resetFlagConfig->kernelName == NULL) resetFlagConfig->kernelName = (char*) malloc(bytesResetFlag);
    if(kernelConfig->kernelName == NULL || resetFlagConfig->kernelName == NULL){
        printf("Errore nella malloc per l'allocazione del kernel bellmanFordGPU e/o resetFlagOut\n");
        exit(1);
    }

    switch(version){
        case 1:
            snprintf(kernelConfig->kernelName, bytesBellmanFord, "bellmanFordGPU1");
            snprintf(resetFlagConfig->kernelName, bytesResetFlag, "resetFlagOut1");
            break;
        case 2:
            snprintf(kernelConfig->kernelName, bytesBellmanFord, "bellmanFordGPU2");
            snprintf(resetFlagConfig->kernelName, bytesResetFlag, "resetFlagOut1");
            break;
        case 3:
            snprintf(kernelConfig->kernelName, bytesBellmanFord, "bellmanFordGPU3");
            snprintf(resetFlagConfig->kernelName, bytesResetFlag, "resetFlagOut3");
            break;
    }
}
/* Configura i kernel OpenCL necessari per l'esecuzione della versione selezionata dell'algoritmo parallelo di Bellman-Ford
e per il reset del flagOut. Crea due istanze del kernel di Bellman-Ford, una utilizzata per il test della banda passante e una
per l'esecuzione effettiva dell'algoritmo, con un numero ridotto di calcoli. Recupera le informazioni sulle dimensioni dei
work-group, inizializza i parametri del grafo e alloca i buffer necessari all'algoritmo */
void configureBellmanFordWorkSizes(BellmanFordKernelConfig* const kernelConfig, BellmanFordGraphParams* const graphParams,
                                   GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                   const OpenClResources openClResources, const int version){

    const cl_device_id device                    = openClResources.device;
    ResetFlagKernelConfig* const resetFlagConfig = &kernelConfig->resetFlag; 
    const unsigned int numVertices               = commandLineArgs.numVertices;

    setBellmanFordKernelName(kernelConfig, version);

    kernelConfig->kernel          = createKernel(openClResources.program, kernelConfig->kernelName);
    kernelConfig->kernelBandWidth = createKernel(openClResources.programBandWidthTest, kernelConfig->kernelName);
    resetFlagConfig->kernel       = createKernel(openClResources.program, resetFlagConfig->kernelName);
    kernelConfig->kernelExecute   = &kernelConfig->kernelBandWidth;

    // Ottiene il multiplo della dimensione consigliata per il work-group
    getKernelWorkGroupInfo(kernelConfig->kernel, device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &graphParams->prefWorkGroupSizeBellmanFord, kernelConfig->kernelName, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    getKernelWorkGroupInfo(resetFlagConfig->kernel, device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &graphParams->prefWorkGroupSizeResetFlag, resetFlagConfig->kernelName, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");

    setBellmanFordGraphParams(graphParams, commandLineArgs);

    // Dimensione in byte per la matrice delle distanze e dei flag
    const size_t bytesArrayDist = getAlignedMatrixBytes(device, sizeof(cl_uint), &graphParams->numColsDist, numVertices, numVertices);
    const size_t bytesFlag      = getAlignedMatrixBytes(device, sizeof(cl_uint), &graphParams->numFlagElementsPerRowMul,
                                                        graphParams->numFlagsRows, numVertices);

    createBufferBellmanFord(graphBuffers, openClResources.context, kernelConfig->kernelName, bytesArrayDist, bytesFlag);
}
// Imposta i parametri comuni usati dalla varie implementazioni dell'algortimo di Bellman-Ford
void setBellmanFordGraphParams(BellmanFordGraphParams* const graphParams, const CommandLineArgs commandLineArgs){

    const unsigned int numVertices = commandLineArgs.numVertices;
    const int numFlagsRows = round_mul_up(numVertices, 32) / 32;

    graphParams->numVertices  = numVertices;
    graphParams->numEdges     = commandLineArgs.numEdges;
    graphParams->numFlagsRows = numFlagsRows;
}

// Imposta i nomi dei kernel OpenCL dell'algoritmo Floyd-Warshall, in base alla versione selezionata e alla fase
void setFloydWarshallKernelNames(FloydWarshallKernelConfig* const kernelConfig, const int version){
    
    const char* variantSuffix = ""; 

    if(version == 3)      variantSuffix = "NoLocalMem";
    else if(version == 4) variantSuffix = "NoLocalMem2";
    // + 2 visto che uno spazio è riservato al numero della fase e l'altro per il carattere terminatore
    const size_t bytes = strlen("floydWarshallPhase") + strlen(variantSuffix) + 2;
    if(kernelConfig->kernelName == NULL) kernelConfig->kernelName = (char*) malloc(bytes);
    if(kernelConfig->kernelName == NULL){
        printf("Errore nella malloc per l'allocazione del kernel floydWarshall\n");
        exit(1);
    }

    switch(kernelConfig->phase){
        case FLOYD_WARSHALL_PHASE_1:
            snprintf(kernelConfig->kernelName, bytes, "floydWarshallPhase%d%s", 1, variantSuffix);
            break;
        case FLOYD_WARSHALL_PHASE_2:
            snprintf(kernelConfig->kernelName, bytes, "floydWarshallPhase%d%s", 2, variantSuffix);
            break;
        case FLOYD_WARSHALL_PHASE_4:
            snprintf(kernelConfig->kernelName, bytes, "floydWarshallPhase%d%s", 4, variantSuffix);
            break;
        case FLOYD_WARSHALL_NO_PHASE:
            snprintf(kernelConfig->kernelName, bytes, "floydWarshall");
            break;
    }
}
/* Configura il kernel dell'algoritmo Floyd-Warshall selezionato, calcola lws e gws in base alla fase dell'algoritmo, alla
sua versione e alla piattaforma su cui viene eseguito e crea il buffer counterOpGlobal, per contare il numero di operazioni
di lettura e scrittura sulla memoria globale */
void configureFloydWarshallWorkSizes(FloydWarshallKernelConfig* const kernelConfig, FloydWarshallGraphParams* const graphParams,
                                     GraphBuffers* const graphBuffers, const CommandLineArgs* const commandLineArgs,
                                     const OpenClResources openClResources, const int version){
    
    char buffer[BUFSIZE];
    size_t lws[2];
    size_t preferredWorkGroupSize;                                    
        
    setFloydWarshallGraphParams(graphParams, commandLineArgs);
    setFloydWarshallKernelNames(kernelConfig, version);

    int numRowsCounterOpGlobal    = graphParams->numVertices;
    FloydWarshallPhase phase      = kernelConfig->phase;
    kernelConfig->kernel          = createKernel(openClResources.program, kernelConfig->kernelName);
    kernelConfig->kernelBandWidth = createKernel(openClResources.programBandWidthTest, kernelConfig->kernelName);

    getDeviceInfo(openClResources.device, CL_DEVICE_NAME, BUFSIZE, buffer, "Errore clGetDeviceInfo CL_DEVICE_NAME\n");
    // Ottiene il multiplo della dimensione consigliata per il work-group
    getKernelWorkGroupInfo(kernelConfig->kernel, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                           sizeof(size_t), &preferredWorkGroupSize, kernelConfig->kernelName,
                           "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
   
    const size_t localWorkSize = round_mul_up(commandLineArgs->lwsIn, preferredWorkGroupSize);
    if(version == 1){
        lws[0]               = localWorkSize;
        lws[1]               = 1;
        kernelConfig->gws[0] = localWorkSize;
        kernelConfig->gws[1] = graphParams->numVertices;
    }
    else if(version != 4){
        lws[0] = FLOYD_WARSHALL_BLOCK_SIZE;
        lws[1] = localWorkSize / FLOYD_WARSHALL_BLOCK_SIZE;
        if(strstr(buffer, "Intel") != NULL){
            lws[0] = localWorkSize / FLOYD_WARSHALL_BLOCK_SIZE;
            lws[1] = FLOYD_WARSHALL_BLOCK_SIZE;
        }
    }
    else{
        lws[0] = 16;
        lws[1] = 16;
    }

    if(phase == FLOYD_WARSHALL_PHASE_4){
        const int maxElementsPerWorkItem = sizeof(cl_uint) * 8;
        if((FLOYD_WARSHALL_BLOCK_SIZE * FLOYD_WARSHALL_BLOCK_SIZE) / (lws[0] * lws[1]) > maxElementsPerWorkItem){
            printf("Errore: ogni work-item non può elaborare più di %d elementi (aumentare il local work size o diminuire il blockSize)\n",
                   maxElementsPerWorkItem);
            exit(1);
        }
        kernelConfig->gws[0]   = lws[0] * (graphParams->numGroup + 1);
        kernelConfig->gws[1]   = lws[1] * (graphParams->numGroup + 1);
        numRowsCounterOpGlobal = (graphParams->numGroup + 1) * (graphParams->numGroup + 1);
    }
    else if(phase == FLOYD_WARSHALL_PHASE_1 || phase == FLOYD_WARSHALL_PHASE_2){
        kernelConfig->gws[0] = lws[0];
        if(phase == FLOYD_WARSHALL_PHASE_1) kernelConfig->gws[1] = lws[1];
        else kernelConfig->gws[1] = lws[1] * graphParams->numGroup;
    }

    kernelConfig->lws[0]        = lws[0];
    kernelConfig->lws[1]        = lws[1];
    kernelConfig->kernelExecute = &kernelConfig->kernelBandWidth;

    if(phase == FLOYD_WARSHALL_NO_PHASE || phase == FLOYD_WARSHALL_PHASE_4){
        const size_t bytesCounterOpGlobal = getAlignedMatrixBytes(openClResources.device, sizeof(cl_uint),
                                                                  &graphParams->numColsCounterOpGlobal, numRowsCounterOpGlobal,
                                                                  (unsigned int) kernelConfig->lws[0] * kernelConfig->lws[1]);
        createBuffer(graphBuffers->handleCounterOpGlobal, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                    bytesCounterOpGlobal, kernelConfig->kernelName, "handleCounterOpGlobal");
    }
}
// Imposta i parametri comuni usati dalle varie implementazioni dell'algoritmo di Bellman-Ford
void setFloydWarshallGraphParams(FloydWarshallGraphParams* const graphParams, const CommandLineArgs* const commandLineArgs){
    
    graphParams->numVertices = commandLineArgs->numVertices;
    graphParams->k = 0;
    graphParams->blockSize = FLOYD_WARSHALL_BLOCK_SIZE;
    graphParams->numGroup = round_mul_up(commandLineArgs->numVertices, graphParams->blockSize) / graphParams->blockSize - 1;
    graphParams->shiftAmount = log2(graphParams->blockSize);

}

/* Imposta l'array di cl_event da usare per l'esecuzione dell'algoritmo parallelo dopo aver testato la banda passante
sia per Bellman-Ford che per Floyd-Warshall (in cui è presente anche la reinizializzazione della matrice delle distanze) */
void setRunBellmanFord(BellmanFordKernelConfig* const kernelConfig, cl_event** const eventBellman, cl_event** const eventReset,
                       cl_event* const eventBellmanFord, cl_event* const eventResetFlag, int* const kernelIteration){

    clWaitForEvents(1, &(*eventBellman)[*kernelIteration]);
    *eventBellman               = eventBellmanFord;
    *eventReset                 = eventResetFlag;
    kernelConfig->kernelExecute = &kernelConfig->kernel;
    kernelConfig->numArguments -= 3;
    *kernelIteration            = 0;
}
void setRunFloydWarshall(FloydWarshallKernelConfig* const kernelConfig, const FloydWarshallGraphParams* const graphParams,
                         GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources, cl_event** const event, cl_event* const eventBandWidth,
                         cl_event* const eventFloydWarshall, cl_uint* arrayEdgeWeight){

    const unsigned int numVertices = commandLineArgs.numVertices;
    const unsigned int numColsDist = graphParams->numColsDist;
    const int k                    = graphParams->k;
    const int printMapUnMap        = commandLineArgs.printMapUnMap;
    const size_t bytesMat          = sizeof(cl_uint) * numVertices * numColsDist;
    const char* const kernelName   = kernelConfig->kernelName;
    
    *event                      = eventFloydWarshall;
    kernelConfig->kernelExecute = &kernelConfig->kernel;
    kernelConfig->numArguments -= 2;

    if(kernelConfig->phase != FLOYD_WARSHALL_NO_PHASE && kernelConfig->phase != FLOYD_WARSHALL_PHASE_4) return;
    cl_uint* arrayDist = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleDist, CL_MAP_WRITE,
                                                     bytesMat, &eventBandWidth[k - 1], kernelName, "handleDist", printMapUnMap);
    if(commandLineArgs.f == NULL){
        arrayEdgeWeight = (cl_uint*) enqueueMapBuffer(openClResources.queue, *graphBuffers->handleEdgeWeight, CL_MAP_READ,
                                                      bytesMat, &eventBandWidth[k - 1], kernelName, "handleEdgeWeight", printMapUnMap);
    }

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numColsDist;
        for(unsigned int j = 0; j < numVertices; j++){
            const unsigned int index = rowOffset + j;
            arrayDist[index] = arrayEdgeWeight[index];
        }
    }

    enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleDist, arrayDist, kernelName, "handleDist", printMapUnMap);
    if(commandLineArgs.f == NULL){
        enqueueUnmapMemObject(openClResources.queue, *graphBuffers->handleEdgeWeight, arrayEdgeWeight, kernelName,
                              "handleEdgeWeight", printMapUnMap);
    }
}

// Restituisce la somma di tutte le operazioni di lettura e scrittura sulla memoria globale effettuate dal kernel 
unsigned long long sumGlobalOpCounters(const cl_mem* const handleCounterOpGlobal, const cl_event* const eventBandWidth,
                                       const cl_command_queue q, const char* const kernelName, const unsigned int numRows,
                                       const unsigned int numMulCols, const unsigned int numCol, const int printMapUnMap){

    const size_t bytes             = sizeof(cl_uint) * numMulCols * numRows;
    cl_uint* arrayCounterOpGlobal  = (cl_uint*) enqueueMapBuffer(q, *handleCounterOpGlobal, CL_MAP_READ, bytes, eventBandWidth,
                                                                 kernelName, "handleCounterOpGlobal", printMapUnMap);
    unsigned long long counterTotOpGlobal = 0;

    for(unsigned int i = 0; i < numRows; i++){
        const unsigned int rowOffset = i * numMulCols;
        for(unsigned int j = 0; j < numCol; j++){
            counterTotOpGlobal += arrayCounterOpGlobal[rowOffset + j];
        }
    }
    enqueueUnmapMemObject(q, *handleCounterOpGlobal, arrayCounterOpGlobal, kernelName, "handleCounterOpGlobal", printMapUnMap);
    
    return counterTotOpGlobal;
}