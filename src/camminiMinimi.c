#include "../headers/camminiMinimi.h"
#include "../headers/verify.h"
#include "../headers/kernelArgs.h"

// Accoda tutti i kernel bellmanFordGPU2 con kFlag diverso
void enqueueBellmanFordKernels(const BellmanFordKernelConfig* const kernelConfig, const OpenClResources openClResources,
                               const BellmanFordGraphParams* const bellmanParams, cl_event** const eventsBellmanFord,
                               cl_event* const eventBellmanFord, cl_event* const dependencyEvent, int* const kFlag,
                               const int itera){

    while(*kFlag < bellmanParams->numFlagsRows){
        if(*kFlag == 0 && *kFlag == bellmanParams->numFlagsRows - 1){
            eventBellmanFord[itera] = callParallelBellmanFord(kernelConfig, openClResources, &dependencyEvent[itera - 1]);                                            
        }
        else if(*kFlag == 0){
            eventsBellmanFord[itera - 1][*kFlag] = callParallelBellmanFord(kernelConfig, openClResources,
                                                                           &dependencyEvent[itera - 1]); 
        }
        else{
            if(*kFlag == bellmanParams->numFlagsRows - 1){
                eventBellmanFord[itera] = callParallelBellmanFord(kernelConfig, openClResources,
                                                                  &eventsBellmanFord[itera - 1][(*kFlag) - 1]); 
            }
            else{
                eventsBellmanFord[itera - 1][*kFlag] = callParallelBellmanFord(kernelConfig, openClResources,
                                                                               &eventsBellmanFord[itera - 1][(*kFlag) - 1]); 
            }
        }
        (*kFlag)++;
    }
}
// Inizializza la matrice delle distanze, imposta i flag e verifica il risultato
void initializeMultipleSource(const GraphBuffers* const graphBuffers, const BellmanFordGraphParams bellmanParams,
                              const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                              cl_event* const eventcallSetFlags, const cl_event* const eventReadFile, cl_event* const eventMulSrc, 
                              const int numElementsSetFlag, const size_t bytesFlag,const  size_t bytesArrayDist){
    
    const int lwsIn                   = commandLineArgs.lwsIn;
    const char kernelNameInitMulSrc[] = "INITIALIZE_MULTIPLE_SOURCE";
    const char kernelNameSetFlag[]    = "setFlags";

    cl_kernel kernelInitMulSrc, kernelSetFlag;
    size_t prefWorkGroupSetFlag, prefWorkGroupInitMulSrc;

    kernelInitMulSrc = createKernel(openClResources.program, kernelNameInitMulSrc);
    kernelSetFlag    = createKernel(openClResources.program, kernelNameSetFlag);
    
    // Ottiene il multiplo della dimensione consigliata per il work-group
    getKernelWorkGroupInfo(kernelSetFlag, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &prefWorkGroupSetFlag, kernelNameSetFlag, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    getKernelWorkGroupInfo(kernelInitMulSrc, openClResources.device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), 
                           &prefWorkGroupInitMulSrc, kernelNameInitMulSrc, "CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE");
    
    *eventcallSetFlags = callSetFlags(graphBuffers, bellmanParams, openClResources, kernelSetFlag, kernelNameSetFlag,
                                      prefWorkGroupSetFlag, lwsIn);             
    const cl_event* dependencyEvents[2] = {eventcallSetFlags, eventReadFile};
    *eventMulSrc = callInitializeMultipleSource(graphBuffers, bellmanParams, openClResources, dependencyEvents,
                                                kernelInitMulSrc, kernelNameInitMulSrc, prefWorkGroupInitMulSrc, lwsIn);
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, eventcallSetFlags, kernelNameSetFlag, bytesFlag * 2,
                           numElementsSetFlag * 2); 
    testInitMulSrc(bellmanParams, commandLineArgs, eventMulSrc, openClResources.queue, *graphBuffers->handleDist,
                   kernelNameInitMulSrc, "handleDist", bytesFlag, bytesArrayDist);
}
// Esegue l'algoritmo Bellman-Ford parallelo su GPU. Prima inizializza il grafo e crea i buffer necessari 
void parallelBellmanFord(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources){
    
    unsigned int numVertices, numEdges;
    int lwsIn, printMapUnMap;

    copyCommandLineArgsToVariables(commandLineArgs, NULL, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, &lwsIn);

    cl_event eventBellmanFord[numVertices], eventBellmanFordBandWidth[numVertices], eventResetFlag[numVertices],
             eventResetFlagBandWidth[numVertices], eventOrderGroupDestVert = NULL;
    cl_event *eventBellman = eventBellmanFordBandWidth, *eventReset = eventResetFlagBandWidth, *eventStart1, *eventStart2;
    cl_uint* continueFlag;
    cl_mem* handleContinue = graphBuffers->handleContinue;
    cl_mem tmpHandle = NULL, handleDestVertexVerify = NULL, handleEdgeWeightVerify = NULL, handleEdgeOffsetVerify = NULL;
    
    BellmanFordGraphParams bellmanParams;
    BellmanFordKernelConfig bellmanConfig;
    GpuToHostGraphData gpuToHostGraphData;
    
    bellmanConfig.kernelName           = NULL;
    bellmanConfig.resetFlag.kernelName = NULL;

    configureBellmanFordWorkSizes(&bellmanConfig, &bellmanParams, graphBuffers, commandLineArgs, openClResources, 1);

    const char* const kernelNameBellmanFord = bellmanConfig.kernelName;
    const char* const kernelNameResetFlag   = bellmanConfig.resetFlag.kernelName;
    
    createBuffer(handleContinue, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, sizeof(cl_uint),
                 kernelNameResetFlag, "handleContinue");

    // Mappa il buffer handleContinue per inizializzare il flag utilizzato per controllare la terminazione dell'algoritmo
    continueFlag = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleContinue, CL_MAP_READ | CL_MAP_WRITE, 
                                               sizeof(cl_uint), NULL, kernelNameResetFlag, "handleContinue", printMapUnMap);
    continueFlag[0] = 0;
    // Rimuove la mappatura del buffer e rende disponibili i dati alla GPU
    enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameResetFlag, "handleContinue", printMapUnMap);
    
    if(commandLineArgs.f == NULL) eventOrderGroupDestVert = initGrafoLista(graphBuffers, &gpuToHostGraphData, commandLineArgs,
                                                                           openClResources, &handleDestVertexVerify,
                                                                           &handleEdgeWeightVerify, &handleEdgeOffsetVerify);
    else eventOrderGroupDestVert = readFileInitGrafo(graphBuffers, &gpuToHostGraphData, commandLineArgs, openClResources, 
                                                     &handleDestVertexVerify, &handleEdgeWeightVerify, &handleEdgeOffsetVerify);
    // Inizializza gli argomenti che verranno passati al kernel
    int i = 0, indexEventBandWidth = 0, numFlagElementsPerRowLocal = 0;
    const int numGroup = round_mul_up(numVertices, 32) / 32;
    createKernelArgBellmanFord(graphBuffers, &bellmanParams, &bellmanConfig, openClResources, &numFlagElementsPerRowLocal,
                               &numGroup, &i, lwsIn);

    const size_t bytesFlag       = sizeof(cl_uint) * bellmanParams.numFlagsRows * numVertices;
    const size_t bytesArrayDist  = sizeof(cl_uint) * bellmanParams.numColsDist * numVertices;
    
    for(int itera = 0; itera < 2; itera++){
        // Inizializza la matrice delle distanze e imposta i flag
        initializeMultipleSource(graphBuffers, bellmanParams, commandLineArgs, openClResources, &eventReset[i],
                                 &eventOrderGroupDestVert, &eventBellman[i], bellmanParams.numFlagsRows * numVertices * 2,
                                 bytesFlag, bytesArrayDist);
        printf("\n");
        i++;
        // Accoda il comando per eseguire il kernel bellmanFordGPU1
        eventBellman[i] = callParallelBellmanFord(&bellmanConfig, openClResources, &eventBellman[i - 1]); 
        i++;

        while(i < numVertices){
            // Scambio gli handle affinché l'output diventi l'input per l'iterazione successiva 
            tmpHandle                    = *graphBuffers->handleFlagIn;
            *graphBuffers->handleFlagIn  = *graphBuffers->handleFlagOut;
            *graphBuffers->handleFlagOut = tmpHandle;
            // Resetta a 0 il nuovo flagOut e controlla se esistono vertici che sono stati modificati 
            eventReset[i - 1] = callResetFlagOut(&bellmanConfig.resetFlag, openClResources, &eventBellman[i - 1]);                                          
            eventBellman[i]   = callParallelBellmanFord(&bellmanConfig, openClResources, &eventReset[i - 1]);
            // Si ottiene il valore impostato dal kernel resetFlagOut, per poter decidere se andare alla successiva iterazione oppure fermarsi
            
            continueFlag = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleContinue, CL_MAP_READ | CL_MAP_WRITE, sizeof(cl_uint), 
                                                       &eventReset[i - 1], kernelNameResetFlag, "handleContinue", printMapUnMap);
            i++;
            if(continueFlag[0] == 0){
                enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameResetFlag, "handleContinue", printMapUnMap);
                break;
            }
            else continueFlag[0] = 0;
            enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameResetFlag, "handleContinue", printMapUnMap);
            continueFlag = NULL;
        }
        i--;
        if(itera == 0){
            indexEventBandWidth = i;
            setRunBellmanFord(&bellmanConfig, &eventBellman, &eventReset, eventBellmanFord, eventResetFlag, &i);
        }
    } 

    const unsigned long long counters = sumGlobalOpCounters(graphBuffers->handleCounterOpGlobal, &eventBellmanFordBandWidth[indexEventBandWidth],
                                                            openClResources.queue, bellmanConfig.kernelName, bellmanConfig.gws / bellmanConfig.lws,
                                                            bellmanParams.numColsCounterOpGlobal, bellmanConfig.lws, commandLineArgs.printMapUnMap);
    cl_ulong orderGroupDestVerNs = 0;
    if(eventOrderGroupDestVert) orderGroupDestVerNs = runtime_ns(eventOrderGroupDestVert);    

    clWaitForEvents(1, &eventBellmanFord[i]);
    
    // Si stampa il tempo impiegato di tutti i kernel eseguiti
    if(commandLineArgs.printEventAlgGPU){
        for(int k = 1; k <= i; k++){
            const cl_ulong bellmanFordNs = runtime_ns(eventBellmanFord[k]);
            const double bellmanFordMs   = bellmanFordNs * 1.e-6;
            printf("%s: %.3f ms\n", kernelNameBellmanFord, bellmanFordMs);
            if(k < i - 1){
                const cl_ulong resetNs = runtime_ns(eventResetFlag[k]);
                const double resetMs   = resetNs * 1.e-6;
                printf("%s: %.3f ms\n", kernelNameResetFlag, resetMs);
            }
        }
    }
    /* Si calcola il tempo totale impiegato dall'algoritmo senza considerare il tempo perso dalla CPU per testare
    l'inizializzazione della matrice delle distanze. Si calcola la quantità di byte letti che, nel caso di BellmanFordGPU1,
    si ottiene moltiplicando il numero di dati letti (counter) per 4 byte e sommando i byte letti dal buffer srcVertex
    (cl_ushort), considerando anche i flag (IN e OUT) impostati nel setFlags, i flagIn impostati in INITIALIZE_MULTIPLE_SOURCE,
    i flagOut impostati a 0 e i flagIn letti nel resetFlagOut1 (questo kernel viene eseguito per i volte) */
    const size_t bytesSetAndResetFlag = bytesFlag * (3 + i * 2);
    const size_t bytesCounter         = sizeof(cl_uint) * counters + sizeof(cl_ushort) * bellmanParams.numFlagsRows * numEdges * i;
    const cl_ulong initializeDataNs   = runtime_ns(eventResetFlag[0]) + runtime_ns(eventBellmanFord[0]);
    const cl_ulong bellmanFordTotNs   = ((i > 1) ? total_runtime_ns(eventBellmanFord[1], eventBellmanFord[i]) : runtime_ns(eventBellmanFord[1]))
                                        + initializeDataNs + orderGroupDestVerNs;  
    
    eventStart1 = (indexEventBandWidth == 1) ? NULL : &eventBellmanFordBandWidth[1];
    eventStart2 = (i == 1) ? NULL : &eventBellmanFord[1];

    printKernelPerformanceMetrics(THROUGHPUT_ME, eventStart1, &eventBellmanFordBandWidth[indexEventBandWidth], eventStart2,
                                  &eventBellmanFord[i], "BellmanFord versione 1",
                                  sizeof(cl_uint) * bellmanConfig.gws * 2 * i + bytesCounter, bytesCounter, numVertices * numVertices); 
    
    testBellmanFord(commandLineArgs, &eventBellmanFord[i], openClResources.queue, *graphBuffers->handleDist,
                    handleEdgeOffsetVerify, NULL, handleDestVertexVerify, handleEdgeWeightVerify, kernelNameBellmanFord,
                    bellmanParams.numColsDist, 0);

    const double bellmanFordTotMs         = bellmanFordTotNs * 1.e-6;
    const double millionElementsPerSecond = (double)(numVertices * numVertices) / (bellmanFordTotMs * 1.e3);
    /* L'espressione sizeof(cl_ushort) * numEdges * 5 + (numVertices + numGroup) * sizeof(cl_uint) rappresenta il numero di
    byte letti e scritti nel kernel orderGroupDestVert */
    printf("%s: %.3f ms (di cui %.3f ms per il kernel orderGroupDestVert, setFlags e INITIALIZE_MULTIPLE_SOURCE) %.3f GB/s %.3f ME/s\n",
           kernelNameBellmanFord, bellmanFordTotMs, (orderGroupDestVerNs + initializeDataNs) * 1.e-6,
           (double)(bytesCounter + bytesArrayDist + bytesSetAndResetFlag + sizeof(cl_ushort) * numEdges * 5 + (numVertices +
           numGroup) * sizeof(cl_uint)) / bellmanFordTotNs, millionElementsPerSecond);

    freeBellmanFordKernelConfig(&bellmanConfig);
}
int parallelBellmanFord2(GraphBuffers* const graphBuffers, const BellmanFordGraphParams* const bellmanParams,
                         const BellmanFordKernelConfig* const kernelConfig, const CommandLineArgs commandLineArgs,
                         const OpenClResources openClResources, cl_event* const eventBellmanFord,
                         cl_event* const eventResetFlag, int* const kFlag, int* const kernelIteration, const int isPrint){
    
    const unsigned int numVertices          = commandLineArgs.numVertices;
    const int printMapUnMap                 = commandLineArgs.printMapUnMap;
    const char* const kernelNameResetFlag   = kernelConfig->resetFlag.kernelName;
    const char* const kernelNameBellmanFord = kernelConfig->kernelName;

    cl_event** event = NULL;
    cl_uint* continueFlag;
    cl_mem tmpHandle = NULL;
    cl_mem * handleContinue = graphBuffers->handleContinue;

    continueFlag = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleContinue, CL_MAP_READ | CL_MAP_WRITE,
                                               sizeof(cl_uint), NULL, kernelNameResetFlag, "handleContinue", printMapUnMap);
    continueFlag[0] = 0;
    enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameResetFlag, "handleContinue", printMapUnMap);
    
    if(bellmanParams->numFlagsRows > 1){
        event = (cl_event**) malloc(sizeof(cl_event*) * (numVertices - 1));
        if(event == NULL){
            printf("Errore malloc per gli eventi  %s\n", kernelNameBellmanFord);
            exit(1);
        }

        for(int l = 0; l < numVertices - 1; l++){
            event[l] = (cl_event*) malloc(sizeof(cl_event) * (bellmanParams->numFlagsRows - 1));
            if(event[l] == NULL){
                printf("Errore malloc per gli eventi  %s\n", kernelNameBellmanFord);
                exit(1);
            }
            for(int j = 0; j < bellmanParams->numFlagsRows - 1; j++){
                event[l][j] = NULL;
            }
        }
    }

    enqueueBellmanFordKernels(kernelConfig, openClResources, bellmanParams, event, eventBellmanFord, eventBellmanFord, kFlag, *kernelIteration + 1);
    clWaitForEvents(1, &eventBellmanFord[*kernelIteration + 1]);
    (*kernelIteration)++;

    while(*kernelIteration < numVertices - 1){
        
        tmpHandle                    = *graphBuffers->handleFlagIn;
        *graphBuffers->handleFlagIn  = *graphBuffers->handleFlagOut;
        *graphBuffers->handleFlagOut = tmpHandle;

        eventResetFlag[*kernelIteration] = callResetFlagOut(&kernelConfig->resetFlag, openClResources,
                                                            &eventBellmanFord[*kernelIteration]);
        
        continueFlag = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleContinue, CL_MAP_READ | CL_MAP_WRITE, sizeof(cl_uint), 
                                                   &eventResetFlag[*kernelIteration], kernelNameResetFlag, "handleContinue",
                                                   printMapUnMap);
        if(continueFlag[0] == 0){
            enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameBellmanFord, "handleContinue", printMapUnMap);
            break;
        }
        else continueFlag[0] = 0;
        enqueueUnmapMemObject(openClResources.queue, *handleContinue, continueFlag, kernelNameBellmanFord, "continueFlag", printMapUnMap);
        continueFlag = NULL;      
        *kFlag = 0;

        enqueueBellmanFordKernels(kernelConfig, openClResources, bellmanParams, event, eventBellmanFord, eventResetFlag, kFlag,
                                  *kernelIteration + 1);
        clWaitForEvents(1, &eventBellmanFord[*kernelIteration + 1]);
        (*kernelIteration)++;
    }

    clWaitForEvents(1, &eventBellmanFord[*kernelIteration]);

    if(isPrint && commandLineArgs.printEventAlgGPU){
        for(int j = 1; j <= *kernelIteration; j++){
            
            *kFlag = 0;
            const double bellmanFordMs = runtime_ms(eventBellmanFord[j]);
            printf("%s: %.3f ms kernel iterazione n: %d (kFlag): %d\n", kernelNameBellmanFord, bellmanFordMs, j - 1, *kFlag);
            
            while(*kFlag < bellmanParams->numFlagsRows - 1){
                const double bellmanFordMs = runtime_ms(event[j - 1][*kFlag]);
                clReleaseEvent(event[j - 1][*kFlag]);
                printf("%s: %.3f ms kernel iterazione n: %d (kFlag): %d\n", kernelNameBellmanFord, bellmanFordMs, j - 1, *kFlag + 1);
                *kFlag = *kFlag + 1;
            }  

            if(j < *kernelIteration - 1){
                const double resetFlagMs = runtime_ms(eventResetFlag[j]);
                printf("%s: %.3f ms iterazione n: %d\n", kernelNameResetFlag, resetFlagMs, j - 1);
            }
        }
    }
    
    if(bellmanParams->numFlagsRows > 1){
        for(int l = 0; l < numVertices - 1; l++){
            free(event[l]);
        }
        free(event);
    }

    return *kernelIteration;
}
int parallelBellmanFord3(GraphBuffers* const graphBuffers, const BellmanFordKernelConfig* const kernelConfig,
                         const CommandLineArgs commandLineArgs, const OpenClResources openClResources,
                         cl_event* const eventBellmanFord, cl_event* const eventResetFlag, int* const kernelIteration,
                         const int itera){

    const unsigned int numVertices = commandLineArgs.numVertices;
    cl_mem tmpHandle               = NULL;

    eventBellmanFord[*kernelIteration + 1] = callParallelBellmanFord(kernelConfig, openClResources, &eventBellmanFord[*kernelIteration]);
    (*kernelIteration) = 2;

    while(*kernelIteration < numVertices){
        
        tmpHandle                    = *graphBuffers->handleFlagIn;
        *graphBuffers->handleFlagIn  = *graphBuffers->handleFlagOut;
        *graphBuffers->handleFlagOut = tmpHandle;

        eventResetFlag[*kernelIteration - 1] = callResetFlagOut(&kernelConfig->resetFlag, openClResources,
                                                                &eventBellmanFord[*kernelIteration - 1]);   
        eventBellmanFord[*kernelIteration]   = callParallelBellmanFord(kernelConfig, openClResources,
                                                                       &eventResetFlag[*kernelIteration - 1]);
        (*kernelIteration)++;
    }
    (*kernelIteration)--;
    clWaitForEvents(1, &eventBellmanFord[numVertices - 1]);

    if(itera && commandLineArgs.printEventAlgGPU){
        for(int i = 1; i < numVertices; i++){
            
            const double bellmanFordMs = runtime_ms(eventBellmanFord[i]);
            printf("%s: %.3f ms kernel iterazione n: %d\n", kernelConfig->kernelName, bellmanFordMs, i - 1);
            
            if(i < numVertices - 1){
                const double resetFlagMs = runtime_ms(eventResetFlag[i]);
                printf("%s: %.3f ms iterazione n: %d\n", kernelConfig->resetFlag.kernelName, resetFlagMs, i - 1);
            }
        }
    }
    return numVertices - 1;
}
// Esegue la seconda versione parallela dell'algoritmo Bellman-Ford su GPU. Prima inizializza il grafo e crea i buffer necessari
void parallelBellmanFord2Or3(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                             const OpenClResources openClResources, const int version){
    
    unsigned int numVertices, numEdges;
    int printMapUnMap;
    FILE* f;

    copyCommandLineArgsToVariables(commandLineArgs, &f, &numVertices, &numEdges, &printMapUnMap, NULL, NULL, NULL);
    
    cl_ulong orderDestVertexNs = 0;

    cl_event eventBellmanFord[numVertices], eventBellmanFordBandWidth[numVertices], eventResetFlag[numVertices],
             eventResetFlagBandWidth[numVertices], eventOrderDestVertex = NULL;
    cl_event *eventBellman = eventBellmanFordBandWidth, *eventReset = eventResetFlagBandWidth, *eventStart1, *eventStart2;
    
    BellmanFordGraphParams bellmanParams;
    BellmanFordKernelConfig bellmanConfig;
    GpuToHostGraphData gpuToHostGraphData;
    
    bellmanConfig.kernelName           = NULL;
    bellmanConfig.resetFlag.kernelName = NULL;

    configureBellmanFordWorkSizes(&bellmanConfig, &bellmanParams, graphBuffers, commandLineArgs, openClResources, version);

    const char* const kernelNameBellmanFord = bellmanConfig.kernelName;
    const size_t bytesFlag                  = sizeof(cl_uint) * bellmanParams.numFlagsRows * numVertices;
    const size_t bytesArrayDist             = sizeof(cl_uint) * bellmanParams.numColsDist * numVertices;
    size_t bytesRWOrderDestVertex           = 0;
    if(f == NULL) initGrafoLista2(graphBuffers, &gpuToHostGraphData, commandLineArgs, openClResources);
    else eventOrderDestVertex = readFileInitGrafo2(graphBuffers, &gpuToHostGraphData, commandLineArgs, openClResources, &bytesRWOrderDestVertex);
    printf("\n");
    
    int i = 1;
    int kernelIteration = 0, indexEventBandWidth = 0;
    if(version == 2){
        int kFlag = 0;
        createBuffer(graphBuffers->handleContinue, openClResources.context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, 
                     sizeof(cl_uint), bellmanConfig.resetFlag.kernelName, "handleContinue");
        createKernelArgBellmanFord2(graphBuffers, &bellmanParams, &bellmanConfig, openClResources, &kFlag, &kernelIteration,
                                    commandLineArgs.lwsIn);
        for(int itera = 0; itera < 2; itera++){
            initializeMultipleSource(graphBuffers, bellmanParams, commandLineArgs, openClResources, &eventReset[0],
                                     &eventOrderDestVertex, &eventBellman[0], bellmanParams.numFlagsRows * numVertices * 2,
                                     bytesFlag, bytesArrayDist);
            printf("\n");
            
            i = parallelBellmanFord2(graphBuffers, &bellmanParams, &bellmanConfig, commandLineArgs, openClResources,
                                     eventBellman, eventReset, &kFlag, &kernelIteration, itera);  
            if(itera == 0){
                indexEventBandWidth = kernelIteration;
                setRunBellmanFord(&bellmanConfig, &eventBellman, &eventReset, eventBellmanFord, eventResetFlag, &kernelIteration);
                kFlag = 0;
            }
        }    
    }
    else if(version == 3){
        
        createKernelArgBellmanFord3(graphBuffers, &bellmanParams, &bellmanConfig, openClResources, &kernelIteration, commandLineArgs.lwsIn);
        for(int itera = 0; itera < 2; itera++){
            // Inizializza la matrice delle distanze e imposta i flag
            initializeMultipleSource(graphBuffers, bellmanParams, commandLineArgs, openClResources, &eventReset[0],
                                     &eventOrderDestVertex, &eventBellman[0], bellmanParams.numFlagsRows * numVertices * 2,
                                     bytesFlag, bytesArrayDist);
            printf("\n");
            i = parallelBellmanFord3(graphBuffers, &bellmanConfig, commandLineArgs, openClResources, eventBellman, eventReset,
                                     &kernelIteration, itera);
            if(itera == 0){
                indexEventBandWidth = kernelIteration;
                setRunBellmanFord(&bellmanConfig, &eventBellman, &eventReset, eventBellmanFord, eventResetFlag, &kernelIteration);
            }
        }
    }
    
    const unsigned long long counters = sumGlobalOpCounters(graphBuffers->handleCounterOpGlobal, &eventBellmanFordBandWidth[indexEventBandWidth],
                                                            openClResources.queue, bellmanConfig.kernelName, bellmanConfig.gws / bellmanConfig.lws,
                                                            bellmanParams.numColsCounterOpGlobal, bellmanConfig.lws, commandLineArgs.printMapUnMap);
    if(eventOrderDestVertex) orderDestVertexNs = runtime_ns(eventOrderDestVertex);    
    
    const size_t minBytes = sizeof(cl_uint) * counters;

    eventStart1 = (indexEventBandWidth == 1) ? NULL : &eventBellmanFordBandWidth[1];
    eventStart2 = (i == 1) ? NULL : &eventBellmanFord[1];

    const size_t bytesKernelVersion = strlen("BellmanFord versione 2") + 1;
    char* const kernelVersion       = malloc(bytesKernelVersion);
    
    if(kernelVersion == NULL){
        printf("Errore malloc kernel version: BellmanFord versione %d", version);
        exit(1);
    }

    snprintf(kernelVersion, bytesKernelVersion, "BellmanFord versione %d", version);
    printKernelPerformanceMetrics(THROUGHPUT_ME, eventStart1, &eventBellmanFordBandWidth[indexEventBandWidth], eventStart2,
                                  &eventBellmanFord[i], kernelVersion, sizeof(cl_uint) * bellmanConfig.gws * i * 2 + minBytes,
                                  minBytes, numVertices * numVertices); 
    free(kernelVersion);
    testBellmanFord(commandLineArgs, &eventBellmanFord[i], openClResources.queue, *graphBuffers->handleDist,
                    *graphBuffers->handleEdgeOffset, *graphBuffers->handleDestVertexEdgeWeight, NULL, NULL,
                    kernelNameBellmanFord, bellmanParams.numColsDist, version);

    size_t bytesSetAndResetFlag = 0;
    if(version == 2)      bytesSetAndResetFlag = bytesFlag * (3 + i * 2);
    else if(version == 3) bytesSetAndResetFlag = bytesFlag * (3 + i);

    cl_ulong initializeDataNs = runtime_ns(eventResetFlag[0]) + runtime_ns(eventBellmanFord[0]);
    cl_ulong bellmanFordTotNs = ((i > 1) ? total_runtime_ns(eventBellmanFord[1], eventBellmanFord[i]) : runtime_ns(eventBellmanFord[1]))
                                + initializeDataNs + orderDestVertexNs;

    double bellmanFordTotMs         = bellmanFordTotNs * 1.e-6;
    double millionElementsPerSecond = (double)(numVertices * numVertices) / (bellmanFordTotMs * 1.e3);
    
    printf("%s: %.3f ms (di cui %.3f ms per il kernel orderByDestVertex, setFlags e INITIALIZE_MULTIPLE_SOURCE) %.3f GB/s %.3f ME/s\n",
           kernelNameBellmanFord, bellmanFordTotMs, (orderDestVertexNs + initializeDataNs) * 1.e-6,
           (double)(minBytes + bytesArrayDist + bytesSetAndResetFlag + bytesRWOrderDestVertex) / bellmanFordTotNs, millionElementsPerSecond);

    freeBellmanFordKernelConfig(&bellmanConfig);
}
// Esegue la prima versione dell'algortimo Floyd-Warshall parallelo su GPU. Prima inizializza il grafo e crea i buffer necessari
void parallelFloydWarshall(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                           const OpenClResources openClResources){

    const unsigned int numVertices = commandLineArgs.numVertices;

    cl_uint* arrayEdgeWeight; 
    cl_event eventKernel[numVertices], eventKernelBandWidth[numVertices];
    cl_event* event = eventKernelBandWidth;
    
    FloydWarshallKernelConfig kernelConfig;
    FloydWarshallGraphParams graphParams;

    kernelConfig.phase      = FLOYD_WARSHALL_NO_PHASE;
    kernelConfig.args       = NULL;
    kernelConfig.kernelName = NULL;
    
    if(commandLineArgs.f == NULL) initGrafoMatrice(graphBuffers, commandLineArgs, openClResources, &arrayEdgeWeight, &graphParams.numColsDist);
    else readFileInitGrafoMat(commandLineArgs, openClResources, graphBuffers->handleDist, &arrayEdgeWeight, &graphParams.numColsDist);
    
    configureFloydWarshallWorkSizes(&kernelConfig, &graphParams, graphBuffers, &commandLineArgs, openClResources, 1);
    createKernelArgFloydWarshall1(graphBuffers, &kernelConfig, &graphParams);
    
    int* kVertex = &graphParams.k;
    for(int itera = 0; itera < 2; itera++){

        *kVertex = 0;
        event[*kVertex] = callFloydWarshall(&kernelConfig, openClResources, NULL);
        *kVertex = *kVertex + 1;

        while(*kVertex < numVertices){ 
            event[*kVertex] = callFloydWarshall(&kernelConfig, openClResources, &event[*kVertex - 1]);
            *kVertex = *kVertex + 1;
        } 

        if(itera == 0){
            clWaitForEvents(1, &eventKernelBandWidth[*kVertex - 1]);
            setRunFloydWarshall(&kernelConfig, &graphParams, graphBuffers, commandLineArgs, openClResources, &event,
                                eventKernelBandWidth, eventKernel, arrayEdgeWeight);

        }
    }
    const unsigned int lws            = kernelConfig.lws[0] * kernelConfig.lws[1];
    const unsigned int numRows        = kernelConfig.gws[0] * kernelConfig.gws[1] / lws;
    const unsigned long long counters = sumGlobalOpCounters(graphBuffers->handleCounterOpGlobal, &eventKernelBandWidth[*kVertex - 1],
                                                            openClResources.queue, kernelConfig.kernelName, numRows,
                                                            graphParams.numColsCounterOpGlobal, lws, commandLineArgs.printMapUnMap);
    clWaitForEvents(1, &eventKernel[*kVertex - 1]);
    if(commandLineArgs.printEventAlgGPU){
        // Stampa la durata di esecuzione di ogni kernel floydWarshall
        for(int i = 0; i < *kVertex; i++){
            const cl_ulong floydWarshallNs = runtime_ns(eventKernel[i]);
            const double floydWarshallMs   = floydWarshallNs * 1.e-6;
            printf("%s: %.3f ms\n", kernelConfig.kernelName, floydWarshallMs);
        }
    }                                            
    /* Si calcola quanti byte sono stati letti/scritti nella memoria globale, tenendo conto che nel kernel per contare le
    operazioni di lettura/scrittura nella memoria globale, vengono effettuate letture/scritture aggiuntive sul buffer
    counterOpGlobal */
    const size_t bytesRWBellmanFord      = sizeof(cl_uint) * counters;
    const size_t bytesRWBellmanBandWidth = bytesRWBellmanFord + sizeof(cl_uint) * (numVertices * kernelConfig.gws[0] * 
                                           kernelConfig.gws[1] * 2);    
    printKernelPerformanceMetrics(THROUGHPUT_ME, &eventKernelBandWidth[0], &eventKernelBandWidth[numVertices - 1],
                                  &eventKernel[0], &eventKernel[numVertices - 1], "floydWarshall versione 1",
                                  bytesRWBellmanBandWidth, bytesRWBellmanFord, numVertices * numVertices); 
    testFloydWarshall(graphBuffers, commandLineArgs, openClResources, &eventKernel[*kVertex - 1], &arrayEdgeWeight,
                      kernelConfig.kernelName, graphParams.numColsDist);
    
    freeFloydWarshallKernelConfig(&kernelConfig);
}
/* Esegue la seconda, terza o quarta versione parallela dell'algoritmo Floyd-Warshall su GPU. Prima inizializza il grafo e 
crea i buffer necessari */
void parallelFloydWarshall2Or3Or4(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                                  const OpenClResources openClResources, const int version){

    const unsigned int numVertices = commandLineArgs.numVertices;
    const FILE* f                  = commandLineArgs.f;
    cl_uint* arrayEdgeWeight; 

    FloydWarshallKernelConfig kernelConfig[3];
    FloydWarshallGraphParams graphParams;
    cl_event eventKernel1[numVertices], eventKernel2[numVertices], eventKernel4[numVertices];
    cl_event eventKernelBandWidth1[numVertices], eventKernelBandWidth2[numVertices], eventKernelBandWidth4[numVertices];
    cl_event *event1, *event2, *event4;

    event1 = eventKernelBandWidth1;
    event2 = eventKernelBandWidth2;
    event4 = eventKernelBandWidth4;

    if((FLOYD_WARSHALL_BLOCK_SIZE == 0 || (FLOYD_WARSHALL_BLOCK_SIZE & (FLOYD_WARSHALL_BLOCK_SIZE - 1)) != 0)){
        printf("Errore FLOYD_WARSHALL_BLOCK_SIZE deve essere una potenza di 2\n");
        exit(1);
    }

    if(f == NULL) initGrafoMatrice(graphBuffers, commandLineArgs, openClResources, &arrayEdgeWeight, &graphParams.numColsDist);
    else readFileInitGrafoMat(commandLineArgs, openClResources, graphBuffers->handleDist, &arrayEdgeWeight, &graphParams.numColsDist);

    for(int i = 0; i < 3; i++){
        kernelConfig[i].phase      = i;
        kernelConfig[i].args       = NULL;
        kernelConfig[i].kernelName = NULL;
        configureFloydWarshallWorkSizes(&kernelConfig[i], &graphParams, graphBuffers, &commandLineArgs, openClResources, version);
    }

    if(version == 2)                      createKernelArgFloydWarshall2(graphBuffers, kernelConfig, &graphParams);
    else if(version == 3 || version == 4) createKernelArgFloydWarshall3Or4(graphBuffers, kernelConfig, &graphParams);
    
    int* const k = &graphParams.k;
    for(int itera = 0; itera < 2; itera++){

        *k         = 0;
        event1[*k] = callFloydWarshall(&kernelConfig[0], openClResources, NULL);
        event2[*k] = callFloydWarshall(&kernelConfig[1], openClResources, &event1[*k]);
        event4[*k] = callFloydWarshall(&kernelConfig[2], openClResources, &event2[*k]);
        int start  = FLOYD_WARSHALL_BLOCK_SIZE;
        (*k)++;

        while(start < numVertices){
            event1[*k] = callFloydWarshall(&kernelConfig[0], openClResources, &event4[*k - 1]);
            event2[*k] = callFloydWarshall(&kernelConfig[1], openClResources, &event1[*k]);
            event4[*k] = callFloydWarshall(&kernelConfig[2], openClResources, &event2[*k]);
            start     += FLOYD_WARSHALL_BLOCK_SIZE;
            (*k)++;
        }
        if(itera == 0){
            clWaitForEvents(1, &eventKernelBandWidth4[*k - 1]);
            setRunFloydWarshall(&kernelConfig[0], &graphParams, graphBuffers, commandLineArgs, openClResources, &event1,
                                eventKernelBandWidth1, eventKernel1, arrayEdgeWeight);
            setRunFloydWarshall(&kernelConfig[1], &graphParams, graphBuffers, commandLineArgs, openClResources, &event2,
                                eventKernelBandWidth2, eventKernel2, arrayEdgeWeight);
            setRunFloydWarshall(&kernelConfig[2], &graphParams, graphBuffers, commandLineArgs, openClResources, &event4,
                                eventKernelBandWidth4, eventKernel4, arrayEdgeWeight);
        }
    }

    const unsigned int lws            = kernelConfig[2].lws[0] * kernelConfig[2].lws[1];
    const unsigned int numRows        = kernelConfig[2].gws[0] * kernelConfig[2].gws[1] / lws;
    const unsigned long long counters = sumGlobalOpCounters(graphBuffers->handleCounterOpGlobal, &eventKernelBandWidth4[*k - 1],
                                                            openClResources.queue, kernelConfig[2].kernelName, numRows,
                                                            graphParams.numColsCounterOpGlobal, lws, commandLineArgs.printMapUnMap);
   
    clWaitForEvents(1, &eventKernel4[*k - 1]);

    if(commandLineArgs.printEventAlgGPU){
        for(int i = 0; i < *k; i++){
            const cl_ulong floydWarshallNs = runtime_ns(eventKernel1[i]);
            const double floydWarshallMs   = floydWarshallNs * 1.e-6;
            printf("%s: %.3f ms\n", kernelConfig[0].kernelName, floydWarshallMs);
        }
        for(int i = 0; i < *k; i++){
            const cl_ulong floydWarshallNs2 = runtime_ns(eventKernel2[i]);
            const double floydWarshallMs2   = floydWarshallNs2 * 1.e-6;
            printf("%s: %.3f ms\n", kernelConfig[1].kernelName, floydWarshallMs2);
        }
        for(int i = 0; i < *k; i++){
            const cl_ulong floydWarshallNs4 = runtime_ns(eventKernel4[i]);
            const double floydWarshallMs4   = floydWarshallNs4 * 1.e-6;
            printf("%s: %.3f ms\n", kernelConfig[2].kernelName, floydWarshallMs4);
        }
    }  
    
    /* Si calcola quanti byte sono stati letti/scritti nella memoria globale, tenendo conto che nel kernel per contare le
    operazioni di lettura/scrittura nella memoria globale, vengono effettuate letture/scritture aggiuntive sul buffer
    counterOpGlobal */
    const size_t bytesRWBellmanFord      = sizeof(cl_uint) * counters;
    const size_t bytesRWBellmanBandWidth = bytesRWBellmanFord + sizeof(cl_uint) * (*k * (kernelConfig[0].gws[0] * 
                                           kernelConfig[0].gws[1] + kernelConfig[1].gws[0] * kernelConfig[1].gws[1] + 
                                           kernelConfig[2].gws[0] * kernelConfig[2].gws[1]) * 2);
    const size_t bytesKernelVersion      = strlen("floydWarshall versione 2") + 1;
    char* const kernelVersion            = malloc(bytesKernelVersion);
    
    if(kernelVersion == NULL){
        printf("Errore malloc kernel version: floydWarshall versione %d", version);
        exit(1);
    }

    snprintf(kernelVersion, bytesKernelVersion, "floydWarshall versione %d", version);
    printKernelPerformanceMetrics(THROUGHPUT_ME, &eventKernelBandWidth4[0], &eventKernelBandWidth4[*k - 1],
                                  &eventKernel4[0], &eventKernel4[*k - 1], kernelVersion,
                                  bytesRWBellmanBandWidth, bytesRWBellmanFord, numVertices * numVertices);
    free(kernelVersion);
    testFloydWarshall(graphBuffers, commandLineArgs, openClResources, &eventKernel4[*k - 1], &arrayEdgeWeight,
                      kernelConfig[0].kernelName, graphParams.numColsDist);

    freeFloydWarshallKernelConfig(&kernelConfig[0]);
    freeFloydWarshallKernelConfig(&kernelConfig[1]);
    freeFloydWarshallKernelConfig(&kernelConfig[2]);
}
// Funzioni usate per rilasciare la memoria allocata dinamicamente con malloc
void freeBellmanFordKernelConfig(BellmanFordKernelConfig* const kernelConfig){
    free(kernelConfig->args);
    free(kernelConfig->kernelName);
    free(kernelConfig->resetFlag.args);
    free(kernelConfig->resetFlag.kernelName);
}
void freeFloydWarshallKernelConfig(FloydWarshallKernelConfig* const kernelConfig){
    free(kernelConfig->args);
    free(kernelConfig->kernelName);
}