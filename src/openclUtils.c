#include "../headers/openclUtils.h"

// Crea il kernel
cl_kernel createKernel(cl_program prog, const char* const kernelName){
    cl_int err;
    cl_kernel kernel = clCreateKernel(prog, kernelName, &err);
    ocl_check(err, "Errore nella creazione del kernel %s\n", kernelName);
    return kernel;
}
// Funzione ausiliara per creare un buffer OpenCl
void createBuffer(cl_mem* const handle, const cl_context ctx, const cl_mem_flags flags, const size_t bytes,
                  const char* const kernelName, const char* const handleName){
    
    cl_int err;
    char errorMessage[4096];
    snprintf(errorMessage, sizeof(errorMessage), "Errore clCreateBuffer, Kernel: %s\tHandle: %s\n", kernelName, handleName);
    *handle = clCreateBuffer(ctx, flags, bytes, NULL, &err);
    ocl_check(err, errorMessage);
}

// Mappa un buffer OpenCL restituendo un puntatore alla memoria mappata
void* enqueueMapBuffer(const cl_command_queue q, const cl_mem handle, const cl_map_flags mapFlags, const size_t bytes,
                       const cl_event* const dependencyEvent, const char* const kernelName, const char* const handleName,
                       const int printManUnMap){
    
    cl_int err;
    cl_event event;
    char errorMessage[4096];
    int numDependencyEvent = 1;

    snprintf(errorMessage, sizeof(errorMessage), "Errore clEnqueueMapBuffer, Kernel: %s\tHandle: %s", kernelName, handleName);
    if(dependencyEvent == NULL) numDependencyEvent = 0;

    void* value = clEnqueueMapBuffer(q, handle, CL_TRUE, mapFlags, 0, bytes, numDependencyEvent, dependencyEvent, &event, &err);
    ocl_check(err, errorMessage);
    
    if(printManUnMap){
        char mess[4096];
        snprintf(mess, sizeof(mess), "clEnqueueMapBuffer, Kernel: %s\tHandle: %s\t", kernelName, handleName);
        cl_ulong event_ns = runtime_ns(event);
        double event_ms = event_ns * 1.e-6;
        double event_bw = (double) bytes / event_ns;
	    printf("%s tempo impiegato: %.3f ms %f GB/s \n", mess, event_ms, event_bw);
    }
    return value;
}
// Smappa la regione di memoria precedentemente mappata
void enqueueUnmapMemObject(const cl_command_queue q, const cl_mem handle, void* buffer, const char* const kernelName,
                           const char* const handleName, const int printManUnMap){
    
    cl_event event;
    cl_int err;
    char errorMessage[4096];

    snprintf(errorMessage, sizeof(errorMessage), "Errore clEnqueueUnmapMemObject, Kernel: %s\tHandle: %s", kernelName, handleName);

    err = clEnqueueUnmapMemObject(q, handle, buffer, 0, NULL, &event);
    ocl_check(err, errorMessage);
        
    clWaitForEvents(1, &event);
    
    if(printManUnMap){
        char mess[4096];
        cl_ulong event_ns = runtime_ns(event);
	    double event_ms = event_ns * 1.e-6;
        snprintf(mess, sizeof(mess), "clEnqueueUnmapMemObject, Kernel: %s\tHandle: %s\t", kernelName, handleName);
        printf("%s tempo impiegato: %.3f ms\n", mess, event_ms);
    }
}

// Restituisce informazioni sul device utilizzato per eseguire il kernel
void getDeviceInfo(const cl_device_id d, const cl_device_info name, const size_t size, void* value,
                   const char* const errorMessage){
    
    cl_int err = clGetDeviceInfo(d, name, size, value, NULL);
    ocl_check(err, errorMessage);
}
// Restituisce informazioni sul work-group associato al kernel
void getKernelWorkGroupInfo(const cl_kernel kernel, const cl_device_id d, const cl_kernel_work_group_info name,
                            const size_t size, void* value, const char* const kernelName, const char* const nameGroupInfo){
    
    char errorMessage[4096];
    snprintf(errorMessage, sizeof(errorMessage), "Errore clGetKernelWorkGroupInfo, Kernel: %s\tnameGroupInfo: %s\n", kernelName, nameGroupInfo);
    cl_int err = clGetKernelWorkGroupInfo(kernel, d, name, size, value, NULL);
    ocl_check(err, errorMessage);
}
// Ottiene la dimensione della local memory
cl_ulong getDeviceLocalMem(const cl_device_id device){
    
    cl_ulong localMem;
    char errorMessage[4096];    
    snprintf(errorMessage, sizeof(errorMessage), "Errore clGetDeviceInfo, parametro: CL_DEVICE_LOCAL_MEM_SIZE\n");

    cl_int err = clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(localMem), &localMem, NULL);
    ocl_check(err, errorMessage);

    printf("CL_DEVICE_LOCAL_MEM_SIZE: %llu bytes\n", localMem);
    return localMem;
}
// Ottiene il numero di compute units del dispositivo
cl_uint getDeviceMaxComputeUnits(const cl_device_id device){
    
    cl_uint computeUnits;
    char errorMessage[4096];    
    snprintf(errorMessage, sizeof(errorMessage), "Errore clGetDeviceInfo, param name: CL_DEVICE_MAX_COMPUTE_UNITS\n");

    cl_int err = clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(computeUnits), &computeUnits, NULL);
    ocl_check(err, errorMessage);

    printf("CL_DEVICE_MAX_COMPUTE_UNITS: %u CU\n", computeUnits);
    return computeUnits;
}
/* Restituisce il numero di byte necessari per una matrice di numRows righe e alignedNumCols colonne che 
rappresenta il numero di colonne arrotondato al multiplo richiesto per l'allineamento degli indirizzi */
size_t getAlignedMatrixBytes(const cl_device_id device, const size_t elementSizeBytes, unsigned int* alignedNumCols,
                             const unsigned int numRows, const unsigned int numCols){
    
    cl_uint alignBits;

    // Si recupera l'allineamento minimo richiesto dal dispositivo per gli indirizzi
    getDeviceInfo(device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(alignBits), &alignBits, 
                  "Errore clGetDeviceInfo CL_DEVICE_MEM_BASE_ADDR_ALIGN\n");
                  
    const int alignBytes = alignBits / 8;
    int alignElements = alignBytes / elementSizeBytes;
    if(alignElements < 1) alignElements = 1;
    
    const int numColsDist = round_mul_up(numCols, alignElements);
    *alignedNumCols = numColsDist;
    return elementSizeBytes * numRows * numColsDist;
}

// Alloca l'array di KernelArg di destinazione e copia al suo interno gli elementi dell'array di KernelArg sorgente
void createKernelArgs(const KernelArg* const srcKernelArgs, KernelArg** destKernelArgs, const char* const varName,
                      const char* const funcName, const size_t bytes){

    *destKernelArgs = (KernelArg*) malloc(bytes);
                
    if(*destKernelArgs == NULL){
        printf("Errore malloc richiesta dalla funzione: %s, nome variabile: %s\n", funcName, varName);
        exit(1);
    }
    memcpy(*destKernelArgs, srcKernelArgs, bytes);
}
// Imposta gli argomenti del kernel
void setKernelArgs(const cl_kernel kernel, const KernelArg* const args, const int nArgs, const char* const kernelName){
    
    cl_int err;
    
    for(int i = 0; i < nArgs; i++){

        err =  clSetKernelArg(kernel, i, args[i].bytes, args[i].value);
        ocl_check(err, "Errore nell'argomento kernel: %s parametro: %d nome: %s", kernelName, i + 1, args[i].varName);

    }
}
// Stampa informazioni sull'evento di un kernel
void printKernelPerformance(const ThroughputUnit throughputUnit, const KernelTimingMode kernelTimingMode,
                            const cl_event* const eventStart, const cl_event* const eventEnd, const char* const kernelName,
                            const size_t bytes, const unsigned int numProcessedElements){
    
    cl_ulong eventNs = 0;
    const char* strThroughputUnit;

    switch(kernelTimingMode){
        case TIMING_SINGLE_EVENT:
            const cl_event* const event = (eventEnd) ? eventEnd : eventStart;
            clWaitForEvents(1, event);
            eventNs = runtime_ns(*event);
            break;
        case TIMING_EVENT_RANGE: 
            clWaitForEvents(1, eventEnd);
            eventNs = total_runtime_ns(*eventStart, *eventEnd);
    }

	double eventMs         = eventNs * 1.e-6;
	double eventBw         = (double) bytes / eventNs;
    double eventThroughput = 0;

    switch(throughputUnit){
        case THROUGHPUT_GE:
            strThroughputUnit = "GE/s";
            eventThroughput = (double) numProcessedElements / eventNs;
            break;
        case THROUGHPUT_ME:
            strThroughputUnit = "ME/s";
            eventThroughput = (double) numProcessedElements / (eventMs * 1.e3);
            break;
    }

	printf("%s: %.3f ms %.3f GB/s %.3f %s\n", kernelName, eventMs, eventBw, eventThroughput, strThroughputUnit);
}
void printKernelPerformanceMetrics(const ThroughputUnit throughputUnit, const cl_event* const eventStartBandWidth,
                                   const cl_event* const eventEndBandWidth, const cl_event* const eventStartKernel,
                                   const cl_event* const eventEndKernel, const char* const kernelVersion,
                                   const size_t bytesKernelBandWidth, const size_t bytesKernel, 
                                   const unsigned int numProcessedElements){

    KernelTimingMode kernelTimingMode = TIMING_EVENT_RANGE;
    if(eventStartBandWidth == NULL) kernelTimingMode = TIMING_SINGLE_EVENT;
    
    const size_t bytesKernelVersionBandWidth = strlen(kernelVersion) + strlen(" (Test per la banda)") + 1;
    char* const kernelVersionBandWidth       = malloc(bytesKernelVersionBandWidth);
    
    if(kernelVersionBandWidth == NULL){
        printf("Errore malloc per il kernel version: %s (Test per la banda)", kernelVersion);
        exit(1);
    }
    snprintf(kernelVersionBandWidth, bytesKernelVersionBandWidth, "%s%s", kernelVersion, " (Test per la banda)");

    printKernelPerformance(throughputUnit, kernelTimingMode, eventStartBandWidth, eventEndBandWidth, kernelVersionBandWidth, bytesKernelBandWidth,
                           numProcessedElements);
    free(kernelVersionBandWidth);
    if(eventStartKernel == NULL) kernelTimingMode = TIMING_SINGLE_EVENT;
    else kernelTimingMode = TIMING_EVENT_RANGE;
    printKernelPerformance(throughputUnit, kernelTimingMode, eventStartKernel, eventEndKernel, kernelVersion, bytesKernel,
                           numProcessedElements);
}