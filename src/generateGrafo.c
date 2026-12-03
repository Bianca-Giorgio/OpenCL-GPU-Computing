#include <stdio.h>
#include <limits.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

#include "../headers/ocl_boiler.h"
#include "../headers/openclUtils.h"

#define DEFAULT_FILE "test.txt"

int main(int argc, char* argv[]){
    
    unsigned int numVertices;
    unsigned int numEdges;
    char* fileName = NULL;
    
    if(argc < 3){
        printf("Devono essere passati il numero dei vertici e degli archi\n");
        exit(1);
    }

    numVertices = (unsigned int) strtoul(argv[1], NULL, 10);
    numEdges    = (unsigned int) strtoul(argv[2], NULL, 10);

    if(numVertices > USHRT_MAX + 1){
        printf("Numero di vertici %u supera il massimo consentito %d\n", numVertices, USHRT_MAX + 1);
        return 0;
    }
    const unsigned int maxEdges = numVertices * (numVertices - 1);

    if(numEdges > maxEdges){
        printf("Numero di archi %u > %u\n", numEdges, maxEdges);
        return 0;
    }

    // Si apre un file in modalità scrittura
    if(argc >= 4){
        const size_t byte = strlen(argv[3]) + 1;
        fileName          = (char*) malloc(byte);
        strcpy(fileName, argv[3]);
    }
    else{
        const size_t byte = strlen(DEFAULT_FILE) + 1;
        fileName          = (char*) malloc(byte);
        strcpy(fileName, DEFAULT_FILE);
    }

    FILE* const f = fopen(fileName, "w");
    if(f == NULL){
        printf("Errore apertura file: %s\n", fileName);
        exit(1);
    }
    
    const char* const kernelName = "initGrafoRandom";
    
    cl_platform_id p   = select_platform();
    cl_device_id d     = select_device(p);
    cl_context ctx     = create_context(p, d);
    cl_command_queue q = create_queue(ctx, d);
    cl_program prog    = create_program("kernels.ocl", ctx, d);

    cl_mem handleMatVertDest = NULL, handleMatVert = NULL, handleCounterOpGlobal = NULL;
    cl_event event;
    size_t maxLocalWorkSize;

    // Si recupera il numero massimo di work-item consentiti in un work-group
    getDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &maxLocalWorkSize, 
                  "Errore clGetDeviceInfo CL_DEVICE_MAX_WORK_GROUP_SIZE\n");
    printf("MaxLocalWorkSize: %zu\n", maxLocalWorkSize);

    unsigned int numColsMatVert = 0;
    const size_t bytesMatVert   = getAlignedMatrixBytes(d, sizeof(cl_uint), &numColsMatVert, numVertices, numVertices);
    const size_t bytesCounter   = sizeof(cl_uint) * numVertices;

    createBuffer(&handleMatVertDest, ctx, CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR, bytesMatVert, kernelName, "handleMatVertDest");
    createBuffer(&handleMatVert, ctx, CL_MEM_READ_WRITE, bytesMatVert, kernelName, "handleMatVert");
    createBuffer(&handleCounterOpGlobal, ctx, CL_MEM_READ_WRITE, bytesCounter, kernelName, "handleCounterOpGlobal");

    srand(time(NULL));
    const unsigned int seed = rand();
    printf("Seed: %u\n", seed);

    cl_kernel kernel = createKernel(prog, kernelName);
    
    /* Nel frattempo che il device esegue il kernel initGrafoRandom, lato host si sceglie casualmente il numero di archi di 
    ciascun vertice */
    const size_t lws[] = {maxLocalWorkSize};
    const size_t gws[] = {lws[0] * numVertices};

    KernelArg arg[] = {
        {&handleMatVertDest,     sizeof(cl_mem),  "handleMatVertDest"    },
        {&handleMatVert,         sizeof(cl_mem),  "handleMatVert"        },
        {&handleCounterOpGlobal, sizeof(cl_mem),  "handleCounterOpGlobal"},
        {NULL,                   sizeof(cl_uint), "countEdge"            },
        {&seed,                  sizeof(cl_uint), "seed"                 },
        {&numVertices,           sizeof(cl_uint), "numVertices"          },
        {&numColsMatVert,        sizeof(cl_uint), "numColsMatVert"       },
    };
    setKernelArgs(kernel, arg, sizeof(arg) / sizeof(arg[0]), kernelName);
    cl_int err = clEnqueueNDRangeKernel(q, kernel, 1, NULL, gws, lws, 0, NULL, &event);
    ocl_check(err, "Errore clEnqueueNDRangeKernel: %s\n", kernelName);

    unsigned short* countEdge = (unsigned short*) malloc(sizeof(unsigned short) * numVertices);
    
    if(countEdge == NULL){
        printf("Errore malloc array countEdge\n");
        exit(1);
    }

    for(int i = 0; i < numVertices; i++){
        countEdge[i] = 0;
    }

    int vertSource    = 0;
    int assignedEdges = 0;
    
    while(assignedEdges < numEdges){
        vertSource = rand() % numVertices;
        if(countEdge[vertSource] < numVertices - 1){
            countEdge[vertSource]++;
            assignedEdges++;
        }
    }

    // Si mappa il buffer contenente per ogni vertice sorgente i suoi vertici di destinazione
    cl_uint* matVertDest     = (cl_uint*) enqueueMapBuffer(q, handleMatVertDest, CL_MAP_READ, bytesMatVert, &event, kernelName, "handleMatVertDest", 1);
    cl_uint* counterOpGlobal = (cl_uint*) enqueueMapBuffer(q, handleCounterOpGlobal, CL_MAP_READ, bytesCounter, &event, kernelName, "handleCounterOpGlobal", 1);
    if(handleMatVert != NULL) clReleaseMemObject(handleMatVert);
    /* Si inizializza counterTotOpGlobal a 2 * numVertices * numVertices per conteggiare le scritture iniziali effettuate su
    handleMatVert e le scritture delle destinazioni generate su handleMatDestVertex. L'array counterOpGlobal contiene per
    ogni work-item il numero di operazioni logiche di lettura e scrittura associate alle chiamate atomic_xchg. Si sommano
    quindi i contatori dei work-item per ottenere il numero totale di operazioni fatte sulla global memory */
    unsigned long long counterTotOpGlobal = 2 * numVertices * numVertices;
    for(unsigned int i = 0; i < numVertices; i++){
        counterTotOpGlobal += (counterOpGlobal[i] * lws[0]);
    }
    // Otteniamo il tempo impiegato per eseguire il kernel e il numero di destinazione possibili generate al secondo
    const size_t bytes = sizeof(cl_uint) * counterTotOpGlobal + bytesCounter;
    printKernelPerformance(THROUGHPUT_ME, TIMING_SINGLE_EVENT, NULL, &event, kernelName, bytes, numVertices * numVertices);
    // Scrive la prima riga del file nel formato numero di vertici; numero di archi
    fprintf(f, "%u;%u\n", numVertices, numEdges);

   /* Scrive nelle righe successive tutti gli archi presenti nel grafo con il formato 
   vertice sorgente; vertice di destinazione; peso dell'arco */
    for(unsigned int i = 0; i < numVertices; i++){
        // Ottengo il numero di archi per il vertice i-esimo
        int countEdgeVertSource = countEdge[i];
        const unsigned int rowOffset = i * numColsMatVert;
        for(int j = 0; j < countEdgeVertSource; j++){
            unsigned int vertDest = matVertDest[rowOffset + j];
            // Non vengono considerati gli archi che collegano un vertice a se stesso
            if(i != vertDest) fprintf(f,"%d;%u;%d\n", i, matVertDest[rowOffset + j], rand() % 20 + 1);
            else if(countEdgeVertSource < numVertices) countEdgeVertSource++;

        }
    }
    // Libera le risorse allocate lato host e chiude il file
    if(fileName != NULL) free(fileName);
    free(countEdge);
    fclose(f);
    
    enqueueUnmapMemObject(q, handleMatVertDest, matVertDest, kernelName, "handleMatVertDest", 1);
    clFinish(q);
    
    if(handleMatVertDest != NULL) clReleaseMemObject(handleMatVertDest);
    
    clReleaseProgram(prog);
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
    
    return 0;
}