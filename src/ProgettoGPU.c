#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../headers/camminiMinimi.h"

#define DENSITY_THRESHOLD 0.45
void cleanupProgramResources(GraphBuffers* const graphBuffers, CommandLineArgs* const commandLineArgs,
                             OpenClResources* const openClResources){
    
    clFinish(openClResources->queue);
    
    if(commandLineArgs->fileName) free(commandLineArgs->fileName);
    if(commandLineArgs->f)        fclose(commandLineArgs->f);

    if(*graphBuffers->handleSrcVertex)            clReleaseMemObject(*graphBuffers->handleSrcVertex);
    if(*graphBuffers->handleDestVertex)           clReleaseMemObject(*graphBuffers->handleDestVertex);
    if(*graphBuffers->handleDestVertexEdgeWeight) clReleaseMemObject(*graphBuffers->handleDestVertexEdgeWeight);
    if(*graphBuffers->handleEdgeWeight)           clReleaseMemObject(*graphBuffers->handleEdgeWeight);
    if(*graphBuffers->handleEdgeOffset)           clReleaseMemObject(*graphBuffers->handleEdgeOffset);
    if(*graphBuffers->handleDist)                 clReleaseMemObject(*graphBuffers->handleDist);
    if(*graphBuffers->handleFlagIn)               clReleaseMemObject(*graphBuffers->handleFlagIn);
    if(*graphBuffers->handleFlagOut)              clReleaseMemObject(*graphBuffers->handleFlagOut);
    if(*graphBuffers->handleCounterOpGlobal)      clReleaseMemObject(*graphBuffers->handleCounterOpGlobal);
    if(*graphBuffers->handleContinue)             clReleaseMemObject(*graphBuffers->handleContinue);

    clReleaseProgram(openClResources->program);
    clReleaseProgram(openClResources->programBandWidthTest);
    clReleaseCommandQueue(openClResources->queue);
    clReleaseContext(openClResources->context);
}
int main(int argc, char* argv[]){

    if(argc < 3){
        printf("Errore: devono essere passati almeno 2 argomenti (numero vertici e numero archi)\n");
        exit(1);
    }
    
    double density;
    size_t maxLocalWorkSize;
    cl_mem handleSrcVertex = NULL, handleDestVertex = NULL, handleDestVertexEdgeWeight = NULL, handleEdgeWeight = NULL, 
           handleEdgeOffset = NULL, handleDist = NULL, handleFlagIn = NULL, handleFlagOut = NULL, handleCounterOpGlobal = NULL,
           handleContinue = NULL;

    GraphBuffers graphBuffers;
    CommandLineArgs commandLineArgs;
    OpenClResources openClResources;
    
    cl_platform_id p                = select_platform();
    cl_device_id d                  = select_device(p);
    cl_context ctx                  = create_context(p, d);
    cl_command_queue q              = create_queue(ctx, d);
    cl_program prog                 = create_program("kernels.ocl", ctx, d);
    cl_program programBandWidthTest = create_program("kernelsBandWidth.ocl", ctx, d);

    openClResources.platform             = p;
    openClResources.device               = d;
    openClResources.context              = ctx;
    openClResources.queue                = q;
    openClResources.program              = prog;
    openClResources.programBandWidthTest = programBandWidthTest;


    graphBuffers.handleSrcVertex            = &handleSrcVertex;
    graphBuffers.handleDestVertex           = &handleDestVertex;
    graphBuffers.handleEdgeWeight           = &handleEdgeWeight;
    graphBuffers.handleDestVertexEdgeWeight = &handleDestVertexEdgeWeight;
    graphBuffers.handleEdgeOffset           = &handleEdgeOffset;
    graphBuffers.handleDist                 = &handleDist;
    graphBuffers.handleFlagIn               = &handleFlagIn;
    graphBuffers.handleFlagOut              = &handleFlagOut;
    graphBuffers.handleCounterOpGlobal      = &handleCounterOpGlobal;
    graphBuffers.handleContinue             = &handleContinue;

    getDeviceInfo(openClResources.device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &maxLocalWorkSize, 
                  "Errore clGetDeviceInfo CL_DEVICE_MAX_WORK_GROUP_SIZE\n");

    if(parseCommandLineArgs(&commandLineArgs, argc, argv, maxLocalWorkSize)){
        cleanupProgramResources(&graphBuffers, &commandLineArgs, &openClResources);
        exit(1);
    }
    srand(time(NULL));

    density = (double) commandLineArgs.numEdges / (commandLineArgs.numVertices * (commandLineArgs.numVertices - 1));

    cl_uint cacheLine;
    cl_ulong cacheSize;
    getDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(cacheSize), &cacheSize,
                  "Errore clGetDeviceInfo CL_DEVICE_GLOBAL_MEM_CACHE_SIZE\n");
    getDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, sizeof(cacheLine), &cacheLine,
                  "Errore clGetDeviceInfo CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE\n");

    printf("\nGlobal memory cache: %.2f KB\nCache line: %u bytes\n", (double)cacheSize / 1024, cacheLine);

    // In base al valore della densità, capiamo se ci conviene usare una matrice o lista di adiacenza
    if((density >= DENSITY_THRESHOLD && commandLineArgs.representationType != 1) || commandLineArgs.representationType == 0){
        
        printf("Il grafo viene rappresentato con la matrice di adiacenza, densita' del grafo: %f\n", density);

        if(argc >= 9 && atoi(argv[8]) == 1) parallelFloydWarshall2Or3Or4(&graphBuffers, commandLineArgs, openClResources, 2);
        else if(argc >= 9 && atoi(argv[8]) == 2) parallelFloydWarshall2Or3Or4(&graphBuffers, commandLineArgs, openClResources, 3);
        else if(argc >= 9 && atoi(argv[8]) == 3) parallelFloydWarshall2Or3Or4(&graphBuffers, commandLineArgs, openClResources, 4);
        else parallelFloydWarshall(&graphBuffers, commandLineArgs, openClResources); 
    }
    else if((density < DENSITY_THRESHOLD && commandLineArgs.representationType != 0) || commandLineArgs.representationType == 1){
        
        printf("Il grafo viene rappresentato tramite CSR, densita' del grafo: %f\n", density);

        if(argc >= 9 && atoi(argv[8]) == 1) parallelBellmanFord2Or3(&graphBuffers, commandLineArgs, openClResources, 2);
        else if(argc >= 9 && atoi(argv[8]) == 2) parallelBellmanFord2Or3(&graphBuffers, commandLineArgs, openClResources, 3);
        else parallelBellmanFord(&graphBuffers, commandLineArgs, openClResources);

    }
    
    cleanupProgramResources(&graphBuffers, &commandLineArgs, &openClResources);

    return 0;
}