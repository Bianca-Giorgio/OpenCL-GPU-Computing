#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <time.h>

#include "../headers/verify.h"
#include "../headers/dijkstra.h"

// Verifica che il grafo sia stato inizializzato correttamente
void verifyInitLista(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                     const unsigned int* const arrayEdgeOffset, const unsigned int numVertices, const unsigned int numEdges,
                     int numEdgesPerVertex, int extraEdgesZoneEnd){
    
    unsigned short currentSrcVertex = 0;
    unsigned short lastSrcVertex    = -1;
    int numEdgesExtra               = 0;
    unsigned int start              = 0;
    unsigned int expectedOffset     = 0;
    unsigned int end                = 0;

    if(extraEdgesZoneEnd > 0) numEdgesPerVertex++;

    int* arrayDestVertexCopy = (int*) malloc(sizeof(int) * numEdgesPerVertex);
    if(arrayDestVertexCopy == NULL){
        printf("Errore malloc per arrayDestVertexCopy\n");
        exit(1);
    }
    reset(arrayDestVertexCopy, numEdgesPerVertex);
    
    for(unsigned int i = 0; i < numVertices; i++){
        // Recupera l'offset iniziale e quello finale
        start = arrayEdgeOffset[i];
        end   = arrayEdgeOffset[i + 1];

        // Se l'offset corrente appartiene al primo vertice senza archi extra
        if(start >= extraEdgesZoneEnd && extraEdgesZoneEnd > 0){
            numEdgesPerVertex--;
            extraEdgesZoneEnd = 0;
            numEdgesExtra = numEdges % numVertices;
        }
        // Calcola l'offset atteso per poterlo verificare con quello letto
        expectedOffset = numEdgesPerVertex * i + numEdgesExtra;
        
        if(start != expectedOffset){
            printf("Errore offset letto: %u \toffset corretto: %u\n", start, expectedOffset);
            exit(1);
        }

        for(unsigned int j = start; j < end; j++){
            // Controlla che il peso sia compreso tra 1 e 20
            checkEdgeWeight(arrayEdgeWeight[j], j);
            
            lastSrcVertex    = currentSrcVertex;
            currentSrcVertex = i;
            // Si controlla i vertici di destinazione
            if(lastSrcVertex != currentSrcVertex) checkDestVertex(arrayDestVertexCopy, arrayDestVertex[j], j, numEdgesPerVertex, 1, currentSrcVertex,  numVertices, numEdgesExtra);
            else checkDestVertex(arrayDestVertexCopy, arrayDestVertex[j], j, numEdgesPerVertex, 0, currentSrcVertex,  numVertices, numEdgesExtra);
    
        }
    }
    // Si controlla se l'ultimo offset è stato inizializzato a numEdges
    if(arrayEdgeOffset[numVertices] != numEdges){
        printf("Errore offset letto: %u \toffset corretto: %u\n", arrayEdgeOffset[numVertices], numEdges);
        exit(1);
    }

    free(arrayDestVertexCopy);
}
// Prende l'array di tipo cl_ushort2, crea e inizializza in 2 array separati e richiama verifyInitLista
void verifyInitLista2(const cl_ushort2* const arrayDestVertexEdgeWeight, const unsigned int* const arrayEdgeOffset, 
                      const unsigned int numVertices, const unsigned int numEdges, const int numEdgesPerVertex,
                      const int extraEdgesZoneEnd){

    unsigned short* arrayDestVertex = (unsigned short*) malloc(sizeof(unsigned short) * numEdges);
    unsigned short* arrayEdgeWeight = (unsigned short*) malloc(sizeof(unsigned short) * numEdges);
    
    if(arrayDestVertex == NULL || arrayEdgeWeight == NULL){
        printf("Errore malloc per arrayDestVertex o per arrayEdgeWeight\n");
        exit(1);
    }

    for(unsigned int i = 0; i < numEdges; i++){
        arrayDestVertex[i] = arrayDestVertexEdgeWeight[i].s0;
        arrayEdgeWeight[i] = arrayDestVertexEdgeWeight[i].s1;
    }
    
    verifyInitLista(arrayDestVertex, arrayEdgeWeight, arrayEdgeOffset, numVertices, numEdges, numEdgesPerVertex, extraEdgesZoneEnd);

    free(arrayDestVertex);
    free(arrayEdgeWeight);
}
// Verifica l'inizializzazione della matrice delle distanze
void verifyInitMatrix(const InitGraphParams initGraphParams, const unsigned int* const mat, const unsigned int numCols){

    const unsigned int numVertices = initGraphParams.numVertices;
    int numEdgesPerVertex          = initGraphParams.numEdgesPerVertex;
    int numEdgesExtra              = initGraphParams.numEdgesExtra;

    if(numEdgesExtra > 0) numEdgesPerVertex++;

    for(unsigned int i = 0; i < numVertices; i++){
        
        if(i >= numEdgesExtra && numEdgesExtra > 0){
            numEdgesPerVertex--;
            numEdgesExtra = 0;
        }

        const int minJ               = i + 1;
        const int maxJ               = i + numEdgesPerVertex + 1;
        const unsigned int rowOffset = i * numCols;

        for(unsigned int j = 0; j < numVertices; j++){
            const unsigned int edgeWeight = mat[rowOffset + j];
            if(j == i && edgeWeight != 0){
                printf("Errore matrice delle distanze (%u, %u), il peso dell'arco è != da 0\n", i, j);
                exit(1);
            } 
            if(i != j && ((j >= minJ && j < maxJ) || (maxJ >=  numVertices && j < numEdgesPerVertex - ( numVertices - (i + 1))))){
                if(edgeWeight < 1 || edgeWeight > 20){
                    printf("Errore matrice delle distanze (%u, %u) = %u (deve essere compreso tra [1,20])\n", i, j, edgeWeight);
                    exit(1);
                }
            } 
            else if(i != j && edgeWeight != INT_MAX){
                printf("Errore matrice delle distanze (%u, %u) = %u deve essere = a %d\n", i, j, edgeWeight, INT_MAX);
                exit(1);
            }

        }
    }
}

// Controlla se il peso dell'arco e nel range [1,20]
void checkEdgeWeight(const unsigned short value, const unsigned int edge){
    
    if(value < 1 || value > 20){
        
        printf("Errore arco n: %u \tvalore: %hu \tNon rientra nel range[1, 20]\n", edge, value);
        exit(1);
    
    }

}
// Verifica che il vertice di destinazione dell'arco sia corretto e che non esistano archi duplicati
void checkDestVertex(int* const arrayDestVertex, const unsigned short dest, const unsigned int idEdge,
                     const int numEdgesPerVertex, const int resetArray, const unsigned short srcVert,
                     const unsigned int numVertices, const int numEdgesExtra){

    // Se è impostato il reset significa che rispetto alla chiamata precedente è cambiato il vertice sorgente
    if(resetArray == 1) reset(arrayDestVertex, numEdgesPerVertex);
    // Si calcola il vertice di destinazione attesso
    unsigned short expectedDestVertex = (srcVert + ((idEdge - numEdgesExtra) % numEdgesPerVertex) + 1) %  numVertices;

    if(dest >= numVertices || srcVert >= numVertices || dest != expectedDestVertex || 
       checkDuplicateEdges(arrayDestVertex, srcVert, dest, numEdgesPerVertex) == 1){

        printf("Errore arco n: %u \t(%hu, %hu) valore atteso del vertice di destinazione: %hu\n", idEdge + 1, srcVert, dest, expectedDestVertex);
        exit(1);
    }
}
// Controlla che un vertice sorgente non abbia archi duplicati verso lo stesso vertice destinazione
int checkDuplicateEdges(int* const arrayDestVertex, const unsigned short srcVert, const unsigned short dest,
                        const int numEdgesPerVertex){

    int test = 0;
    int i    = 0;
    
    while(i < numEdgesPerVertex){
        const int destVertex = arrayDestVertex[i];
        
        if(destVertex == -1) break;
        if(destVertex == dest){
            printf("Errore arco duplicato (%hu, %hu)\n", srcVert, dest);
            test = 1;
            break;
        }

        i++;
    }
    // Se non c'è nessun arco uguale allora viene aggiunta la nuova destinazione
    if(test == 0 && i < numEdgesPerVertex) arrayDestVertex[i] = dest;
    return test;
}
// Inizializza l'array delle destinazioni a -1 per indicare celle vuote
void reset(int* const arrayDestVertex, const int numEdgesPerVertex){
    for(int i = 0; i < numEdgesPerVertex; i++){
        arrayDestVertex[i] = -1;
    }
}
/* Esegue l'algoritmo Insertion-Sort su tutti gli archi del vertice sorgente i-esimo, ordinandoli in modo crescente sul vertice
di destinazione */
void orderDestVertex(cl_ushort2** const verificationData, cl_ushort2** const arrayDestVertexEdgeWeight,
                     cl_uint** const arrayEdgeOffset, const unsigned int numVertices){
    
    for(unsigned int i = 0; i < numVertices; i++){
        
        const unsigned int startEdge = (*arrayEdgeOffset)[i];
        const unsigned int count     = (*arrayEdgeOffset)[i + 1] - startEdge;
        verificationData[i]          = (cl_ushort2*) malloc(sizeof(cl_ushort2) * count);
        
        if(verificationData[i] == NULL){
            printf("Errore malloc verificationData\n");
            exit(1);
        }
        for(unsigned int j = 0; j < count; j++){
            verificationData[i][j] = (*arrayDestVertexEdgeWeight)[j + startEdge];
        }
    }
    
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    
    for(unsigned int i = 0; i < numVertices; i++){
        
        const unsigned int startEdge = (*arrayEdgeOffset)[i];
        const unsigned int count     = (*arrayEdgeOffset)[i + 1] - startEdge;
        
        for(int j = 1; j < count; j++){
            cl_ushort2 destWeight = verificationData[i][j];
            int k = j - 1;
            while(k >= 0 && verificationData[i][k].s0 > destWeight.s0){
                verificationData[i][k + 1] = verificationData[i][k];
                k--;
            }
            verificationData[i][k + 1] = destWeight;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    double executionTime = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Tempo impiegato per l'algoritmo Insertion-Sort: %.6f s\n", executionTime);
}
// Verifica il risultato dell'algoritmo Insertion-Sort parallelo
void verifyOrderDestVertex(cl_ushort2** const verificationData, cl_ushort2** const arrayDestVertexEdgeWeight,
                           cl_uint** const arrayEdgeOffset, const unsigned int numVertices){
    
    for(unsigned int i = 0; i < numVertices; i++){
        
        const unsigned int end   = (*arrayEdgeOffset)[i + 1];
        const unsigned int start = (*arrayEdgeOffset)[i];
        int k                    = 0;

        for(unsigned int j = start; j < end; j++){
            if(verificationData[i][k].s0 != (*arrayDestVertexEdgeWeight)[j].s0 || verificationData[i][k].s1 != (*arrayDestVertexEdgeWeight)[j].s1){
                printf("Errore nell'ordinamento degli archi del vertice sorgente %u: vertice di destinazione %hu (CPU) != %hu (GPU) oppure peso %hu (CPU) != %hu (GPU), arco: %d\n",
                        i, verificationData[i][k].s0, (*arrayDestVertexEdgeWeight)[j].s0, verificationData[i][k].s1, (*arrayDestVertexEdgeWeight)[j].s1, k);
                exit(1);
            }
            k++;   
        }
    }
}
// Verifica l'ordinamento dei vertici di destinazioni in gruppi di 32 vertici
void verifyGroupedDestVertices(const cl_ushort* const arrayDestVertex, const cl_uint* const arrayEdgeOffset, const int numGroup){
    
    for(int i = 0; i < numGroup; i++){
        
        const int limitInf       = i * 32;
        const int limitSup       = limitInf + 32;
        const unsigned int start = arrayEdgeOffset[i];
        const unsigned int end   = arrayEdgeOffset[i + 1];
        
        for(unsigned int j = start; j < end; j++){
            if(arrayDestVertex[j] < limitInf || arrayDestVertex[j] >= limitSup){
                printf("Errore: il vertice di destinazione %hu non appartiene all'intervallo [%d, %d)\n" ,arrayDestVertex[j], limitInf, limitSup);
                exit(1);
            }
        }
    }
}

// Verifica l'inizializzazione della matrice delle distanze 
void checkInitializeMultipleSource(const unsigned int* const dist, const char* const kernelName, const unsigned int numVertices,
                                   const unsigned int numCols){
    int test = 0;
    unsigned int pathWeight;
    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int j = 0; j < numVertices; j++){
            pathWeight = dist[rowOffset + j];
            
            if(i != j && pathWeight != INT_MAX) test = 1;
            else if(i == j && pathWeight != 0) test = 1;

            if(test == 1){
                printf("Errore kernel: %s \tdist[%u][%u] = %u\n", kernelName, i, j, pathWeight);
                exit(1);
            }
            
        }
    }
}

// Verifica la correttezza dei cammini minimi calcolati sulla GPU confrontandoli con quelli ottenuti eseguendo l'algoritmo di Dijkstra per ogni possibile vertice sorgente
void checkShortestPaths(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                        const unsigned int* const arrayEdgeOffset, const unsigned int* const dist, const unsigned int numVertices,
                        const unsigned int numCols){

    Grafo g;
    g.dist = (unsigned int*) malloc(sizeof(unsigned int) * numVertices * numCols);
    
    if(g.dist == NULL){
        printf("Errore malloc matrice delle distanze\n");
        exit(1);
    }

    g.destVertex  = arrayDestVertex;
    g.edgeWeights = arrayEdgeWeight;
    g.edgeOffset  = arrayEdgeOffset;
    g.numVertices =  numVertices;
    g.numCols     = numCols;
    
    // Calcolo il tempo impiegato da Dijkstra
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for(unsigned short i = 0; i < numVertices; i++){
        dijkstra(&g, i);
    }
    
    clock_gettime(CLOCK_MONOTONIC, &end);
    double executionTime = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Tempo impiegato dall'algoritmo Dijkstra (su tutte le sorgenti): %.6f s\n", executionTime);
    
    // Verifica se il risultato dell'algoritmo parallelo coincide con quello seriale
    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;        
        for(unsigned int j = 0; j < numVertices; j++){    
            const unsigned int index = rowOffset + j; 
            if(dist[index] != g.dist[index]){
                printf("Errore dist[%u][%u] = %u, valore corretto dist[%u][%u] = %u\n", i, j, dist[index], i, j, g.dist[index]);
                exit(1);
            }
        }
    }
    free(g.dist);
}
// Verifica la correttezza dei cammini minimi calcolati sulla GPU confrontandoli con quelli ottenuti eseguendo l'algoritmo di Bellman-Ford per ogni possibile vertice sorgente
void checkBellmanFord(const unsigned short* const arrayDestVertex, const unsigned short* const arrayEdgeWeight, 
                      const unsigned int* const arrayEdgeOffset, const unsigned int* const dist, const unsigned int numVertices, 
                      const unsigned int numCols){
    
    unsigned int* verifiedDist = (unsigned int*) malloc(sizeof(unsigned int) * numVertices * numCols);
    if(verifiedDist == NULL){
        printf("Errore malloc matrice delle distanze\n");
        exit(1);
    }

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    
    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int j = 0; j < numVertices; j++){
            
            if(i == j) verifiedDist[rowOffset + j] = 0;
            else verifiedDist[rowOffset + j] = INT_MAX;            
        }

    }

    unsigned int pathWeight   = INT_MAX;
    unsigned short edgeWeight = USHRT_MAX;
    unsigned short destVertex = 0;

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int repeat = 0; repeat < numVertices - 1; repeat++){
            for(unsigned int j = 0; j < numVertices; j++){
                for(unsigned int k = arrayEdgeOffset[j]; k < arrayEdgeOffset[j + 1]; k++){
                    
                    edgeWeight = arrayEdgeWeight[k];
                    destVertex = arrayDestVertex[k];
                    pathWeight = verifiedDist[rowOffset + j];

                    if(pathWeight != INT_MAX && edgeWeight != USHRT_MAX && edgeWeight + pathWeight < verifiedDist[rowOffset + destVertex]){
                        verifiedDist[rowOffset + destVertex] = edgeWeight + pathWeight;
                    }

                }
            }
        }
    }
    
    clock_gettime(CLOCK_MONOTONIC, &end);
    double executionTime = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Tempo impiegato dall'algoritmo Bellman-Ford: %.6f s\n", executionTime);

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int j = 0; j < numVertices; j++){
            if(dist[rowOffset + j] != verifiedDist[rowOffset + j]){
                printf("Errore: dist[%u][%u] = %u valore corretto dist[%u][%u] = %u", i, j, dist[rowOffset + j], i, j, verifiedDist[rowOffset + j]);
                exit(1);
            }
        }
    }

    free(verifiedDist);
}
// Verifica la correttezza dei cammini minimi calcolati sulla GPU confrontandoli con quelli ottenuti eseguendo l'algoritmo di Floyd-Warshall per ogni possibile vertice sorgente
void checkFloydWarshall(const unsigned int* const matDist, const unsigned int* const edgeWeight,
                        const unsigned int numVertices, const unsigned int numCols){
    
    unsigned int* verifiedDist = (unsigned int*) malloc(sizeof(unsigned int) *  numVertices * numCols);
    if(verifiedDist == NULL){
        printf("Errore malloc matrice delle distanze\n");
        exit(1);
    }

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int j = 0; j < numVertices; j++){
            verifiedDist[rowOffset + j] = edgeWeight[rowOffset + j];
        }
    }

    for(unsigned int k = 0; k < numVertices; k++){
        const unsigned int rowOffsetK = k * numCols;
        for(unsigned int i = 0; i < numVertices; i++){
            const unsigned int rowOffsetI = i * numCols;
            for(unsigned int j = 0; j < numVertices; j++){

                const unsigned int pathWeightIK = verifiedDist[rowOffsetI + k];
                const unsigned int pathWeightKJ = verifiedDist[rowOffsetK + j];
                const unsigned int newDist      = pathWeightIK + pathWeightKJ;

                if(pathWeightIK != INT_MAX && pathWeightKJ != INT_MAX && newDist < verifiedDist[rowOffsetI + j]){
                    verifiedDist[rowOffsetI + j] = newDist;
                }
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    double executionTime = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Tempo impiegato dall'algoritmo Floyd-Warshall: %.6f s\n", executionTime);

    for(unsigned int i = 0; i < numVertices; i++){
        const unsigned int rowOffset = i * numCols;
        for(unsigned int j = 0; j < numVertices; j++){
            if(verifiedDist[rowOffset + j] != matDist[rowOffset + j]){
                printf("Errore dist[%u][%u] = %u valore corretto dist[%u][%u] = %u\n", i, j, matDist[rowOffset + j], verifiedDist[rowOffset + j]);
                exit(1);
            }
        }
    }

    free(verifiedDist);
}

// Verifica se l'inizializzazione della matrice è avvenuta correttamente
void testInitMulSrc(const BellmanFordGraphParams bellmanParams, const CommandLineArgs commandLineArgs,
                    const cl_event* const dependencyEvent, const cl_command_queue q, const cl_mem handleDist,
                    const char* const kernelName, const char* const handleName, const size_t bytesFlag, const size_t bytesArrayDist){
    
    const unsigned int numVertices      = bellmanParams.numVertices;
    const unsigned int numValidElements = numVertices * numVertices;
  
    if(commandLineArgs.testOutput){
        cl_uint* arrayDist = (cl_uint*) enqueueMapBuffer(q, handleDist, CL_MAP_READ, bytesArrayDist, dependencyEvent,
                                                         kernelName, handleName, commandLineArgs.printMapUnMap);
        checkInitializeMultipleSource(arrayDist, kernelName, numVertices, bellmanParams.numColsDist);
        enqueueUnmapMemObject(q, handleDist, arrayDist, kernelName, handleName, commandLineArgs.printMapUnMap);
    }
    printKernelPerformance(THROUGHPUT_GE, TIMING_SINGLE_EVENT, NULL, dependencyEvent, kernelName, sizeof(cl_uint) * numValidElements + bytesFlag,
                           numValidElements + bellmanParams.numFlagsRows * numVertices);
}
void testBellmanFord(const CommandLineArgs commandLineArgs, const cl_event* const event,  const cl_command_queue q,
                     const cl_mem handleDist, const cl_mem handleEdgeOffset, const cl_mem handleDestVertexEdgeWeight,
                     const cl_mem handleDestVertex, const cl_mem handleEdgeWeight, const char* const kernelName,
                     const unsigned int numColsDist, const int version){

    if(commandLineArgs.testOutput){
        
        const unsigned int numVertices = commandLineArgs.numVertices;
        const unsigned int numEdges    = commandLineArgs.numEdges;
        const int printMapUnMap        = commandLineArgs.printMapUnMap;

        cl_ushort* arrayDestVertex;
        cl_ushort* arrayEdgeWeight;
        cl_uint* arrayDist = (cl_uint*) enqueueMapBuffer(q, handleDist, CL_MAP_READ, sizeof(cl_uint) * numVertices * numColsDist, 
                                                         event, kernelName, "handleDist", printMapUnMap);                                
        cl_uint* arrayEdgeOffset = (cl_uint*) enqueueMapBuffer(q, handleEdgeOffset, CL_MAP_READ, sizeof(cl_uint) * (numVertices + 1),
                                                               event, kernelName, "handleEdgeOffset", printMapUnMap);
        if(version != 0){
            cl_ushort2* arrayDestVertexEdgeWeight = (cl_ushort2*) enqueueMapBuffer(q, handleDestVertexEdgeWeight, CL_MAP_READ,
                                                                                   sizeof(cl_ushort2) * numEdges, event, kernelName,
                                                                                   "handleDestVertexEdgeWeight", printMapUnMap);
            arrayDestVertex = (cl_ushort*) malloc(sizeof(cl_ushort) * numEdges);
            arrayEdgeWeight = (cl_ushort*) malloc(sizeof(cl_ushort) * numEdges);

            if(arrayDestVertex == NULL || arrayEdgeWeight == NULL){
                printf("Errore malloc arrayDestVertex oppure arrayEdgeWeight, per la verifica dei cammini minimi\n");
                exit(1);
            }
            for(unsigned int l = 0; l < numEdges; l++){
                arrayDestVertex[l] = arrayDestVertexEdgeWeight[l].s0;
                arrayEdgeWeight[l] = arrayDestVertexEdgeWeight[l].s1;
            }

            enqueueUnmapMemObject(q, handleDestVertexEdgeWeight, arrayDestVertexEdgeWeight, kernelName,
                                  "handleDestVertexEdgeWeight", printMapUnMap);
            checkShortestPaths(arrayDestVertex, arrayEdgeWeight, arrayEdgeOffset, arrayDist, numVertices, numColsDist);
            //checkBellmanFord(arrayDestVertex, arrayEdgeWeight, arrayEdgeOffset, arrayDist, numVertices, numColsDist);
            free(arrayDestVertex);
            free(arrayEdgeWeight);
        }
        else{
            arrayDestVertex = (cl_ushort*) enqueueMapBuffer(q, handleDestVertex, CL_MAP_READ, sizeof(cl_ushort) * numEdges,
                                                            event, kernelName, "handleDestVertex", printMapUnMap);
            arrayEdgeWeight = (cl_ushort*) enqueueMapBuffer(q, handleEdgeWeight, CL_MAP_READ, sizeof(cl_ushort) * numEdges,
                                                            event, kernelName, "handleEdgeWeight", printMapUnMap);
            checkShortestPaths(arrayDestVertex, arrayEdgeWeight, arrayEdgeOffset, arrayDist, numVertices, numColsDist);
            //checkBellmanFord(arrayDestVertex, arrayEdgeWeight, arrayEdgeOffset, arrayDist, numVertices, numColsDist);
            enqueueUnmapMemObject(q, handleDestVertex, arrayDestVertex, kernelName, "handleDestVertex", printMapUnMap);    
            enqueueUnmapMemObject(q, handleEdgeWeight, arrayEdgeWeight, kernelName, "handleEdgeWeight", printMapUnMap);
        }
        enqueueUnmapMemObject(q, handleEdgeOffset, arrayEdgeOffset, kernelName, "handleEdgeOffset", printMapUnMap);
        enqueueUnmapMemObject(q, handleDist, arrayDist, kernelName, "handleDist", printMapUnMap);
    }
}
// Verifica se il calcolo dei cammini minimi è corretto
void testFloydWarshall(GraphBuffers* const graphBuffers, const CommandLineArgs commandLineArgs,
                       const OpenClResources openClResources, const cl_event* const event, cl_uint** const arrayEdgeWeight,
                       const char* const kernelName, const unsigned int numColsDist){

    unsigned int numVertices, numEdges;
    int printMapUnMap, testOutput;
    FILE* f;

    copyCommandLineArgsToVariables(commandLineArgs, &f, &numVertices, &numEdges, &printMapUnMap, &testOutput, NULL, NULL);

    cl_mem *handleEdgeWeight = graphBuffers->handleEdgeWeight, *handleDist = graphBuffers->handleDist;
    if(testOutput){
        if(f == NULL){
            *arrayEdgeWeight = enqueueMapBuffer(openClResources.queue, *handleEdgeWeight, CL_MAP_READ,
                                                sizeof(cl_uint) * numVertices * numColsDist, event,
                                                kernelName, "handleEdgeWeight", printMapUnMap);
        }
        cl_uint* arrayDist = (cl_uint*) enqueueMapBuffer(openClResources.queue, *handleDist, CL_MAP_READ,
                                                         sizeof(cl_uint) * numVertices * numColsDist, event,
                                                         kernelName, "handleDist", printMapUnMap);

        cl_uint* edgeOffset    = (cl_uint*) malloc(sizeof(cl_uint) * (numVertices + 1));
        cl_ushort* destVertex  = (cl_ushort*) malloc(sizeof(cl_ushort) * numEdges);
        cl_ushort* arrayWeight = (cl_ushort*) malloc(sizeof(cl_ushort) * numEdges);

        if(edgeOffset == NULL || arrayWeight == NULL || destVertex == NULL){
            printf("Errore malloc edgeOffset oppure arrayWeight oppure destVertex\n");
            exit(1);
        }

        for(unsigned int i = 0; i < numVertices + 1; i++){
            edgeOffset[i] = 0;
        }
        
        for(unsigned int i = 0; i < numVertices; i++){
            const unsigned int rowOffset = i * numColsDist;
            for(unsigned int j = 0; j < numVertices; j++){
                const unsigned int val = (*arrayEdgeWeight)[rowOffset + j];
                if(val != INT_MAX && val != 0){
                    arrayWeight[edgeOffset[i + 1]] = val;
                    destVertex[edgeOffset[i + 1]] = j;
                    edgeOffset[i + 1]++;
                }
            }
            if(i + 1 < numVertices) edgeOffset[i + 2] += edgeOffset[i + 1];
        }
        checkShortestPaths(destVertex, arrayWeight, edgeOffset, arrayDist, numVertices, numColsDist);
        //checkFloydWarshall(arrayDist, arrayEdgeWeight, numVertices, numVertices);
        enqueueUnmapMemObject(openClResources.queue, *handleDist, arrayDist, kernelName, "handleDist", printMapUnMap);
        free(edgeOffset);
        free(destVertex);
        free(arrayWeight);
    }
    /* Nel caso in cui si leggono gli archi dal file, arrayWeight è stato allocato con una malloc, nel caso in cui si
    esegua il kernel initGrafoMatrice viene creato un buffer GPU che poi viene mappato nella memoria host */
    if(f) free(*arrayEdgeWeight);
    else if(testOutput) enqueueUnmapMemObject(openClResources.queue, *handleEdgeWeight, *arrayEdgeWeight, kernelName, "handleEdgeWeight", printMapUnMap);
}