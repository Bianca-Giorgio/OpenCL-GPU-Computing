#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

#include "../headers/dijkstra.h"
#include "../headers/minHeap.h"

// Inizializza la riga della matrice delle distanze che corrisponde al vertice sorgente
void INITIALIZE_SINGLE_SOURCE(Grafo* const g, const unsigned short source, const unsigned int rowOffset){
    
    const unsigned int numVertices = g->numVertices;
    unsigned int* const dist       = g->dist; 

    if(source >= numVertices){
        printf("Errore vertice sorgente: %hu (>= 0 && < %u)", source, numVertices);
        exit(1);
    }

    for(unsigned int i = 0; i < numVertices; i++){
        dist[rowOffset + i] = INT_MAX;
    }
    
    dist[rowOffset + source] = 0;
}

// Aggiorna la distanza se il nuovo cammino ha peso inferiore
int RELAX(unsigned int* const dist, const unsigned short edgeWeight, const unsigned int indexSrcVertex, 
          const unsigned int indexDestVertex){
    
    if(dist[indexSrcVertex] != INT_MAX && dist[indexSrcVertex] + edgeWeight < dist[indexDestVertex]){ 
        dist[indexDestVertex] = dist[indexSrcVertex] + edgeWeight;
        return 1;
    }  
    return 0;
}

// Esegue Dijkstra seriale
void dijkstra(Grafo* const g, const unsigned short source){

    MinHeap minHeap;
    Nodo value;

    unsigned short vertexSource, destVertex;
    unsigned int indexSrcVertex, indexDestVertex;

    unsigned int* const dist       = g->dist; 
    const unsigned int numVertices = g->numVertices;
    const unsigned int numCols     = g->numCols;
    const unsigned int rowOffset   = source * numCols;

    minHeap.maxSize = numVertices;
    minHeap.dim     = 0;
    minHeap.array   = (Nodo*) malloc(sizeof(Nodo) * numVertices);
    minHeap.pos     = (unsigned short*) malloc(sizeof(unsigned short) * numVertices);
    
    if(minHeap.array == NULL || minHeap.pos == NULL){
        printf("Errore malloc, impossibile allocare memoria per il MinHeap\n");
        exit(1);
    }

    INITIALIZE_SINGLE_SOURCE(g, source, rowOffset);
        
    //Inserisce tutti i vertici nel MinHeap
    for(unsigned short i = 0; i < numVertices; i++){
    
        value.key = dist[rowOffset + i];
        value.vertex = i;
        pushElement(&minHeap, value);

    }
    
    while(minHeap.dim != 0){

        vertexSource = EXTRACT_MIN(&minHeap);
        for(int i = g->edgeOffset[vertexSource]; i < g->edgeOffset[vertexSource + 1]; i++){
            
            destVertex      = g->destVertex[i];
            indexSrcVertex  = rowOffset + vertexSource;
            indexDestVertex = rowOffset + destVertex;
            
            if(RELAX(dist, g->edgeWeights[i], indexSrcVertex, indexDestVertex)){
                DECREASE_KEY(&minHeap, destVertex, dist[indexDestVertex]);
            }

        }

    }
    free(minHeap.array);
    free(minHeap.pos);
}