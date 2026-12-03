#ifndef DIJKSTRA
#define DIJKSTRA

typedef struct{
    const unsigned short* edgeWeights;
    const unsigned short* destVertex;
    const unsigned int* edgeOffset;
    unsigned int* dist;
    unsigned int numVertices, numCols;
}Grafo;

void INITIALIZE_SINGLE_SOURCE(Grafo* const g, const unsigned short source, const unsigned int rowOffset);
int RELAX(unsigned int* const dist, const unsigned short edgeWeight, const unsigned int indexSrcVertex, 
          const unsigned int indexDestVertex);
void dijkstra(Grafo* const g, const unsigned short source);

#endif