#ifndef MIN_HEAP
#define MIN_HEAP

typedef struct{
    unsigned int key;
    unsigned short vertex;
}Nodo;

typedef struct{
    Nodo* array;
    unsigned short* pos;
    unsigned short dim;
    unsigned int maxSize;
}MinHeap;

void pushElement(MinHeap* const minHeap, const Nodo newNodo);
unsigned short EXTRACT_MIN(MinHeap* const minHeap);
void DECREASE_KEY(MinHeap* const MinHeap, const unsigned short vertex, const unsigned int key);

unsigned short LEFT(const unsigned short i);
unsigned short RIGHT(const unsigned short i);
unsigned short PARENT(const unsigned short i);

void swap(MinHeap* const minHeap, const unsigned short i, const unsigned short j);
void HEAPIFY(MinHeap* const minHeap, const unsigned short i);

#endif