#include <stdio.h>
#include <stdlib.h>

#include "../headers/minHeap.h"

// Inserisce un nodo nel MinHeap
void pushElement(MinHeap* const minHeap, const Nodo newNodo){
    
    unsigned short i  = minHeap->dim;
    Nodo* const array = minHeap->array;

    if(i >= minHeap->maxSize){
        printf("Errore minHeap è pieno\n");
        exit(1);
    }

    array[i] = newNodo;
    minHeap->pos[newNodo.vertex] = i;
    minHeap->dim++;

    unsigned short parent;
    // Ripristina la proprietà del MinHeap spostando il nodo verso l'alto
    while(i > 0){
        parent = PARENT(i);
        if(array[i].key >= array[parent].key) break;
        swap(minHeap, i, parent);
        i = parent;
    }
}
// Estrae il minimo dal minHeap e poi ripristina le proprietà del minHeap
unsigned short EXTRACT_MIN(MinHeap* const minHeap){
    
    if(minHeap->dim == 0){
        printf("Errore minHeap è vuoto\n");
        exit(1);
    }

    Nodo* const array             = minHeap->array;
    unsigned short vertexMin      = array[0].vertex;
    array[0]                      = array[minHeap->dim - 1];
    minHeap->pos[array[0].vertex] = 0;

    minHeap->dim--;
    
    HEAPIFY(minHeap, 0);
    return vertexMin;
}
// Aggiorna la chiave di un nodo solo se la nuova chiave è inferiore e poi ripristina la proprietà del MinHeap
void DECREASE_KEY(MinHeap* const minHeap, const unsigned short vertex, const unsigned int key){
    
    Nodo* const array  = minHeap->array;
    unsigned short pos = minHeap->pos[vertex];
    
    if(array[pos].key < key){
        printf("Errore nuova chiave maggiore della precedente (%u -> %u)\n", array[pos].key, key);
        exit(1);
    }

    array[pos].key = key;
    unsigned short parent;

    while(pos > 0){
        parent = PARENT(pos);
        if(array[pos].key >= array[parent].key) break;
        swap(minHeap, pos, parent);
        pos = parent;
    }
}

// Restituisce l'indice del figlio sinistro, destro e del padre
unsigned short LEFT(const unsigned short i){
    return i * 2 + 1;
}
unsigned short RIGHT(const unsigned short i){
    return i * 2 + 2;
}
unsigned short PARENT(const unsigned short i){
    return (i - 1) / 2;
}

// Scambia due nodi del MinHeap aggiornando anche la tabella delle posizioni
void swap(MinHeap* const minHeap, const unsigned short i, const unsigned short j){
    
    Nodo* const array            = minHeap->array;
    unsigned short* const pos    = minHeap->pos;
    const Nodo tmpNodo           = array[i];
    const unsigned short vertex1 = array[i].vertex;
    const unsigned short vertex2 = array[j].vertex;

    array[i] = array[j];
    array[j] = tmpNodo;

    pos[vertex1] = j; 
    pos[vertex2] = i;
}
// Serve per ripristinare la proprietà del minHeap in modo ricorsivo
void HEAPIFY(MinHeap* const minHeap, const unsigned short i){
    
    Nodo* const array       = minHeap->array;
    unsigned short tmpIndex = i, left, right;
    
    left  = LEFT(i);
    right = RIGHT(i);

    if(left < minHeap->dim && array[left].key < array[tmpIndex].key) tmpIndex = left;
    if(right < minHeap->dim && array[right].key < array[tmpIndex].key) tmpIndex = right;

    if(tmpIndex != i){
        swap(minHeap, i, tmpIndex);
        HEAPIFY(minHeap, tmpIndex);
    }
}