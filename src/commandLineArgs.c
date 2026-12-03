#include <stdio.h>
#include <limits.h>
#include <stdLib.h>
#include <string.h>

#include "../headers/commandLineArgs.h"

int parseCommandLineArgs(CommandLineArgs* const commandLineArgs, const int argc, char* const argv[],
                         const size_t maxLocalWorkSize){
    
    unsigned int* const numVertices = &commandLineArgs->numVertices;
    unsigned int* const numEdges    = &commandLineArgs->numEdges;
    int* const lwsIn                = &commandLineArgs->lwsIn;
    int* const printMapUnMap        = &commandLineArgs->printMapUnMap;
    int* const testOutput           = &commandLineArgs->testOutput;
    int* const printEventAlgGPU     = &commandLineArgs->printEventAlgGPU;
    int* const representationType   = &commandLineArgs->representationType;
    char** const fileName           = &commandLineArgs->fileName;
    FILE** const f                  = &commandLineArgs->f;
    *f                              = NULL;
    *fileName                       = NULL;
    
    *lwsIn = 1, *printMapUnMap = 0, *testOutput = 0, *printEventAlgGPU = 0, *representationType = -1; 

    *numVertices = (unsigned int) strtoul(argv[1], NULL, 10);
    
    if(*numVertices > USHRT_MAX + 1){
        printf("Numero di vertici %u supera il massimo consentito %d\n", *numVertices, USHRT_MAX + 1);
        return 1;
    }
    
    if(*numVertices > 0){
        *numEdges = (unsigned int) strtoul(argv[2], NULL, 10);
        const unsigned int maxEdges = (*numVertices) * ((*numVertices) - 1);
        if(*numEdges > maxEdges){
            printf("Numero di archi %u > %u\n", *numEdges, maxEdges);
            return 1;
        }
    }
    else{
        const size_t byte = strlen(argv[2]) + 1;
        *fileName         = (char*) malloc(byte);
        strcpy(*fileName, argv[2]);
        *f = fopen(*fileName, "r");
        
        if(*f == NULL){
            printf("Errore apertura file: %s\n", *fileName);
            return 1;
        }
        
        int numArgs = fscanf(*f, "%u;%u", numVertices, numEdges);
        if(numArgs < 2){
            printf("Errore formato file, la prima riga deve essere numVertices;numEdges\n");
            return 1;
        }
    }

    if(argc >= 4 && atoi(argv[3]) > 0){
        *lwsIn = atoi(argv[3]);
        if(*lwsIn > maxLocalWorkSize){
            printf("Errore: impostato il local work size ha: %d che è > della dimensione massima consentita dal work-group: %zu\n",
                   *lwsIn, maxLocalWorkSize);
            return 1;
        }
    }
    
    printf("\nDettagli grafo: numero di vertici: %u, numero di archi %u\n", *numVertices, *numEdges);
    
    if(argc >= 5 && atoi(argv[4]) > 0){
        *printMapUnMap = 1;
        printf("Stampa su operazioni map e unMap abilitata\n");
    }
    else printf("Stampa su operazioni map e unMap disabilitata\n");

    if(argc >= 6 && atoi(argv[5]) > 0){
        *testOutput = 1;
        printf("Verifica degli output abilitata\n");
    }
    else printf("Verifica degli output disabilitata\n");

    if(argc >= 7 && atoi(argv[6]) > 0){
        *printEventAlgGPU = 1;
        printf("Stampe di tutti i passi dell'algoritmo usato per il problema dei cammini minimi tra tutte le coppie\n");
    }
    else printf("Non si stampa il tempo di esecuzione di ogni passo dell'algoritmo\n");

    if(argc >= 8) *representationType = atoi(argv[7]);

    return 0;
}
void copyCommandLineArgsToVariables(const CommandLineArgs commandLineArgs, FILE** const f, unsigned int* const numVertices, 
                                    unsigned int* const numEdges, int* const printMapUnMap, int* const testOutput,
                                    int* const printEventAlgGPU, int* const lwsIn){

    if(f)                *f                = commandLineArgs.f;
    if(numVertices)      *numVertices      = commandLineArgs.numVertices;
    if(numEdges)         *numEdges         = commandLineArgs.numEdges;
    if(printMapUnMap)    *printMapUnMap    = commandLineArgs.printMapUnMap;
    if(testOutput)       *testOutput       = commandLineArgs.testOutput;
    if(printEventAlgGPU) *printEventAlgGPU = commandLineArgs.printEventAlgGPU;
    if(lwsIn)            *lwsIn            = commandLineArgs.lwsIn;
                             
}