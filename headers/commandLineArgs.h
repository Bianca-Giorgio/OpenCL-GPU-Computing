#ifndef COMMAND_LINE_ARGS
#define COMMAND_LINE_ARGS

typedef struct {
    unsigned int numVertices, numEdges;
    int representationType, printMapUnMap, testOutput, printEventAlgGPU, lwsIn;
    char* fileName;
    FILE* f;
}CommandLineArgs;

int parseCommandLineArgs(CommandLineArgs* const commandLineArgs, const int argc, char* const argv[],
                         const size_t maxLocalWorkSize);
void copyCommandLineArgsToVariables(const CommandLineArgs commandLineArgs, FILE** const f, unsigned int* const numVertices, 
                                    unsigned int* const numEdges, int* const printMapUnMap, int* const testOutput,
                                    int* const printEventAlgGPU, int* const lwsIn);
#endif