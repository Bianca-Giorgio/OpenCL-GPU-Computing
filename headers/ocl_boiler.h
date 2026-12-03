    /* A collection of functions wrapping the most common boilerplate
    of OpenCL program. You can now reduce the boilerplate to:
    */

    #if 0 // example usage:
    #include "ocl_boiler.h"

    int main(int argc, char *argv[])
    {
        cl_platform_id p = select_platform();
        cl_device_id d = select_device(p);
        cl_context ctx = create_context(p, d);
        cl_command_queue que = create_queue(ctx, d);
        cl_program prog = create_program("kernels.ocl", ctx, d);

        /* Here starts the custom part: extract kernels,
        * allocate buffers, run kernels, get results */

        return 0;
    }
    #endif

    /* Include the headers defining the OpenCL host API */
    #define CL_TARGET_OPENCL_VERSION 120
    #ifdef __APPLE__
    #include <OpenCL/cl.h>
    #else
    #include <CL/cl.h>
    #endif

    #include <stdarg.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <time.h>
    #include <string.h>

    #define BUFSIZE 4096
  
    void ocl_check(cl_int err, const char *msg, ...);

    cl_platform_id select_platform();
    cl_device_id select_device(cl_platform_id p);
    cl_context create_context(cl_platform_id p, cl_device_id d);
    cl_command_queue create_queue(cl_context ctx, cl_device_id d);
    cl_program create_program(const char * const fname, cl_context ctx, cl_device_id dev);
    cl_ulong runtime_ns(cl_event evt);
    cl_ulong total_runtime_ns(cl_event from, cl_event to);

    double runtime_ms(cl_event evt);
    double total_runtime_ms(cl_event from, cl_event to);
    
    size_t round_div_up(size_t gws, size_t lws);
    size_t round_mul_up(size_t gws, size_t lws);













  