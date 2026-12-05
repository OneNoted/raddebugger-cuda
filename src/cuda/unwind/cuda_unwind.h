// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

#ifndef CUDA_UNWIND_H
#define CUDA_UNWIND_H

////////////////////////////////
//~ jj: CUDA Device Thread Unwinder
//
// Return addresses of device threads are in no memory which can be addressed;
// the device's debugger hands them out, & they are carried in the thread's
// `CUDA_RegBlock`: the caller's program counter is popped off of that stack.
// The caller's registers come from call frame information (cuda.h): saved ones
// are read back from the frame, in the thread's local memory, & its stack
// pointer is the frame's address. Without it, they keep the callee's values.

////////////////////////////////
//~ jj: Module Unwind Info Type

typedef struct CUDA_UWND_ModuleUnwindInfo CUDA_UWND_ModuleUnwindInfo;
struct CUDA_UWND_ModuleUnwindInfo
{
  String8 debug_frame;
};

////////////////////////////////
//~ jj: Unwinding Abstraction Implementation

internal UWND_StepResult cuda_uwnd_step(Arch arch, MemoryMap *memory_map, UWND_ModuleInfo *module_info, U64 tls_vaddr, void *regs, U64 *cfa_out);

#endif // CUDA_UNWIND_H
