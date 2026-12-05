# NVIDIA CUDA Debugger API headers

Both files are distributed by NVIDIA under a 3-clause BSD license (see the
header of each file) and are vendored unmodified.

- `cudadebugger.h`: the CUDA Debugger API, from the CUDA 13.5 toolkit
  (`extras/Debugger/include/cudadebugger.h`, API revision 200).
- `libcudbg.h`: request identifiers & pipe endpoint identifiers of the RPC
  protocol spoken by the CUDA debug agent, from the cuda-gdb 13.5.25 source
  release (`gdb/cuda/libcudbg.h`).
