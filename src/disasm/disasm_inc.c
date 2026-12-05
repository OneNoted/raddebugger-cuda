// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

#include "disasm/disasm.c"
#if defined(X64_H)
# include "x64/disasm/x64_disasm.c"
#endif
#if defined(CUDA_H)
# include "cuda/disasm/cuda_disasm.c"
#endif
