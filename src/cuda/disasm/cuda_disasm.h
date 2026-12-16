// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

#ifndef CUDA_DISASM_H
#define CUDA_DISASM_H

////////////////////////////////
//~ jj: CUDA Device Code (SASS) Disassembler
//
// SASS encodings are not public, & differ between GPU generations, so NVIDIA's
// `nvdisasm` is asked to decode. An instruction which was not seen before is
// decoded along with everything up to the next padding, and the results are
// cached by address. One which does not decode (all of them, if the tool cannot
// be run) is reported as data: instructions are all one size.

////////////////////////////////
//~ jj: Cache Types

typedef struct CUDA_DASM_Node CUDA_DASM_Node;
struct CUDA_DASM_Node
{
  CUDA_DASM_Node *next;
  U64 vaddr;
  U8 code[CUDA_INSTRUCTION_SIZE];
  DASM_InstFlags flags;
  U64 dst_vaddr;
  String8 string;
};

typedef struct CUDA_DASM_State CUDA_DASM_State;
struct CUDA_DASM_State
{
  Arena *arena;
  Mutex mutex;
  
  // jj: instruction cache
  CUDA_DASM_Node **slots;
  U64 slots_count;
  
  // jj: tool state
  U32 sm_version;
  U64 tool_path_idx;
  String8 code_path;
  String8 text_path;
};

////////////////////////////////
//~ jj: Globals

global CUDA_DASM_State *cuda_dasm_state = 0;

////////////////////////////////
//~ jj: Main Layer Initialization

internal void cuda_dasm_init(void);
internal void cuda_dasm_init_cache(void);

////////////////////////////////
//~ jj: Configuration

internal void cuda_dasm_set_sm_version(U32 sm_version);

////////////////////////////////
//~ jj: Instruction Text Parsing

internal DASM_InstFlags cuda_dasm_inst_flags_from_text(String8 text, U64 *dst_vaddr_out);

////////////////////////////////
//~ jj: Instruction Cache

internal CUDA_DASM_Node *cuda_dasm_node_from_vaddr(U64 vaddr);

////////////////////////////////
//~ jj: Disassembly Abstraction Implementation

internal DASM_Inst cuda_dasm_inst_from_code(Arena *arena, U64 vaddr, String8 code, DASM_Syntax syntax);

#endif // CUDA_DISASM_H
