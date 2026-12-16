// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Main Layer Initialization

internal void
cuda_dasm_init(void)
{
  Arena *arena = arena_alloc();
  cuda_dasm_state = push_array(arena, CUDA_DASM_State, 1);
  cuda_dasm_state->arena       = arena;
  cuda_dasm_state->mutex       = mutex_alloc();
}

internal void
cuda_dasm_init_cache(void)
{
  Arena *arena = cuda_dasm_state->arena;
  cuda_dasm_state->slots_count = 16384;
  cuda_dasm_state->slots       = push_array(arena, CUDA_DASM_Node *, cuda_dasm_state->slots_count);
  
  // jj: set up paths of the files which code & its disassembly travel to & from the tool in
  {
    String8 cache_folder = cuda_cache_folder(arena);
    cuda_dasm_state->code_path = str8f(arena, "%S/dasm_%u.bin", cache_folder, get_process_info()->pid);
    cuda_dasm_state->text_path = str8f(arena, "%S/dasm_%u.txt", cache_folder, get_process_info()->pid);
  }
}

////////////////////////////////
//~ jj: Configuration

internal void
cuda_dasm_set_sm_version(U32 sm_version)
{
  if(sm_version != 0) MutexScope(cuda_dasm_state->mutex)
  {
    cuda_dasm_state->sm_version = sm_version;
  }
}

////////////////////////////////
//~ jj: Instruction Text Parsing

internal DASM_InstFlags
cuda_dasm_inst_flags_from_text(String8 text, U64 *dst_vaddr_out)
{
  DASM_InstFlags result = DASM_InstFlag_NonFlow;
  
  //- jj: skip predicate guard: "@P0 ...", "@!P0 ..."
  String8 rest = str8_skip_chop_whitespace(text);
  B32 is_predicated = (rest.size != 0 && rest.str[0] == '@');
  if(is_predicated)
  {
    U64 guard_opl = str8_find_needle(rest, 0, str8_lit(" "), 0);
    rest = str8_skip_chop_whitespace(str8_skip(rest, guard_opl));
  }
  
  //- jj: split mnemonic (up to the first '.' or space) from operands
  U64 dot_pos = str8_find_needle(rest, 0, str8_lit("."), 0);
  U64 space_pos = str8_find_needle(rest, 0, str8_lit(" "), 0);
  String8 mnemonic = str8_prefix(rest, Min(dot_pos, space_pos));
  String8 operands = str8_skip_chop_whitespace(str8_skip(rest, space_pos));
  
  //- jj: mnemonic -> flags
  struct
  {
    String8 mnemonic;
    DASM_InstFlags flags;
  }
  mnemonic_flags_table[] =
  {
    {str8_lit_comp("BRA"),   DASM_InstFlag_UnconditionalJump},
    {str8_lit_comp("JMP"),   DASM_InstFlag_UnconditionalJump},
    {str8_lit_comp("BRX"),   DASM_InstFlag_Branch},
    {str8_lit_comp("JMX"),   DASM_InstFlag_Branch},
    {str8_lit_comp("BSYNC"), DASM_InstFlag_Branch},
    {str8_lit_comp("BREAK"), DASM_InstFlag_Branch},
    {str8_lit_comp("CALL"),  DASM_InstFlag_Call},
    {str8_lit_comp("JCAL"),  DASM_InstFlag_Call},
    {str8_lit_comp("RET"),   DASM_InstFlag_Return},
    {str8_lit_comp("EXIT"),  DASM_InstFlag_Return},
    {str8_lit_comp("KILL"),  DASM_InstFlag_Return},
  };
  for EachElement(idx, mnemonic_flags_table)
  {
    if(str8_match(mnemonic, mnemonic_flags_table[idx].mnemonic, 0))
    {
      result = mnemonic_flags_table[idx].flags;
      break;
    }
  }
  
  //- jj: jumps & direct calls name their target; a predicated jump is a branch
  B32 is_jump = !!(result & DASM_InstFlag_UnconditionalJump);
  B32 is_direct_call = ((result & DASM_InstFlag_Call) && str8_match(str8_prefix(operands, 2), str8_lit("0x"), 0));
  if(is_jump && is_predicated)
  {
    result = DASM_InstFlag_Branch;
  }
  
  //- jj: target is the last operand, as an absolute hex address
  if((is_jump || is_direct_call) && dst_vaddr_out != 0)
  {
    U64 digits_pos = str8_find_needle_reverse(operands, 0, str8_lit("0x"), 0);
    U64 digits_opl = digits_pos;
    for(;digits_opl < operands.size && char_is_digit(operands.str[digits_opl], 16); digits_opl += 1);
    if(0 < digits_pos && digits_pos < digits_opl)
    {
      dst_vaddr_out[0] = u64_from_str8(str8_substr(operands, r1u64(digits_pos, digits_opl)), 16);
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Instruction Cache

internal CUDA_DASM_Node *
cuda_dasm_node_from_vaddr(U64 vaddr)
{
  U64 slot_idx = u64_hash_from_str8(str8_struct(&vaddr))%cuda_dasm_state->slots_count;
  CUDA_DASM_Node *node = 0;
  for EachNode(n, CUDA_DASM_Node, cuda_dasm_state->slots[slot_idx])
  {
    if(n->vaddr == vaddr)
    {
      node = n;
      break;
    }
  }
  if(node == 0)
  {
    node = push_array(cuda_dasm_state->arena, CUDA_DASM_Node, 1);
    node->vaddr = vaddr;
    SLLStackPush(cuda_dasm_state->slots[slot_idx], node);
  }
  return node;
}

////////////////////////////////
//~ jj: Disassembly Abstraction Implementation

internal DASM_Inst
cuda_dasm_inst_from_code(Arena *arena, U64 vaddr, String8 code, DASM_Syntax syntax)
{
  DASM_Inst result = {0};
  String8 tool_paths[] =
  {
    str8_lit_comp("nvdisasm"),
    str8_lit_comp("/usr/local/cuda/bin/nvdisasm"),
    str8_lit_comp("/opt/cuda/bin/nvdisasm"),
  };
  if(code.size >= CUDA_INSTRUCTION_SIZE) MutexScope(cuda_dasm_state->mutex)
  {
    if(cuda_dasm_state->slots == 0)
    {
      cuda_dasm_init_cache();
    }
    Temp scratch = scratch_begin(&arena, 1);
    
    //- jj: look up instruction in cache
    // NOTE(jj): a node keeps the code which it was last disassembled from; one without text does not decode (e.g. padding)
    CUDA_DASM_Node *node = cuda_dasm_node_from_vaddr(vaddr);
    B32 is_cached = MemoryMatch(node->code, code.str, CUDA_INSTRUCTION_SIZE);
    
    //- jj: not cached -> have the tool disassemble the code, up to the next padding
    // NOTE(jj): the tool prints nothing at all if any one instruction is illegal, & padding is.
    String8 text = {0};
    U64 insts_size = 0;
    if(!is_cached && cuda_dasm_state->sm_version != 0)
    {
      U8 padding[CUDA_INSTRUCTION_SIZE] = {0};
      for(;insts_size + CUDA_INSTRUCTION_SIZE <= code.size && !MemoryMatch(code.str + insts_size, padding, CUDA_INSTRUCTION_SIZE); insts_size += CUDA_INSTRUCTION_SIZE);
      
      // jj: forget what all of the instructions were (rejected code is handed to the tool once, not once per instruction); its lines fill them back in
      for(U64 off = 0; off < Max(insts_size, CUDA_INSTRUCTION_SIZE); off += CUDA_INSTRUCTION_SIZE)
      {
        CUDA_DASM_Node *inst_node = cuda_dasm_node_from_vaddr(vaddr + off);
        if(!MemoryMatch(inst_node->code, code.str + off, CUDA_INSTRUCTION_SIZE))
        {
          MemoryCopy(inst_node->code, code.str + off, CUDA_INSTRUCTION_SIZE);
          inst_node->string    = str8_zero();
          inst_node->flags     = 0;
          inst_node->dst_vaddr = 0;
        }
      }
      
      // jj: write code
      B32 code_is_written = (cuda_dasm_state->tool_path_idx < ArrayCount(tool_paths) && write_data_to_file_path(cuda_dasm_state->code_path, str8_prefix(code, insts_size)));
      
      // jj: launch tool on it, from the first place which it launches from
      Process process = {0};
      if(code_is_written) for(U64 idx = cuda_dasm_state->tool_path_idx; idx < ArrayCount(tool_paths); idx += 1)
      {
        process = launch_cmd_linef("%S -b SM%u -base 0x%I64x %S > %S", tool_paths[idx], cuda_dasm_state->sm_version, vaddr, cuda_dasm_state->code_path, cuda_dasm_state->text_path);
        if(!process_match(process, process_zero()))
        {
          break;
        }
        cuda_dasm_state->tool_path_idx = idx + 1;
      }
      
      // jj: launched -> wait for it, read what it printed
      if(!process_match(process, process_zero()))
      {
        process_join(process, max_U64, 0);
        text = data_from_file_path(scratch.arena, cuda_dasm_state->text_path);
      }
      
      // jj: nowhere left to launch it from -> log, once
      if(code_is_written && cuda_dasm_state->tool_path_idx == ArrayCount(tool_paths))
      {
        log_infof("cuda: nvdisasm could not be launched; device code will not be disassembled\n");
      }
      delete_file_at_path(cuda_dasm_state->code_path);
      delete_file_at_path(cuda_dasm_state->text_path);
    }
    
    //- jj: cache each instruction which the tool printed, as `/*<hex address>*/ <text>;`
    String8List lines = {0};
    if(text.size != 0) { lines = str8_split_by_string_chars(scratch.arena, text, str8_lit("\n"), 0); }
    for EachNode(line_n, String8Node, lines.first)
    {
      // jj: unpack line
      String8 line = line_n->string;
      U64 inst_vaddr_pos = str8_find_needle(line, 0, str8_lit("/*"), 0) + 2;
      U64 inst_vaddr_opl = str8_find_needle(line, inst_vaddr_pos, str8_lit("*/"), 0);
      String8 inst_vaddr_string = str8_substr(line, r1u64(inst_vaddr_pos, inst_vaddr_opl));
      String8 inst_text = str8_skip_chop_whitespace(str8_skip(line, inst_vaddr_opl + 2));
      U64 inst_vaddr = u64_from_str8(inst_vaddr_string, 16);
      U64 inst_off = inst_vaddr - vaddr;
      if(str8_match(str8_postfix(inst_text, 1), str8_lit(";"), 0))
      {
        inst_text = str8_chop(inst_text, 1);
      }
      
      // jj: line is an instruction of the code, which is not cached as it is -> cache
      if(str8_is_integer(inst_vaddr_string, 16) && inst_text.size != 0 && vaddr <= inst_vaddr && inst_off < insts_size && inst_off%CUDA_INSTRUCTION_SIZE == 0)
      {
        CUDA_DASM_Node *inst_node = cuda_dasm_node_from_vaddr(inst_vaddr);
        if(inst_node->string.size == 0 || !MemoryMatch(inst_node->code, code.str + inst_off, CUDA_INSTRUCTION_SIZE))
        {
          MemoryCopy(inst_node->code, code.str + inst_off, CUDA_INSTRUCTION_SIZE);
          inst_node->string    = str8_copy(cuda_dasm_state->arena, inst_text);
          inst_node->dst_vaddr = 0;
          inst_node->flags     = cuda_dasm_inst_flags_from_text(inst_text, &inst_node->dst_vaddr);
          
          // NOTE(jj): the tool prints an absolute call's raw immediate fields run together, which is no address. the target's low half is the
          // upper word of the call's first half; device code lives well within 4GB of itself, so the rest is the call's own.
          if((inst_node->flags & DASM_InstFlag_Call) && str8_find_needle(inst_text, 0, str8_lit("CALL.ABS"), 0) < inst_text.size)
          {
            U64 inst_lo = 0;
            MemoryCopy(&inst_lo, inst_node->code, sizeof(inst_lo));
            inst_node->dst_vaddr = (inst_vaddr & 0xFFFFFFFF00000000ull) | (inst_lo >> 32);
            U64 operand_pos = str8_find_needle(inst_text, 0, str8_lit(" 0x"), 0);
            if(operand_pos < inst_text.size)
            {
              inst_node->string = str8f(cuda_dasm_state->arena, "%S 0x%I64x", str8_prefix(inst_text, operand_pos), inst_node->dst_vaddr);
            }
          }
        }
      }
    }
    
    //- jj: fill result; instructions are all one size -> one which does not decode is shown as data
    U64 code_words[2] = {0};
    MemoryCopy(code_words, code.str, CUDA_INSTRUCTION_SIZE);
    result.flags     = node->flags;
    result.size      = CUDA_INSTRUCTION_SIZE;
    result.string    = node->string.size != 0 ? str8_copy(arena, node->string) : str8f(arena, ".quad 0x%016I64x, 0x%016I64x", code_words[0], code_words[1]);
    result.dst_vaddr = node->dst_vaddr;
    scratch_end(scratch);
  }
  return result;
}
