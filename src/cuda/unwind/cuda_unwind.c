// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Unwinding Abstraction Implementation

internal UWND_StepResult
cuda_uwnd_step(Arch arch, MemoryMap *memory_map, UWND_ModuleInfo *module_info, U64 tls_vaddr, void *regs, U64 *cfa_out)
{
  UWND_StepResult result = {UWND_StepStatus_Error};
  CUDA_UWND_ModuleUnwindInfo *unwind_info = (CUDA_UWND_ModuleUnwindInfo *)module_info->unwind_info;
  CUDA_RegBlock *regs_cuda = (CUDA_RegBlock *)regs;
  
  // NOTE(jj): unwinders are picked by module -> this is also asked about host threads whose instruction pointer strayed into a device image
  if(arch == Arch_cuda)
  {
    Temp scratch = scratch_begin(0, 0);
    B32 done = 0;
    
    //- jj: the frame base address follows from the synthetic stack pointer
    U64 cfa = regs_cuda->sp + CUDA_SP_BYTES_PER_FRAME;
    
    //- jj: pc -> row of call frame information, with a usable frame address
    CUDA_CfiRow *row = 0;
    if(regs_cuda->call_depth != 0 && unwind_info != 0)
    {
      U64 rows_count = 0;
      CUDA_CfiRow *rows = cuda_cfi_rows_from_vaddr(scratch.arena, unwind_info->debug_frame, regs_cuda->pc, &rows_count);
      for EachIndex(idx, rows_count)
      {
        if(contains_1u64(rows[idx].vaddr_range, regs_cuda->pc) && rows[idx].cfa_regno < CUDA_REG_COUNT)
        {
          row = &rows[idx];
          break;
        }
      }
    }
    
    //- jj: read the caller's registers which this function saved, from its frame in local memory
    U32 frame_addr = 0;
    U32 saved_values[CUDA_CFI_MAX_SAVED_REGS] = {0};
    if(row != 0)
    {
      frame_addr = regs_cuda->r[row->cfa_regno] + (U32)(S32)row->cfa_off;
      for EachIndex(idx, row->saved_count)
      {
        U64 slot_vaddr = regs_cuda->local_base + (((U64)frame_addr + (U64)row->saved_cfa_offs[idx]) & CUDA_SEG_ADDR_OFF_MASK);
        Rng1U64 slot_vaddr_range = r1u64(slot_vaddr, slot_vaddr + sizeof(U32));
        if(memory_map_read(memory_map, slot_vaddr_range, &saved_values[idx]) != sizeof(U32))
        {
          done = 1;
          result.status = UWND_StepStatus_FailedMemoryRead;
          result.missed_read_vaddr_range = slot_vaddr_range;
          break;
        }
      }
    }
    
    //- jj: commit saved registers; the caller's stack pointer is the frame address
    if(!done && row != 0)
    {
      for EachIndex(idx, row->saved_count)
      {
        if(row->saved_regnos[idx] < CUDA_REG_COUNT)
        {
          regs_cuda->r[row->saved_regnos[idx]] = saved_values[idx];
        }
      }
      regs_cuda->r[row->cfa_regno] = frame_addr;
    }
    
    //- jj: pop return address; the outermost frame has none -> a good step which made no progress, which is how callers see the end of a stack
    if(!done)
    {
      cuda_reg_block_unwind_step(regs_cuda);
      result.status = UWND_StepStatus_Good;
    }
    if(cfa_out)
    {
      cfa_out[0] = cfa;
    }
    scratch_end(scratch);
  }
  return result;
}
