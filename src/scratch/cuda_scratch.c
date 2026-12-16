// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Headless Demon Harness
//
// Launches a target directly on top of the demon layer, with no control layer
// or UI, and prints every demon event. Used to develop & check CUDA device
// debugging support in the Linux demon backend (see cuda_regress.sh).
//
//   cuda_scratch [flags] <target> [args...]
//   cuda_scratch [flags] --attach:<pid>
//
//   --quiet                    do not print module events of the host
//   --device_bp:<symbol>       break at the first device function whose name contains <symbol>
//   --device_bp_off:<off>      ...this many bytes into it
//   --hits:<n>                 how many times that breakpoint is hit before it is removed (default 1)
//   --steps:<n>                single steps of the thread which hit it, after each hit
//   --step_to:<off>[,<off>...] after the last hit, step that thread to each of these offsets from <symbol>
//                              in turn, the way the control layer steps: by running with ID-less traps,
//                              prioritizing the thread
//   --step_extra:<off>         a second trap of each such step, listed after the first
//   --host_bp:<symbol>         break at the first host function whose name contains <symbol>
//   --host_bp_off:<off>        ...this many bytes into it
//   --keep_host_bp             keep that breakpoint after it was hit
//   --emulate_ctrl             step host threads off of it like the control layer does
//   --verify                   at stops, compare the demon's mirror of the device against the device
//   --verify_every_step        ...after every single step too, rather than just the last one
//   --info                     at breakpoint hits, print the device state tables
//   --param_ptr_off:<off>      at breakpoint hits, read the device memory which the pointer at this offset in the
//                              kernel's parameter memory points to
//   --verify_writes            ...and write a register, a predicate, the stack, that parameter, shared memory & that
//                              device memory; read each back, through the demon's caches & from the device; restore
//   --dump_elf:<path>          write the last device image to <path>
//   --attach:<pid>             attach to a running process instead of launching a target, and detach
//                              from it once the breakpoint's last hit & its steps are done

////////////////////////////////
//~ jj: Build Options

#define BUILD_TITLE "cuda_scratch"
#define BUILD_CONSOLE_INTERFACE 1

////////////////////////////////
//~ jj: Includes

//- jj: [h]
#include "base/base_inc.h"
#include "x64/x64_inc.h"
#include "cuda/cuda_inc.h"
#include "arch/arch_inc.h"
#include "elf/elf.h"
#include "demon/demon_inc.h"

//- jj: [c]
#include "base/base_inc.c"
#include "x64/x64_inc.c"
#include "cuda/cuda_inc.c"
#include "arch/arch_inc.c"
#include "demon/demon_inc.c"

////////////////////////////////
//~ jj: Helpers

internal U64
symbol_vaddr_from_elf_path(Arena *arena, String8 path, String8 needle)
{
  U64 result = 0;
  String8 data = data_from_file_path(arena, path);
  ELF_Bin bin = elf_bin_from_data(arena, data);
  LNX_DMN_CudaSymbolArray symbols = lnx_dmn_cuda_symbols_from_elf_bin(arena, data, &bin, ELF_ShType_Symtab);
  for EachIndex(idx, symbols.count)
  {
    if(symbols.v[idx].type == ELF_SymType_Func && str8_find_needle(symbols.v[idx].name, 0, needle, 0) < symbols.v[idx].name.size)
    {
      result = symbols.v[idx].vaddr_range.min;
      break;
    }
  }
  return result;
}

internal void
verify_cuda_mirror(Arena *arena, String8List *out)
{
  Temp scratch = scratch_begin(&arena, 1);
  U64 mismatches = 0;
  U64 warps = 0;
  U64 lanes = 0;
  U64 broken_warps = 0;
  for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
  {
    LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
    for(U32 sm = 0; sm < device->sm_count; sm += 1)
    {
      Temp temp = temp_begin(scratch.arena);
      
      //- jj: ask the device which warps of the SM hold threads, & which are at a breakpoint
      U64 valid_mask = 0;
      U64 broken_mask = 0;
      lnx_dmn_cudbg.readValidWarps(dev, sm, &valid_mask);
      lnx_dmn_cudbg.readBrokenWarps(dev, sm, &broken_mask);
      for(U32 wp = 0; wp < device->warps_per_sm; wp += 1)
      {
        LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_coords(dev, sm, wp);
        U64 warp_lane_id = cuda_lane_id_make(dev, sm, wp, 0);
        
        //- jj: ask the device about the warp
        CUDBGWarpState state = {0};
        B32 valid = ((valid_mask & (1ull<<wp)) && lnx_dmn_cudbg.readWarpState(dev, sm, wp, &state) == CUDBG_SUCCESS && state.validLanes != 0);
        B32 broken = (valid && (broken_mask & (1ull<<wp)));
        U64 hit_handle = CUDBG_BREAKPOINT_HANDLE_INVALID;
        if(broken)
        {
          lnx_dmn_cudbg.getWarpHitBreakpoint(dev, sm, wp, &hit_handle);
        }
        
        //- jj: nothing is there -> the mirror must not have anything either
        if(!valid && warp->valid_lanes != 0)
        {
          mismatches += 1;
          if(mismatches < 10)
          {
            str8_list_pushf(arena, out, "  verify: MISMATCH dev %u sm %u wp %u: mirror has lanes %x, device has none\n", dev, sm, wp, warp->valid_lanes);
          }
        }
        
        //- jj: a warp is there -> the mirror must agree about it, & about each of its lanes
        if(valid)
        {
          LNX_DMN_CudaGrid *grid = lnx_dmn_cuda_grid_from_id(dev, state.gridId);
          CUDA_Dim3 block_idx = lnx_dmn_cuda_dim3_from_cu_dim3(state.blockIdx);
          B32 good = (warp->grid_id == state.gridId && MemoryMatchStruct(&warp->block_idx, &block_idx) &&
                      warp->valid_lanes == state.validLanes && warp->active_lanes == state.activeLanes &&
                      !!warp->is_broken == !!broken && warp->hit_bp_handle == hit_handle);
          warps += 1;
          broken_warps += !!broken;
          for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
          {
            if(good && (state.validLanes & (1u<<ln)))
            {
              // NOTE(jj): exceptions which are flagged as warp-wide are blame which the mirror assigns itself.
              CUDA_Dim3 thread_idx = lnx_dmn_cuda_dim3_from_cu_dim3(state.lane[ln].threadIdx);
              CUDA_Dim3 mirror_thread_idx = lnx_dmn_cuda_thread_idx_from_warp_lane(warp, grid, ln);
              U32 mirror_exception = lnx_dmn_cuda_exception_from_lane_id(warp_lane_id|ln);
              lanes += 1;
              good = (warp->pcs[ln] == state.lane[ln].virtualPC && MemoryMatchStruct(&mirror_thread_idx, &thread_idx) &&
                      ((mirror_exception & CUDA_EXCEPTION_FLAG_WARP_WIDE) || mirror_exception == (U32)state.lane[ln].exception));
            }
          }
          if(!good)
          {
            mismatches += 1;
          }
          if(!good && mismatches < 10)
          {
            U32 ln = (U32)ctz32(state.validLanes);
            CUDA_Dim3 mirror_thread_idx = lnx_dmn_cuda_thread_idx_from_warp_lane(warp, grid, ln);
            str8_list_pushf(arena, out, "  verify: MISMATCH dev %u sm %u wp %u: grid %I64u/%I64u block (%u,%u,%u)/(%u,%u,%u) valid %x/%x active %x/%x broken %i/%i handle %I64x/%I64x lane %u pc %I64x/%I64x thread (%u,%u,%u)/(%u,%u,%u)\n",
                            dev, sm, wp, warp->grid_id, (U64)state.gridId,
                            warp->block_idx.x, warp->block_idx.y, warp->block_idx.z, state.blockIdx.x, state.blockIdx.y, state.blockIdx.z,
                            warp->valid_lanes, state.validLanes, warp->active_lanes, state.activeLanes, (int)warp->is_broken, (int)broken, warp->hit_bp_handle, hit_handle,
                            ln, warp->pcs[ln], (U64)state.lane[ln].virtualPC,
                            mirror_thread_idx.x, mirror_thread_idx.y, mirror_thread_idx.z, state.lane[ln].threadIdx.x, state.lane[ln].threadIdx.y, state.lane[ln].threadIdx.z);
          }
        }
      }
      temp_end(temp);
    }
  }
  str8_list_pushf(arena, out, "  verify: mirror vs device: %I64u warps (%I64u broken), %I64u lanes checked, %I64u mismatches\n", warps, broken_warps, lanes, mismatches);
  scratch_end(scratch);
}

internal void
print_cuda_thread(Arena *arena, String8List *out, DMN_Handle process, DMN_Handle thread, B32 verbose)
{
  CUDA_RegBlock regs = {0};
  B32 good = dmn_thread_read_reg_block(thread, &regs);
  U64 lane_id = cuda_lane_id_make(regs.dev, regs.sm, regs.wp, regs.ln);
  U64 stack_vaddr = regs.local_base + regs.r[1];
  str8_list_pushf(arena, out, "    thread %I64x: good=%i valid=%u pc=0x%I64x sp=0x%I64x dev=%u sm=%u wp=%u ln=%u grid=%I64u block=(%u,%u,%u)/(%u,%u,%u) thread=(%u,%u,%u)/(%u,%u,%u) depth=%u exc=%u\n",
                  thread.u64[0], good, regs.valid, regs.pc, regs.sp, regs.dev, regs.sm, regs.wp, regs.ln, regs.grid_id,
                  regs.blockIdx.x, regs.blockIdx.y, regs.blockIdx.z, regs.gridDim.x, regs.gridDim.y, regs.gridDim.z,
                  regs.threadIdx.x, regs.threadIdx.y, regs.threadIdx.z, regs.blockDim.x, regs.blockDim.y, regs.blockDim.z, regs.call_depth, regs.exception);
  if(verbose)
  {
    //- jj: registers
    str8_list_pushf(arena, out, "      regs:");
    for EachIndex(idx, 30)
    {
      str8_list_pushf(arena, out, " R%I64u=%x", idx, regs.r[idx]);
    }
    str8_list_pushf(arena, out, "\n      preds:");
    for EachIndex(idx, 7)
    {
      str8_list_pushf(arena, out, " P%I64u=%x", idx, regs.p[idx]);
    }
    str8_list_pushf(arena, out, " cc=%x\n", regs.cc);
    for EachIndex(idx, regs.call_depth)
    {
      str8_list_pushf(arena, out, "      ra[%I64u] = 0x%I64x\n", idx, regs.ra[idx]);
    }
    
    //- jj: code at the program counter, & the way a memory cache reads it: as blocks of various sizes
    {
      U8 code[16] = {0};
      U64 code_read = dmn_process_read(process, r1u64(regs.pc, regs.pc+sizeof(code)), code);
      str8_list_pushf(arena, out, "      code(%I64u):", code_read);
      for EachElement(idx, code)
      {
        str8_list_pushf(arena, out, " %02x", code[idx]);
      }
      str8_list_pushf(arena, out, "\n");
      U64 sizes[] = {0xc0, KB(4), KB(16), KB(64)};
      for EachElement(idx, sizes)
      {
        U8 *block = push_array(arena, U8, sizes[idx]);
        U64 block_base = regs.pc & ~(U64)0xfff;
        U64 block_read = dmn_process_read(process, r1u64(block_base, block_base + sizes[idx]), block);
        str8_list_pushf(arena, out, "      code read of 0x%I64x bytes at 0x%I64x: %I64u\n", sizes[idx], block_base, block_read);
      }
    }
    
    //- jj: the thread's stack - local memory at its stack pointer (R1) - straight from the agent, & as a segment of the process
    {
      U32 direct[4] = {0};
      U32 via_seg[4] = {0};
      U8 *page = push_array(arena, U8, KB(4));
      CUDBGResult direct_result = lnx_dmn_cuda_read_memory(CUDA_SegKind_Local, lane_id, regs.r[1], direct, sizeof(direct));
      U64 seg_read = dmn_process_read(process, r1u64(stack_vaddr, stack_vaddr + sizeof(via_seg)), via_seg);
      U64 page_read = dmn_process_read(process, r1u64(stack_vaddr & ~(U64)0xfff, (stack_vaddr & ~(U64)0xfff) + KB(4)), page);
      U32 *in_page = (U32 *)(page + (stack_vaddr & 0xfff));
      str8_list_pushf(arena, out, "      stack @R1=0x%x: direct=%s %08x %08x %08x %08x | segment read=%I64u %08x %08x %08x %08x | page read=%I64u %08x %08x %08x %08x\n",
                      regs.r[1], cudbgGetErrorString(direct_result), direct[0], direct[1], direct[2], direct[3],
                      seg_read, via_seg[0], via_seg[1], via_seg[2], via_seg[3],
                      page_read, in_page[0], in_page[1], in_page[2], in_page[3]);
      U64 sizes[] = {KB(4), KB(16), KB(64), KB(256), MB(1)};
      for EachElement(idx, sizes)
      {
        U8 *block = push_array(arena, U8, sizes[idx]);
        U64 block_base = stack_vaddr & ~(sizes[idx]-1);
        U64 begin_us = now_time_us();
        U64 block_read = dmn_process_read(process, r1u64(block_base, block_base + sizes[idx]), block);
        U64 end_us = now_time_us();
        U32 *at = (U32 *)(block + (stack_vaddr - block_base));
        str8_list_pushf(arena, out, "      stack block read of 0x%I64x at 0x%I64x: %I64u bytes in %I64u us; at R1: %08x %08x %08x\n", sizes[idx], block_base, block_read, end_us-begin_us, at[0], at[1], at[2]);
      }
    }
    
    //- jj: the block's shared memory, straight from the agent, & as a segment of the process
    {
      CUDBGWarpResources resources = {0};
      CUDBGResult resources_result = lnx_dmn_cudbg.readWarpResources(regs.dev, regs.sm, regs.wp, &resources);
      U32 direct[4] = {0};
      CUDBGResult direct_result = lnx_dmn_cuda_read_memory(CUDA_SegKind_Shared, lane_id, 0, direct, sizeof(direct));
      str8_list_pushf(arena, out, "      shared: resources=%s size=%u regs=%u; direct read of 16 bytes: %s %u %u %u %u\n", cudbgGetErrorString(resources_result), resources.sharedMemSize, resources.numRegisters, cudbgGetErrorString(direct_result), direct[0], direct[1], direct[2], direct[3]);
      U64 sizes[] = {KB(4), KB(64)};
      for EachElement(idx, sizes)
      {
        U32 *block = push_array(arena, U32, sizes[idx]/sizeof(U32));
        U64 begin_us = now_time_us();
        U64 block_read = dmn_process_read(process, r1u64(regs.shared_base, regs.shared_base + sizes[idx]), block);
        U64 end_us = now_time_us();
        U64 first_nonzero = 0;
        for(;first_nonzero + 4 < sizes[idx]/sizeof(U32) && block[first_nonzero] == 0;)
        {
          first_nonzero += 1;
        }
        str8_list_pushf(arena, out, "      shared read of 0x%I64x: %I64u bytes in %I64u us; first nonzero word at 0x%I64x: %u %u %u %u\n", sizes[idx], block_read, end_us-begin_us, first_nonzero*sizeof(U32), block[first_nonzero], block[first_nonzero+1], block[first_nonzero+2], block[first_nonzero+3]);
      }
    }
    
    //- jj: kernel parameters, as a segment of the process
    {
      U8 *page = push_array(arena, U8, KB(4));
      U64 page_read = dmn_process_read(process, r1u64(regs.param_base, regs.param_base+KB(4)), page);
      str8_list_pushf(arena, out, "      param segment @0x%I64x: %I64u bytes readable\n", regs.param_base, page_read);
    }
  }
}

////////////////////////////////
//~ jj: Entry Point

internal void
entry_point(CmdLine *cmd_line)
{
  Temp scratch = scratch_begin(0, 0);
  
  //- jj: unpack command line: everything from the first non-flag on is the target's
  String8List target = {0};
  for(U64 idx = 1; idx < cmd_line->argc; idx += 1)
  {
    String8 arg = str8_cstring(cmd_line->argv[idx]);
    if(target.node_count != 0 || !str8_match(str8_prefix(arg, 1), s("-"), 0))
    {
      str8_list_push(scratch.arena, &target, arg);
    }
  }
  String8 device_bp_symbol = cmd_line_string(cmd_line, s("device_bp"));
  String8 host_bp_symbol = cmd_line_string(cmd_line, s("host_bp"));
  String8 dump_elf_path = cmd_line_string(cmd_line, s("dump_elf"));
  B32 quiet = cmd_line_has_flag(cmd_line, s("quiet"));
  B32 keep_host_bp = cmd_line_has_flag(cmd_line, s("keep_host_bp"));
  B32 emulate_ctrl = cmd_line_has_flag(cmd_line, s("emulate_ctrl"));
  B32 verify = cmd_line_has_flag(cmd_line, s("verify"));
  B32 verify_every_step = cmd_line_has_flag(cmd_line, s("verify_every_step"));
  B32 print_info = cmd_line_has_flag(cmd_line, s("info"));
  B32 has_step_extra = cmd_line_has_argument(cmd_line, s("step_extra"));
  B32 has_param_ptr = cmd_line_has_argument(cmd_line, s("param_ptr_off"));
  B32 verify_writes = cmd_line_has_flag(cmd_line, s("verify_writes"));
  U64 device_bp_off = 0;
  U64 host_bp_off = 0;
  U64 steps = 0;
  U64 max_hits = 1;
  U64 step_extra_off = 0;
  U64 param_ptr_off = 0;
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("device_bp_off")), &device_bp_off);
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("host_bp_off")), &host_bp_off);
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("steps")), &steps);
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("hits")), &max_hits);
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("step_extra")), &step_extra_off);
  try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("param_ptr_off")), &param_ptr_off);
  Arena *ptx_arena = arena_alloc();
  String8 ptx_path = {0};
  String8List step_to_strings = cmd_line_strings(cmd_line, s("step_to"));
  U64 *step_to_offs = push_array(scratch.arena, U64, step_to_strings.node_count);
  U64 step_to_count = 0;
  for EachNode(n, String8Node, step_to_strings.first)
  {
    step_to_count += !!try_u64_from_str8_c_rules(n->string, &step_to_offs[step_to_count]);
  }
  
  //- jj: launch, or attach
  U32 pid = 0;
  DMN_CtrlCtx *ctrl_ctx = dmn_ctrl_begin();
  U64 attach_pid = 0;
  if(try_u64_from_str8_c_rules(cmd_line_string(cmd_line, s("attach")), &attach_pid))
  {
    pid = dmn_ctrl_attach(ctrl_ctx, (U32)attach_pid) ? (U32)attach_pid : 0;
    printf("attached to pid %u\n", pid);
  }
  else if(target.node_count != 0)
  {
    ProcessLaunchParams params = {0};
    params.cmd_line    = target;
    params.path        = get_current_path(scratch.arena);
    params.inherit_env = 1;
    pid = dmn_ctrl_launch(ctrl_ctx, &params);
    printf("launched pid %u\n", pid);
  }
  else
  {
    fprintf(stderr, "usage: cuda_scratch [flags] <target> [args...]\n");
  }
  
  //- jj: run until the last process exits
  B32 started = 0;
  U64 process_count = 0;
  U64 hits = 0;
  U64 steps_left = 0;
  U64 step_to_idx = 0;
  U64 step_to_base_vaddr = 0;
  B32 step_to_active = 0;
  B32 seen_main_module = 0;
  DMN_Trap device_trap = {.id = 0x1234};
  DMN_Trap host_trap = {.id = 0x4321};
  B32 device_trap_active = 0;
  B32 host_trap_active = 0;
  DMN_Handle step_thread = {0};
  DMN_Handle pending_host_step_thread = {0};
  U64 run_idx = 0;
  for(B32 done = (pid == 0); !done; run_idx += 1)
  {
    Temp temp = temp_begin(scratch.arena);
    String8List out = {0};
    
    //- jj: set up run: step a host thread off of its breakpoint with no traps set, like the control layer does
    DMN_RunCtrls ctrls = {0};
    DMN_Trap step_to_trap = {0};
    DMN_Trap step_extra_trap = {0};
    if(!dmn_handle_match(pending_host_step_thread, dmn_handle_zero()))
    {
      ctrls.single_step_thread = pending_host_step_thread;
      ctrls.run_entities = &ctrls.single_step_thread;
      ctrls.run_entity_count = 1;
      ctrls.run_entities_are_unfrozen = 1;
      pending_host_step_thread = dmn_handle_zero();
    }
    
    //- jj: set up run: active breakpoints; a single step of the device thread, or a step of it to an offset
    else
    {
      if(device_trap_active)
      {
        dmn_trap_chunk_list_push(temp.arena, &ctrls.traps, 8, &device_trap);
      }
      if(host_trap_active)
      {
        dmn_trap_chunk_list_push(temp.arena, &ctrls.traps, 8, &host_trap);
      }
      if(steps_left != 0)
      {
        ctrls.single_step_thread = step_thread;
      }
      if(steps_left == 0 && step_to_active)
      {
        step_to_trap.process = device_trap.process;
        step_to_trap.vaddr   = step_to_base_vaddr + step_to_offs[step_to_idx];
        dmn_trap_chunk_list_push(temp.arena, &ctrls.traps, 8, &step_to_trap);
        ctrls.priority_thread = step_thread;
      }
      if(steps_left == 0 && step_to_active && has_step_extra)
      {
        step_extra_trap.process = device_trap.process;
        step_extra_trap.vaddr   = step_to_base_vaddr + step_extra_off;
        dmn_trap_chunk_list_push(temp.arena, &ctrls.traps, 8, &step_extra_trap);
      }
    }
    
    //- jj: run
    U64 run_begin_us = now_time_us();
    DMN_EventList events = dmn_ctrl_run(temp.arena, ctrl_ctx, &ctrls);
    U64 run_us = now_time_us() - run_begin_us;
    
    //- jj: print & react to events
    for EachNode(n, DMN_EventNode, events.first)
    {
      DMN_Event *e = &n->v;
      B32 is_cuda_thread = (lnx_dmn_cuda_thread_from_handle(e->thread) != 0);
      B32 is_host_module_event = ((e->kind == DMN_EventKind_LoadModule || e->kind == DMN_EventKind_UnloadModule) && e->arch != Arch_cuda);
      if(!quiet || !is_host_module_event)
      {
        str8_list_pushf(temp.arena, &out, "[%4I64u] %-18S proc=%I64x thread=%I64x module=%I64x arch=%S addr=0x%I64x size=0x%I64x ip=0x%I64x code=%u user_data=%I64u str=\"%S\"\n",
                        run_idx, dmn_event_kind_string_table[e->kind], e->process.u64[0], e->thread.u64[0], e->module.u64[0], string_from_arch(e->arch),
                        e->address, e->size, e->instruction_pointer, e->code, e->user_data, e->string);
      }
      switch(e->kind)
      {
        default:{}break;
        case DMN_EventKind_CreateProcess:
        {
          process_count += 1;
          started = 1;
        }break;
        case DMN_EventKind_ExitProcess:
        {
          process_count -= 1;
        }break;
        case DMN_EventKind_Error:
        {
          steps_left = 0;
          if(e->error_kind == DMN_ErrorKind_NotAttached)
          {
            started = 1;
            process_count = 0;
          }
        }break;
        
        //- jj: first module of the host -> set host breakpoint
        case DMN_EventKind_LoadModule:
        if(e->arch != Arch_cuda && !seen_main_module)
        {
          seen_main_module = 1;
          U64 voff = (host_bp_symbol.size != 0) ? symbol_vaddr_from_elf_path(temp.arena, e->string, host_bp_symbol) : 0;
          if(voff != 0)
          {
            host_trap.process = e->process;
            host_trap.vaddr   = e->address + voff + host_bp_off;
            host_trap_active  = 1;
            str8_list_pushf(temp.arena, &out, "  -> host trap at 0x%I64x (%S)\n", host_trap.vaddr, host_bp_symbol);
          }
        }
        
        //- jj: device module -> set device breakpoint
        else if(e->arch == Arch_cuda)
        {
          U64 vaddr = (device_bp_symbol.size != 0 && !device_trap_active && hits < max_hits) ? symbol_vaddr_from_elf_path(temp.arena, e->string, device_bp_symbol) : 0;
          if(vaddr != 0)
          {
            device_trap.process = e->process;
            device_trap.vaddr   = vaddr + device_bp_off;
            device_trap_active  = 1;
            str8_list_pushf(temp.arena, &out, "  -> device trap at 0x%I64x (%S+0x%I64x)\n", device_trap.vaddr, device_bp_symbol, device_bp_off);
          }
          // jj: its ptx is stored too, as text, under a name of its own
          String8 image = data_from_file_path(temp.arena, e->string);
          if(dump_elf_path.size != 0) { write_data_to_file_path(dump_elf_path, image); }
          ELF_Bin bin = elf_bin_from_data(temp.arena, image);
          for EachIndex(shdr_idx, bin.shdrs.count)
          {
            ELF_Shdr64 *shdr = &bin.shdrs.v[shdr_idx];
            if(cuda_section_name_is_ptx(elf_name_from_shdr64(image, &bin, shdr)))
            {
              arena_clear(ptx_arena);
              ptx_path = cuda_ptx_path_from_image_path(ptx_arena, e->string, str8_substr(image, r1u64(shdr->sh_offset, shdr->sh_offset + shdr->sh_size)));
            }
          }
          String8 ptx = data_from_file_path(temp.arena, ptx_path);
          U64 ptx_line_count = 0;
          U64 ptx_nul_count = 0;
          for EachIndex(idx, ptx.size)
          {
            ptx_line_count += (ptx.str[idx] == '\n');
            ptx_nul_count  += (ptx.str[idx] == 0);
          }
          str8_list_pushf(temp.arena, &out, "  -> image %S: ptx stored: %I64u lines, %I64u NULs\n", str8_skip_last_slash(e->string), ptx_line_count, ptx_nul_count);
        }break;
        
        //- jj: device module unloaded -> its image goes; its ptx stays, for the next run
        case DMN_EventKind_UnloadModule:
        if(str8_ends_with(e->string, str8_lit(".cuda.elf"), 0))
        {
          str8_list_pushf(temp.arena, &out, "  -> image unloaded: image %s, ptx %s\n", file_path_exists(e->string) ? "left behind" : "deleted", file_path_exists(ptx_path) ? "kept" : "gone");
        }break;
        
        //- jj: a step to an offset arrived
        case DMN_EventKind_Breakpoint:
        if(e->user_data == 0 && step_to_active)
        {
          str8_list_pushf(temp.arena, &out, "  -> step to +0x%I64x arrived at 0x%I64x (%I64u us)\n", step_to_offs[step_to_idx], e->instruction_pointer, run_us);
          print_cuda_thread(temp.arena, &out, e->process, e->thread, 0);
          if(verify)
          {
            verify_cuda_mirror(temp.arena, &out);
          }
          step_to_idx += 1;
          step_to_active = (step_to_idx < step_to_count);
        }
        
        //- jj: host breakpoint was hit
        else if(e->user_data == host_trap.id)
        {
          X64_RegBlock host_regs = {0};
          U8 code[8] = {0};
          dmn_thread_read_reg_block(e->thread, &host_regs);
          dmn_process_read(e->process, r1u64(host_regs.rip, host_regs.rip+sizeof(code)), code);
          str8_list_pushf(temp.arena, &out, "  -> host breakpoint hit: rip=0x%I64x rsp=0x%I64x code=%02x %02x %02x %02x\n", host_regs.rip, host_regs.rsp, code[0], code[1], code[2], code[3]);
          host_trap_active = keep_host_bp;
          if(emulate_ctrl)
          {
            pending_host_step_thread = e->thread;
          }
        }
        
        //- jj: device breakpoint was hit
        else
        {
          hits += 1;
          str8_list_pushf(temp.arena, &out, "  -> breakpoint hit #%I64u (run took %I64u us)\n", hits, run_us);
          print_cuda_thread(temp.arena, &out, e->process, e->thread, 1);
          if(verify)
          {
            verify_cuda_mirror(temp.arena, &out);
          }
          
          // jj: --info -> walk the device state tables, read the way upper layers read them: as process memory
          if(print_info)
          {
            U64 begin_us = now_time_us();
            CUDA_InfoHeader header = {0};
            U64 header_read = dmn_process_read(e->process, r1u64(cuda_info_addr_make(CUDA_InfoTable_Header, 0), cuda_info_addr_make(CUDA_InfoTable_Header, sizeof(header))), &header);
            U64 header_us = now_time_us() - begin_us;
            str8_list_pushf(temp.arena, &out, "  info: header read=%I64u (%I64u us) magic_ok=%i gen=%I64u suspended=%I64u devices=%I64u kernels=%I64u groups=%I64u threads=%I64u capacity=%I64u debugger threads=%I64u/%I64u\n",
                            header_read, header_us, (int)(header.magic == CUDA_INFO_MAGIC), header.gen, header.is_suspended, header.device_count, header.kernel_count, header.group_count, header.thread_count,
                            header.thread_capacity, header.debugger_thread_count, header.debugger_thread_limit);
            CUDA_InfoKernel *kernels = push_array(temp.arena, CUDA_InfoKernel, header.kernel_count);
            CUDA_InfoGroup *groups = push_array(temp.arena, CUDA_InfoGroup, header.group_count);
            CUDA_InfoWarp *warps = push_array(temp.arena, CUDA_InfoWarp, header.warp_count);
            dmn_process_read(e->process, r1u64(cuda_info_addr_make(CUDA_InfoTable_Kernels, 0), cuda_info_addr_make(CUDA_InfoTable_Kernels, sizeof(CUDA_InfoKernel)*header.kernel_count)), kernels);
            dmn_process_read(e->process, r1u64(cuda_info_addr_make(CUDA_InfoTable_Groups, 0), cuda_info_addr_make(CUDA_InfoTable_Groups, sizeof(CUDA_InfoGroup)*header.group_count)), groups);
            U64 warps_read = dmn_process_read(e->process, r1u64(cuda_info_addr_make(CUDA_InfoTable_Warps, 0), cuda_info_addr_make(CUDA_InfoTable_Warps, sizeof(CUDA_InfoWarp)*header.warp_count)), warps);
            
            // jj: kernels, their groups, & each group's threads: must be in order of block & thread index
            U64 walk_begin_us = now_time_us();
            U64 threads_seen = 0;
            U64 threads_out_of_order = 0;
            U64 threads_at_breakpoint = 0;
            U64 debugger_threads = 0;
            U64 table_mismatches = 0;
            for EachIndex(kernel_idx, header.kernel_count)
            {
              CUDA_InfoKernel *kernel = &kernels[kernel_idx];
              str8_list_pushf(temp.arena, &out, "  info: kernel %I64u: dev=%u grid=%I64u entry=0x%I64x (%S) grid_dim=(%u,%u,%u) block_dim=(%u,%u,%u) threads=%I64u blocks=%I64u groups=%I64u host_tid=%u flags=%x\n",
                              kernel_idx, kernel->dev, kernel->grid_id, kernel->entry_vaddr, lnx_dmn_cuda_symbol_name_from_vaddr(kernel->entry_vaddr),
                              kernel->grid_dim.x, kernel->grid_dim.y, kernel->grid_dim.z, kernel->block_dim.x, kernel->block_dim.y, kernel->block_dim.z,
                              kernel->thread_count, kernel->block_count, kernel->group_count, kernel->host_tid, kernel->flags);
              for(U64 group_idx = kernel->first_group_idx; group_idx < kernel->first_group_idx + kernel->group_count; group_idx += 1)
              {
                CUDA_InfoGroup *group = &groups[group_idx];
                CUDA_InfoThread *threads = push_array(temp.arena, CUDA_InfoThread, group->thread_count);
                U64 threads_vaddr = cuda_info_addr_make(CUDA_InfoTable_Threads, sizeof(CUDA_InfoThread)*group->first_thread_idx);
                U64 threads_read = dmn_process_read(e->process, r1u64(threads_vaddr, threads_vaddr + sizeof(CUDA_InfoThread)*group->thread_count), threads);
                table_mismatches += (threads_read != sizeof(CUDA_InfoThread)*group->thread_count);
                if(verify && threads_read >= 2*sizeof(CUDA_InfoThread))
                {
                  // A partial read across a record boundary must agree with the whole table.
                  U8 part[sizeof(CUDA_InfoThread)];
                  U64 off = sizeof(CUDA_InfoThread)-3;
                  U64 got = dmn_process_read(e->process, r1u64(threads_vaddr + off, threads_vaddr + off + sizeof(part)), part);
                  table_mismatches += (got != sizeof(part) || !MemoryMatch(part, (U8 *)threads + off, sizeof(part)));
                }
                for EachIndex(thread_idx, threads_read/sizeof(CUDA_InfoThread))
                {
                  CUDA_InfoThread *t = &threads[thread_idx];
                  CUDA_InfoThread *prev = &threads[thread_idx ? thread_idx-1 : 0];
                  B32 ordered = (t->vaddr == group->vaddr && t->grid_id == kernel->grid_id);
                  if(ordered && thread_idx != 0)
                  {
                    ordered = (cuda_linear_idx_from_dim3(prev->block_idx, kernel->grid_dim)*4096 + cuda_linear_idx_from_dim3(prev->thread_idx, kernel->block_dim) <
                               cuda_linear_idx_from_dim3(t->block_idx, kernel->grid_dim)*4096 + cuda_linear_idx_from_dim3(t->thread_idx, kernel->block_dim));
                  }
                  threads_seen += 1;
                  threads_out_of_order += !ordered;
                  if(verify)
                  {
                    CUDA_SegAddr addr = {0};
                    cuda_seg_addr_unpack(t->regs_vaddr, &addr);
                    LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(addr.slot);
                    U32 ln = cuda_lane_coords_from_id(addr.slot).ln;
                    table_mismatches += (addr.kind != CUDA_SegKind_Regs || warp == 0 || t->kernel_idx != kernel_idx ||
                                         t->vaddr != warp->pcs[ln] || !MemoryMatchStruct(&t->block_idx, &warp->block_idx) ||
                                         cuda_linear_idx_from_dim3(t->thread_idx, kernel->block_dim) != cuda_linear_idx_from_dim3(warp->base_thread_idx, kernel->block_dim) + ln ||
                                         !!(t->flags & CUDA_InfoThreadFlag_Active) != !!(warp->active_lanes & (1u<<ln)));
                  }
                  threads_at_breakpoint += !!(t->flags & CUDA_InfoThreadFlag_AtBreakpoint);
                  debugger_threads += !!(t->flags & CUDA_InfoThreadFlag_DebuggerThread);
                }
                if(group_idx - kernel->first_group_idx < 12)
                {
                  CUDA_InfoThread *first = &threads[0];
                  CUDA_InfoThread *last = &threads[group->thread_count-1];
                  str8_list_pushf(temp.arena, &out, "  info:   group %I64u: pc=0x%I64x threads=%I64u blocks=%I64u block (%u,%u,%u)..(%u,%u,%u) flags=%x exc=%u | first: block (%u,%u,%u) thread (%u,%u,%u) | last: block (%u,%u,%u) thread (%u,%u,%u)\n",
                                  group_idx, group->vaddr, group->thread_count, group->block_count,
                                  group->first_block_idx.x, group->first_block_idx.y, group->first_block_idx.z, group->last_block_idx.x, group->last_block_idx.y, group->last_block_idx.z, group->flags, group->exception,
                                  first->block_idx.x, first->block_idx.y, first->block_idx.z, first->thread_idx.x, first->thread_idx.y, first->thread_idx.z,
                                  last->block_idx.x, last->block_idx.y, last->block_idx.z, last->thread_idx.x, last->thread_idx.y, last->thread_idx.z);
                }
              }
            }
            U64 walk_us = now_time_us() - walk_begin_us;
            
            // jj: warps: must be in order of kernel, block & thread index, and refer to groups of their kernel
            U64 warp_lanes = 0;
            U64 warp_debugger_lanes = 0;
            U64 warps_diverged = 0;
            U64 warps_at_breakpoint = 0;
            U64 warps_out_of_order = 0;
            U64 bad_group_refs = 0;
            for EachIndex(warp_idx, (warps_read != 0) ? header.warp_count : 0)
            {
              CUDA_InfoWarp *warp = &warps[warp_idx];
              CUDA_InfoWarp *prev = &warps[warp_idx ? warp_idx-1 : 0];
              S32 compare = (prev->kernel_idx != warp->kernel_idx) ? (prev->kernel_idx < warp->kernel_idx ? -1 : +1) : cuda_dim3_compare(prev->block_idx, warp->block_idx);
              if(compare == 0)
              {
                compare = cuda_dim3_compare(prev->base_thread_idx, warp->base_thread_idx);
              }
              warp_lanes += count_bits_set32(warp->valid_lanes);
              warp_debugger_lanes += count_bits_set32(warp->debugger_thread_lanes);
              warps_diverged += !!(warp->flags & CUDA_InfoWarpFlag_Diverged);
              warps_at_breakpoint += !!(warp->flags & CUDA_InfoWarpFlag_AtBreakpoint);
              warps_out_of_order += (warp_idx != 0 && compare >= 0);
              for(U32 ln = 0; ln < CUDA_MAX_LANES_PER_WARP; ln += 1)
              {
                bad_group_refs += ((warp->valid_lanes & (1u<<ln)) && (warp->lane_group_idxs[ln] >= header.group_count || groups[warp->lane_group_idxs[ln]].kernel_idx != warp->kernel_idx));
              }
            }
            table_mismatches += (threads_seen != header.thread_count || warp_lanes != threads_seen ||
                                 debugger_threads != header.debugger_thread_count || warp_debugger_lanes != debugger_threads);
            str8_list_pushf(temp.arena, &out, "  verify: thread table: %I64u mismatches\n", table_mismatches);
            str8_list_pushf(temp.arena, &out, "  info: warps=%I64u (read %I64u bytes) lanes=%I64u diverged=%I64u at breakpoint=%I64u debugger-thread lanes=%I64u; %I64u out of order, %I64u bad location refs\n",
                            header.warp_count, warps_read, warp_lanes, warps_diverged, warps_at_breakpoint, warp_debugger_lanes, warps_out_of_order, bad_group_refs);
            str8_list_pushf(temp.arena, &out, "  info: walked %I64u threads in %I64u us; %I64u out of order; %I64u at a breakpoint; %I64u debugger threads\n",
                            threads_seen, walk_us, threads_out_of_order, threads_at_breakpoint, debugger_threads);
          }
          
          // jj: --param_ptr_off -> read device memory through a pointer parameter, the way upper layers do: as process memory
          if(has_param_ptr)
          {
            CUDA_RegBlock regs = {0};
            U64 ptr = 0;
            U32 words[4] = {0};
            dmn_thread_read_reg_block(e->thread, &regs);
            dmn_process_read(e->process, r1u64(regs.param_base + param_ptr_off, regs.param_base + param_ptr_off + sizeof(ptr)), &ptr);
            U64 words_read = dmn_process_read(e->process, r1u64(ptr, ptr + sizeof(words)), words);
            str8_list_pushf(temp.arena, &out, "  device memory @0x%I64x: %I64u bytes: %08x %08x %08x %08x\n", ptr, words_read, words[0], words[1], words[2], words[3]);
            
            // jj: --verify_writes -> flip a bit of each kind of state, & flip it back
            U64 regs_vaddr = cuda_seg_addr_make(CUDA_SegKind_Regs, cuda_lane_id_make(regs.dev, regs.sm, regs.wp, regs.ln), 0);
            struct
            {
              String8 name;
              U64 vaddr;
            }
            write_table[] =
            {
              {str8_lit_comp("register"),  regs_vaddr + OffsetOf(CUDA_RegBlock, r)},
              {str8_lit_comp("predicate"), regs_vaddr + OffsetOf(CUDA_RegBlock, p)},
              {str8_lit_comp("stack"),     regs.local_base + regs.r[1]},
              {str8_lit_comp("parameter"), regs.param_base + param_ptr_off},
              {str8_lit_comp("shared"),    regs.shared_base},
              {str8_lit_comp("device"),    ptr},
            };
            for EachIndex(idx, verify_writes ? ArrayCount(write_table) : 0)
            {
              // NOTE(jj): registers are flipped as process memory, & flipped back by writing the thread's register
              // block. each write is read back twice: through the demon's caches, then (those dropped) from the device.
              Rng1U64 range = r1u64(write_table[idx].vaddr, write_table[idx].vaddr + sizeof(U32));
              B32 is_register = (range.min - regs_vaddr < sizeof(regs));
              U32 values[3] = {0};
              U32 device_value = 0;
              B32 good = 1;
              dmn_process_read(e->process, range, &values[0]);
              for EachIndex(pass_idx, 2)
              {
                U32 value = values[0] ^ (pass_idx == 0);
                B32 wrote = (is_register && pass_idx == 1) ? dmn_thread_write_reg_block(e->thread, &regs) : dmn_process_write(e->process, range, &value);
                dmn_process_read(e->process, range, &values[1+pass_idx]);
                lnx_dmn_cuda_stop_caches_reset();
                dmn_process_read(e->process, range, &device_value);
                good = (good && wrote && values[1+pass_idx] == value && device_value == value);
              }
              str8_list_pushf(temp.arena, &out, "  write %S @0x%I64x: %08x -> %08x -> %08x good=%i\n", write_table[idx].name, write_table[idx].vaddr, values[0], values[1], values[2], good);
            }
          }
          
          // jj: last hit -> remove the breakpoint; begin stepping
          if(hits >= max_hits)
          {
            device_trap_active = 0;
            step_to_active = (step_to_count != 0);
            step_to_base_vaddr = device_trap.vaddr - device_bp_off;
          }
          steps_left = steps;
          step_thread = e->thread;
        }break;
        
        //- jj: a single step completed
        case DMN_EventKind_SingleStep:
        if(is_cuda_thread)
        {
          str8_list_pushf(temp.arena, &out, "  -> single step done (%I64u us), %I64u left\n", run_us, steps_left-1);
          print_cuda_thread(temp.arena, &out, e->process, e->thread, steps_left == 1);
          if(verify && (steps_left == 1 || verify_every_step))
          {
            verify_cuda_mirror(temp.arena, &out);
          }
          steps_left -= (steps_left != 0);
        }
        else
        {
          str8_list_pushf(temp.arena, &out, "  -> host single step done\n");
        }break;
        
        //- jj: a step to an offset ended in a halt
        case DMN_EventKind_Halt:
        if(step_to_active)
        {
          str8_list_pushf(temp.arena, &out, "  -> halt while stepping (%I64u us)\n", run_us);
          step_to_active = 0;
        }break;
        
        //- jj: device exception, or a trap which was compiled into device code
        case DMN_EventKind_Exception:
        case DMN_EventKind_Trap:
        if(is_cuda_thread)
        {
          print_cuda_thread(temp.arena, &out, e->process, e->thread, 1);
          
          // jj: exception -> which lanes of the warp does the device itself blame?
          if(e->kind == DMN_EventKind_Exception)
          {
            CUDA_LaneCoords coords = cuda_lane_coords_from_id(lnx_dmn_cuda_thread_from_handle(e->thread)->lane_id);
            CUDBGWarpState state = {0};
            U32 blamed_lanes = 0;
            lnx_dmn_cudbg.readWarpState(coords.dev, coords.sm, coords.wp, &state);
            for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
            {
              blamed_lanes |= (U32)(state.lane[ln].exception != CUDBG_EXCEPTION_NONE) << ln;
            }
            str8_list_pushf(temp.arena, &out, "  -> exception: device blames lanes %08x of valid %08x active %08x; error pc valid=%u 0x%I64x\n", blamed_lanes, state.validLanes, state.activeLanes, state.errorPCValid, (U64)state.errorPC);
          }
        }break;
      }
    }
    
    //- jj: attached, & done with the breakpoint -> detach; the next run reports the process as gone
    if(attach_pid != 0 && hits >= max_hits && steps_left == 0 && !step_to_active)
    {
      str8_list_pushf(temp.arena, &out, "  -> detach: %i\n", (int)dmn_ctrl_detach(ctrl_ctx, device_trap.process));
      attach_pid = 0;
    }
    
    //- jj: flush output
    String8 text = str8_list_join(temp.arena, &out, 0);
    printf("%.*s", str8_varg(text));
    fflush(stdout);
    done = (run_idx+1 >= 100000 || (started && process_count == 0));
    temp_end(temp);
  }
  
  scratch_end(scratch);
}
