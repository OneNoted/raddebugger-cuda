// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

#ifndef LINUX_DEMON_CUDA_H
#define LINUX_DEMON_CUDA_H

////////////////////////////////
//~ jj: CUDA Device Debugging (Linux Demon Extension)
//
// The CUDA driver of a debuggee brings up a debug agent for its debugger; the
// agent answers NVIDIA's debugger API (`lnx_dmn_cudbg`). Device state is mapped
// onto the demon: device ELF images are modules, CUDA threads are threads with
// a `CUDA_RegBlock`, traps in device code are device breakpoints.
//
// Devices run far more threads than can be demon threads, so only a handful
// are: the ones which stops are attributed to, & the ones which a caller asked
// for. Every warp is mirrored (`LNX_DMN_CudaWarp`), and the mirror & any lane's
// registers are synthetic process memory (`CUDA_SegKind_Info`, `_Regs`).
//
// A run with ID-less traps in device code is a step: only the prioritized
// thread's warp is resumed, and everything else on the devices stays frozen.

////////////////////////////////
//~ jj: Linux Includes

#include <sys/eventfd.h>

////////////////////////////////
//~ jj: CUDA Debugger API

#include "third_party/cuda_debugger/cudadebugger.h"
#include "third_party/cuda_debugger/libcudbg.h"

////////////////////////////////
//~ jj: Forward Declarations

typedef struct LNX_DMN_Process LNX_DMN_Process;

////////////////////////////////
//~ jj: Device Modules

typedef struct LNX_DMN_CudaSymbol LNX_DMN_CudaSymbol;
struct LNX_DMN_CudaSymbol
{
  String8 name;
  Rng1U64 vaddr_range;
  ELF_SymType type;
};

typedef struct LNX_DMN_CudaSymbolArray LNX_DMN_CudaSymbolArray;
struct LNX_DMN_CudaSymbolArray
{
  LNX_DMN_CudaSymbol *v;
  U64 count;
};

typedef struct LNX_DMN_CudaModule LNX_DMN_CudaModule;
struct LNX_DMN_CudaModule
{
  LNX_DMN_CudaModule *next;
  LNX_DMN_CudaModule *prev;
  Arena *arena;
  U32 dev;
  U64 elf_handle;
  Rng1U64 vaddr_range;
  String8 path;
  LNX_DMN_CudaSymbolArray symbols;
  U8 *code;
};

////////////////////////////////
//~ jj: Device Mirror
//
// The state of every warp slot of a device, as of the last time the devices
// were suspended. Indexed by `sm*warps_per_sm + wp`.

typedef struct LNX_DMN_CudaWarp LNX_DMN_CudaWarp;
struct LNX_DMN_CudaWarp
{
  // jj: zero `valid_lanes` -> nothing is running in this slot
  U64 grid_id;
  CUDA_Dim3 block_idx;
  CUDA_Dim3 base_thread_idx;
  U32 valid_lanes;
  U32 active_lanes;
  U32 exception;
  U64 error_pc;
  B32 error_pc_valid;
  B32 is_broken;
  U64 hit_bp_handle;
  U64 pcs[CUDBG_MAX_LANES];
  
  // jj: details which cost a request each; read on demand, once per stop
  U32 *lane_exceptions;
  CUDBGWarpResources *resources;
  CUDA_InfoWarp *info; // entry in the sorted warp table, if built this stop
};

typedef struct LNX_DMN_CudaDevice LNX_DMN_CudaDevice;
struct LNX_DMN_CudaDevice
{
  U32 sm_count;
  U32 warps_per_sm;
  U32 lanes_per_warp;
  U32 reg_count;
  U32 pred_count;
  CUDBGDeviceInfoSizes info_sizes;
  LNX_DMN_CudaWarp *warps;
  U64 warps_count;
  B32 mirror_is_valid;
};

////////////////////////////////
//~ jj: Device Threads

typedef U32 LNX_DMN_CudaRegSections;
enum
{
  LNX_DMN_CudaRegSection_Shallow = (1<<0),
  LNX_DMN_CudaRegSection_R       = (1<<1),
  LNX_DMN_CudaRegSection_P       = (1<<2),
  LNX_DMN_CudaRegSection_CC      = (1<<3),
  LNX_DMN_CudaRegSection_RA      = (1<<4),
  LNX_DMN_CudaRegSection_All     = (LNX_DMN_CudaRegSection_Shallow|LNX_DMN_CudaRegSection_R|LNX_DMN_CudaRegSection_P|LNX_DMN_CudaRegSection_CC|LNX_DMN_CudaRegSection_RA),
};

typedef struct LNX_DMN_CudaLaneRegs LNX_DMN_CudaLaneRegs;
struct LNX_DMN_CudaLaneRegs
{
  U64 lane_id;
  LNX_DMN_CudaRegSections sections;
  CUDA_RegBlock regs;
};

typedef struct LNX_DMN_CudaThreadKey LNX_DMN_CudaThreadKey;
struct LNX_DMN_CudaThreadKey
{
  U64 grid_id;
  CUDA_Dim3 block_idx;
  CUDA_Dim3 thread_idx;
  U32 dev;
  U32 _pad;
};

typedef struct LNX_DMN_CudaThread LNX_DMN_CudaThread;
struct LNX_DMN_CudaThread
{
  LNX_DMN_CudaThread *next;
  LNX_DMN_CudaThread *prev;
  
  // jj: logical identity; stable for the lifetime of the thread
  LNX_DMN_CudaThreadKey key;
  
  // jj: physical coordinates & shallow state, as of the last refresh
  U64 lane_id;
  U64 pc;
  U32 exception;
  
  // jj: when this thread last mattered to a caller; the least recently used threads are dropped first
  U64 use_serial;
  
  // jj: register state; each section is read on demand, once per stop
  LNX_DMN_CudaLaneRegs *regs;
};

////////////////////////////////
//~ jj: Per-Stop Caches

typedef struct LNX_DMN_CudaGrid LNX_DMN_CudaGrid;
struct LNX_DMN_CudaGrid
{
  LNX_DMN_CudaGrid *next;
  U32 dev;
  U64 grid_id;
  B32 good;
  B32 is_system;
  CUDA_Dim3 grid_dim;
  CUDA_Dim3 block_dim;
  CUDBGGridInfo info;
};

typedef struct LNX_DMN_CudaLocalFloor LNX_DMN_CudaLocalFloor;
struct LNX_DMN_CudaLocalFloor
{
  LNX_DMN_CudaLocalFloor *next;
  U64 lane_id;
  U64 floor;
};

////////////////////////////////
//~ jj: Device State Tables

typedef struct LNX_DMN_CudaInfo LNX_DMN_CudaInfo;
struct LNX_DMN_CudaInfo
{
  CUDA_InfoHeader header;
  CUDA_InfoKernel *kernels;
  CUDA_InfoGroup *groups;
  U32 *thread_lane_ids; // in thread table order, expanded to CUDA_InfoThread on read
  CUDA_InfoWarp *warps;
};

typedef struct LNX_DMN_CudaInfoRun LNX_DMN_CudaInfoRun;
struct LNX_DMN_CudaInfoRun
{
  LNX_DMN_CudaGrid *grid;
  LNX_DMN_CudaWarp *warp;
  U64 vaddr;
  U64 block_linear_idx;
  U64 first_thread_linear_idx;
  U64 warp_lane_id;
  U64 warp_seq;
  U32 lanes;
};

////////////////////////////////
//~ jj: Device Breakpoints

typedef struct LNX_DMN_CudaBreakpoint LNX_DMN_CudaBreakpoint;
struct LNX_DMN_CudaBreakpoint
{
  LNX_DMN_CudaBreakpoint *next;
  LNX_DMN_CudaBreakpoint *prev;
  U32 dev;
  U64 vaddr;
  U64 handle;
  B32 is_wanted;
};

////////////////////////////////
//~ jj: Device Stops

typedef struct LNX_DMN_CudaStop LNX_DMN_CudaStop;
struct LNX_DMN_CudaStop
{
  // jj: cause
  DMN_EventKind kind;
  U32 exception;
  U64 vaddr;
  U64 trap_id;
  
  // jj: lane which the cause is attributed to
  B32 has_lane;
  B32 is_focus;
  U64 lane_id;
  U64 grid_id;
  CUDA_Dim3 block_idx;
  U64 thread_linear_idx;
};

typedef struct LNX_DMN_CudaStopArray LNX_DMN_CudaStopArray;
struct LNX_DMN_CudaStopArray
{
  LNX_DMN_CudaStop *v;
  U64 count;
};

////////////////////////////////
//~ jj: State Bundle

typedef struct LNX_DMN_CudaState LNX_DMN_CudaState;
struct LNX_DMN_CudaState
{
  Arena *arena;
  
  // jj: guards everything below; other threads only read registers & memory, while the control thread is not running debuggees
  Mutex mutex;
  
  // jj: debuggee, & its session with the debug agent
  LNX_DMN_Process *process;
  Arena *session_arena;
  B32 is_connected;
  B32 is_initialized;
  B32 is_broken;
  B32 attach_is_pending;
  
  // jj: debug agent client
  U32 session_id;
  int pipe_fds[LNX_DMN_CudaPipe_COUNT];
  String8 pid_dir;
  String8 session_dir;
  String8 pipe_paths[LNX_DMN_CudaPipe_COUNT];
  U64 resume_flag_vaddr;
  B32 detach_pending;
  
  // jj: host stops
  int child_event_fd;
  struct sigaction saved_sigchld;
  
  // jj: devices
  LNX_DMN_CudaDevice devices[CUDA_MAX_DEVICES];
  U32 devices_count;
  B32 devices_suspended;
  B32 devices_ran_since_scan;
  B32 device_stop_pending;
  B32 mirror_is_stale;
  
  // jj: modules
  LNX_DMN_CudaModule *first_module;
  LNX_DMN_CudaModule *last_module;
  String8 cache_folder;
  String8List image_events;
  
  // jj: debugger threads
  LNX_DMN_CudaThread *first_thread;
  LNX_DMN_CudaThread *last_thread;
  U64 thread_count;
  U64 max_threads;
  U64 use_serial;
  DMN_Handle focus_thread;
  
  // jj: breakpoints
  LNX_DMN_CudaBreakpoint *first_bp;
  LNX_DMN_CudaBreakpoint *last_bp;
  LNX_DMN_CudaBreakpoint *free_bp;
  U64 bp_count;
  
  // jj: per-stop caches
  Arena *stop_arena;
  U64 stop_gen;
  LNX_DMN_CudaGrid *first_grid;
  LNX_DMN_CudaInfo *info;
  LNX_DMN_CudaLaneRegs *scratch_regs;
  LNX_DMN_CudaLocalFloor *local_floor_slots[64];
  
  // jj: stepping one device thread
  B32 solo_is_running;
  B32 solo_needs_step;
  DMN_Handle solo_thread;
  
  // jj: request from above, which the next run carries out (see `CUDA_InfoRequest`)
  CUDA_InfoRequest request;
};

////////////////////////////////
//~ jj: Globals

global LNX_DMN_CudaState *lnx_dmn_cuda_state = 0;

////////////////////////////////
//~ jj: Debug Agent Client (linux_demon_cuda_rpc.c; it also defines `lnx_dmn_cudbg`, the `struct CUDBGAPI_st` which the agent answers)

internal B32 lnx_dmn_cuda_agent_begin(LNX_DMN_Process *process, String8 driver_path, U64 driver_base_vaddr, B32 *is_attach_out);
internal void lnx_dmn_cuda_agent_release(LNX_DMN_Process *process);
internal void lnx_dmn_cuda_agent_end(void);
internal B32 lnx_dmn_cuda_agent_poll(void);
internal B32 lnx_dmn_cuda_agent_wait(int wake_fd, sigset_t *mask);

////////////////////////////////
//~ jj: Coordinate & Name Helpers

internal CUDA_Dim3 lnx_dmn_cuda_dim3_from_cu_dim3(CuDim3 v);
internal String8 lnx_dmn_cuda_string_from_coords(Arena *arena, CUDA_Dim3 v, CUDA_Dim3 extent);
internal String8 lnx_dmn_cuda_display_name_from_symbol(Arena *arena, String8 symbol);

////////////////////////////////
//~ jj: ELF Helpers

internal LNX_DMN_CudaSymbolArray lnx_dmn_cuda_symbols_from_elf_bin(Arena *arena, String8 data, ELF_Bin *bin, ELF_ShType symtab_type);

////////////////////////////////
//~ jj: Entity Helpers

internal LNX_DMN_CudaThread *lnx_dmn_cuda_thread_from_handle(DMN_Handle handle);
internal LNX_DMN_CudaModule *lnx_dmn_cuda_module_from_vaddr_range(Rng1U64 range);
internal LNX_DMN_CudaModule *lnx_dmn_cuda_module_from_vaddr(U64 vaddr);
internal String8 lnx_dmn_cuda_symbol_name_from_vaddr(U64 vaddr);

////////////////////////////////
//~ jj: Per-Stop Caches

internal LNX_DMN_CudaGrid *lnx_dmn_cuda_grid_from_id(U32 dev, U64 grid_id);
internal void lnx_dmn_cuda_stop_caches_reset(void);

////////////////////////////////
//~ jj: Device Modules

internal void lnx_dmn_cuda_module_release(LNX_DMN_CudaModule *module);
internal void lnx_dmn_cuda_module_report_unload_and_release(Arena *arena, DMN_EventList *events, LNX_DMN_CudaModule *module);

////////////////////////////////
//~ jj: Device Mirror

//- jj: lane <-> warp
internal LNX_DMN_CudaWarp *lnx_dmn_cuda_warp_from_coords(U32 dev, U32 sm, U32 wp);
internal LNX_DMN_CudaWarp *lnx_dmn_cuda_warp_from_lane_id(U64 lane_id);
internal U64 lnx_dmn_cuda_lane_id_from_warp(U32 dev, LNX_DMN_CudaWarp *warp);
internal CUDA_Dim3 lnx_dmn_cuda_thread_idx_from_warp_lane(LNX_DMN_CudaWarp *warp, LNX_DMN_CudaGrid *grid, U32 ln);
internal B32 lnx_dmn_cuda_lane_id_from_thread_key(LNX_DMN_CudaThreadKey *key, U64 *lane_id_out);

//- jj: details which are read on demand
internal U32 lnx_dmn_cuda_exception_from_lane_id(U64 lane_id);
internal CUDBGWarpResources *lnx_dmn_cuda_resources_from_lane_id(U64 lane_id);

//- jj: refreshing
internal B32 lnx_dmn_cuda_mirror_apply_device_info(U32 dev, String8 data);
internal void lnx_dmn_cuda_mirror_refresh(void);

////////////////////////////////
//~ jj: Device Threads

internal void lnx_dmn_cuda_thread_release(LNX_DMN_CudaThread *thread);
internal void lnx_dmn_cuda_info_mark_debugger_thread(U64 lane_id, B32 is_debugger_thread);
internal void lnx_dmn_cuda_thread_report_exit_and_release(Arena *arena, DMN_EventList *events, LNX_DMN_CudaThread *thread);
internal void lnx_dmn_cuda_thread_sync_with_lane(LNX_DMN_CudaThread *thread, U64 lane_id);
internal LNX_DMN_CudaThread *lnx_dmn_cuda_thread_pin(Arena *arena, DMN_EventList *events, U64 lane_id);
internal void lnx_dmn_cuda_threads_revalidate(Arena *arena, DMN_EventList *events);
internal DMN_Handle lnx_dmn_cuda_thread_handle_from_last_use(void);

////////////////////////////////
//~ jj: Register Blocks

internal CUDA_RegBlock *lnx_dmn_cuda_regs_from_lane_id(U64 lane_id, LNX_DMN_CudaRegSections want);
internal B32 lnx_dmn_cuda_write_regs(U64 lane_id, CUDA_RegBlock *new_regs);

////////////////////////////////
//~ jj: Device State Tables

internal int lnx_dmn_cuda_info_run_compare(LNX_DMN_CudaInfoRun *a, LNX_DMN_CudaInfoRun *b);
internal int lnx_dmn_cuda_info_warp_compare(CUDA_InfoWarp *a, CUDA_InfoWarp *b);
internal LNX_DMN_CudaInfo *lnx_dmn_cuda_info_from_mirror(void);
internal void lnx_dmn_cuda_info_read_threads(LNX_DMN_CudaInfo *info, U64 off, void *dst, U64 size);

////////////////////////////////
//~ jj: Device Traps

internal B32 lnx_dmn_cuda_trap_is_device(DMN_Trap *trap);
internal DMN_Trap *lnx_dmn_cuda_trap_from_vaddr(DMN_RunCtrls *ctrls, U64 vaddr);

////////////////////////////////
//~ jj: Device Stops

internal void lnx_dmn_cuda_suspend_devices(void);
internal B32 lnx_dmn_cuda_event_list_has_stop(DMN_EventList *events);
internal void lnx_dmn_cuda_push_event_exception(Arena *arena, DMN_EventList *events, DMN_Handle thread, U64 vaddr, U32 exception);
internal void lnx_dmn_cuda_stop_offer(LNX_DMN_CudaStop *stop, LNX_DMN_CudaStop *candidate);
internal LNX_DMN_CudaStopArray lnx_dmn_cuda_stops_from_ctrls(Arena *arena, DMN_RunCtrls *ctrls);
internal void lnx_dmn_cuda_push_stop_events(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls);

////////////////////////////////
//~ jj: Stepping One Device Thread

internal B32 lnx_dmn_cuda_single_step(Arena *arena, DMN_EventList *events, LNX_DMN_CudaThread *thread);
internal B32 lnx_dmn_cuda_resume_warp(LNX_DMN_CudaThread *thread, U64 vaddr);
internal B32 lnx_dmn_cuda_push_solo_arrival_events(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls, DMN_Handle thread_handle);

////////////////////////////////
//~ jj: Device Memory

internal CUDBGResult lnx_dmn_cuda_read_memory(CUDA_SegKind kind, U64 lane_id, U64 off, void *dst, U64 size);
internal U64 lnx_dmn_cuda_read_param_memory(U64 lane_id, U64 off, void *dst, U64 size);

////////////////////////////////
//~ jj: Hooks (Called By The Linux Demon)

//- jj: layer init
internal void lnx_dmn_cuda_init(void);
internal void lnx_dmn_cuda_init_session_resources(void);

//- jj: debuggee lifetime
internal void lnx_dmn_cuda_notify_host_module_load(LNX_DMN_Process *process, String8 module_path, U64 base_vaddr);
internal void lnx_dmn_cuda_notify_process_exit(Arena *arena, DMN_EventList *events, LNX_DMN_Process *process, B32 report_events);
internal void lnx_dmn_cuda_notify_process_kill(LNX_DMN_Process *process);
internal void lnx_dmn_cuda_notify_process_detach(LNX_DMN_Process *process);
internal void lnx_dmn_cuda_notify_process_detached(LNX_DMN_Process *process, B32 detached);

//- jj: run control
internal void lnx_dmn_cuda_sigchld(int signo);
internal void lnx_dmn_cuda_wait(pid_t tid);
internal B32 lnx_dmn_cuda_prepare_run(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls);
internal void lnx_dmn_cuda_handle_stop(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls, B32 host_halted);

//- jj: introspection
internal B32 lnx_dmn_cuda_thread_read_reg_block(DMN_Handle thread, void *reg_block);
internal B32 lnx_dmn_cuda_thread_write_reg_block(DMN_Handle thread, void *reg_block);
internal B32 lnx_dmn_cuda_vaddr_is_device_only(LNX_DMN_Process *process, U64 vaddr);
internal B32 lnx_dmn_cuda_process_read(LNX_DMN_Process *process, Rng1U64 range, void *dst, U64 *size_out);
internal B32 lnx_dmn_cuda_process_write(LNX_DMN_Process *process, Rng1U64 range, void *src, B32 *good_out);

#endif // LINUX_DEMON_CUDA_H
