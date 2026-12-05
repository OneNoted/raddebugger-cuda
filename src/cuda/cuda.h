// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

#ifndef CUDA_H
#define CUDA_H

////////////////////////////////
//~ jj: CUDA Device Architecture Layer
//
// NVIDIA device code ("SASS") as a debuggee architecture: `Arch_cuda`. One
// thread is one lane of a warp; all of its state - hardware or not - is in
// `CUDA_RegBlock`, so unwinding & evaluation are functions of that block.

////////////////////////////////
//~ jj: Constants

#define CUDA_INSTRUCTION_SIZE     16
#define CUDA_REG_COUNT            256 // R0..R254, & the zero register R255 (RZ)
#define CUDA_PRED_COUNT           8   // P0..P6, & the true predicate P7 (PT)
#define CUDA_MAX_CALL_DEPTH       32
#define CUDA_SP_BYTES_PER_FRAME   16

////////////////////////////////
//~ jj: Register Block
//
// Generated from the register table (cuda.mdesk). `sp` is synthetic, & only
// shrinks with `call_depth`; `*_base` are the synthetic addresses of the thread's
// memory segments, & `ra` its return addresses (innermost caller first).

typedef struct CUDA_Dim3 CUDA_Dim3;
struct CUDA_Dim3
{
  U32 x;
  U32 y;
  U32 z;
};

////////////////////////////////
//~ jj: Generated Code

#include "cuda/generated/cuda.meta.h"

StaticAssert(OffsetOf(CUDA_RegBlock, call_depth) == 48,   g_cuda_reg_block_call_depth_off_check);
StaticAssert(OffsetOf(CUDA_RegBlock, threadIdx)  == 72,   g_cuda_reg_block_thread_idx_off_check);
StaticAssert(OffsetOf(CUDA_RegBlock, exception)  == 120,  g_cuda_reg_block_exception_off_check);
StaticAssert(OffsetOf(CUDA_RegBlock, p)          == 128,  g_cuda_reg_block_p_off_check);
StaticAssert(OffsetOf(CUDA_RegBlock, ra)         == 160,  g_cuda_reg_block_ra_off_check);
StaticAssert(OffsetOf(CUDA_RegBlock, r)          == 416,  g_cuda_reg_block_r_off_check);
StaticAssert(sizeof(CUDA_RegBlock)               == 1440, g_cuda_reg_block_size_check);

////////////////////////////////
//~ jj: Lane IDs
//
// Where a thread is right now - not who it is; only meaningful while devices
// stay suspended.
//
//   [22:19] device
//   [18:11] SM
//   [10: 5] warp
//   [ 4: 0] lane

#define CUDA_MAX_DEVICES           16
#define CUDA_MAX_SMS               256
#define CUDA_MAX_WARPS_PER_SM      64
#define CUDA_MAX_LANES_PER_WARP    32
#define CUDA_LANE_ID_DEV_SHIFT     19
#define CUDA_LANE_ID_SM_SHIFT      11
#define CUDA_LANE_ID_WP_SHIFT      5

typedef struct CUDA_LaneCoords CUDA_LaneCoords;
struct CUDA_LaneCoords
{
  U32 dev;
  U32 sm;
  U32 wp;
  U32 ln;
};

////////////////////////////////
//~ jj: Memory Segments
//
// Device code addresses segments besides the unified address space. Each (lane,
// segment) pair gets a range of synthetic addresses in the process's - above all
// real memory, below what the memory cache refuses to read:
//
//   [51:50] CUDA_SEG_ADDR_TAG
//   [49:47] CUDA_SegKind
//   [46:24] lane ID
//   [23: 0] offset into the segment
//
// `Regs` is the `CUDA_RegBlock` of any lane; `Info` holds the device state
// tables, addressed as:
//
//   [46:40] CUDA_InfoTable
//   [39: 0] offset into the table

typedef enum CUDA_SegKind
{
  CUDA_SegKind_Null,
  CUDA_SegKind_Param,
  CUDA_SegKind_Local,
  CUDA_SegKind_Shared,
  CUDA_SegKind_Regs,
  CUDA_SegKind_Info,
  CUDA_SegKind_COUNT
}
CUDA_SegKind;

#define CUDA_SEG_ADDR_TAG          0x3ull
#define CUDA_SEG_ADDR_TAG_SHIFT    50
#define CUDA_SEG_ADDR_KIND_SHIFT   47
#define CUDA_SEG_ADDR_KIND_MASK    0x7ull
#define CUDA_SEG_ADDR_SLOT_SHIFT   24
#define CUDA_SEG_ADDR_SLOT_MASK    0x7FFFFFull
#define CUDA_SEG_ADDR_OFF_MASK     0xFFFFFFull
#define CUDA_INFO_ADDR_TABLE_SHIFT 40
#define CUDA_INFO_ADDR_TABLE_MASK  0x7Full
#define CUDA_INFO_ADDR_OFF_MASK    0xFFFFFFFFFFull

typedef struct CUDA_SegAddr CUDA_SegAddr;
struct CUDA_SegAddr
{
  CUDA_SegKind kind;
  U64 slot;
  U64 off;
};

////////////////////////////////
//~ jj: Device State Tables (CUDA_SegKind_Info)
//
// Every CUDA thread on every device, as one array of fixed-size records per
// table, counted by the header - a reader only touches the pages it shows. Valid
// while devices stay suspended; `CUDA_InfoHeader::gen` changes on every rebuild.

typedef enum CUDA_InfoTable
{
  CUDA_InfoTable_Header,
  CUDA_InfoTable_Kernels,
  CUDA_InfoTable_Groups,
  CUDA_InfoTable_Threads,
  CUDA_InfoTable_Warps,
  CUDA_InfoTable_Request,
  CUDA_InfoTable_COUNT
}
CUDA_InfoTable;

#define CUDA_INFO_MAGIC   0x4f464e4941445543ull
#define CUDA_INFO_VERSION 2

////////////////////////////////
//~ jj: Device State Header

typedef struct CUDA_InfoHeader CUDA_InfoHeader;
struct CUDA_InfoHeader
{
  U64 magic;
  U64 version;
  U64 gen;
  U64 device_count;
  U64 kernel_count;
  U64 group_count;
  U64 thread_count;
  U64 is_suspended;
  U64 thread_capacity;
  U64 debugger_thread_count;
  U64 debugger_thread_limit;
  U64 warp_count;
};

////////////////////////////////
//~ jj: Device State Kernels
//
// One kernel launch; counts are of what is on the device right now.

typedef U32 CUDA_InfoKernelFlags;
enum
{
  CUDA_InfoKernelFlag_HasException = (1<<0),
};

typedef struct CUDA_InfoKernel CUDA_InfoKernel;
struct CUDA_InfoKernel
{
  U64 grid_id;
  U64 entry_vaddr;
  U64 context;
  U64 first_group_idx;
  U64 group_count;
  U64 first_thread_idx;
  U64 thread_count;
  U64 block_count;
  U64 first_warp_idx;
  U64 warp_count;
  CUDA_Dim3 grid_dim;
  CUDA_Dim3 block_dim;
  U32 dev;
  U32 host_tid;
  CUDA_InfoKernelFlags flags;
  U32 _pad;
  U8 name[64];
};

////////////////////////////////
//~ jj: Device State Groups & Threads
//
// A group is the threads of one kernel which are at one program counter.
// `Active`: not disabled by divergent control flow. `DebuggerThread`:
// surfaced as a thread of the process.

typedef U32 CUDA_InfoThreadFlags;
enum
{
  CUDA_InfoThreadFlag_Active         = (1<<0),
  CUDA_InfoThreadFlag_AtBreakpoint   = (1<<1),
  CUDA_InfoThreadFlag_HasException   = (1<<2),
  CUDA_InfoThreadFlag_DebuggerThread = (1<<3),
};

typedef struct CUDA_InfoGroup CUDA_InfoGroup;
struct CUDA_InfoGroup
{
  U64 kernel_idx;
  U64 vaddr;
  U64 first_thread_idx;
  U64 thread_count;
  U64 block_count;
  CUDA_Dim3 first_block_idx;
  CUDA_Dim3 last_block_idx;
  CUDA_InfoThreadFlags flags;
  U32 exception;
};

typedef struct CUDA_InfoThread CUDA_InfoThread;
struct CUDA_InfoThread
{
  U64 regs_vaddr;
  U64 vaddr;
  U64 grid_id;
  U64 kernel_idx;
  CUDA_Dim3 block_idx;
  CUDA_Dim3 thread_idx;
  CUDA_InfoThreadFlags flags;
  U32 exception;
};

////////////////////////////////
//~ jj: Device State Warps
//
// The same threads as they are laid out on the device, ordered by kernel,
// block & thread. `regs_vaddr` & `base_thread_idx` are of lane 0; lane N holds
// the Nth thread after it (x-first). Lane masks, in order: holds a thread, is
// not disabled, has an exception, is a thread of the process.

typedef U32 CUDA_InfoWarpFlags;
enum
{
  CUDA_InfoWarpFlag_AtBreakpoint = (1<<0),
  CUDA_InfoWarpFlag_Diverged     = (1<<1),
};

typedef struct CUDA_InfoWarp CUDA_InfoWarp;
struct CUDA_InfoWarp
{
  U64 regs_vaddr;
  U64 kernel_idx;
  CUDA_Dim3 block_idx;
  CUDA_Dim3 base_thread_idx;
  U32 valid_lanes;
  U32 active_lanes;
  U32 exception_lanes;
  U32 debugger_thread_lanes;
  CUDA_InfoWarpFlags flags;
  U32 _pad;
  U32 lane_group_idxs[CUDA_MAX_LANES_PER_WARP];
};

////////////////////////////////
//~ jj: Device State Requests
//
// Written to the start of `CUDA_InfoTable_Request`; carried out by the next
// run of the process, which then ends - in a halt on the thread, or in it
// hitting the breakpoint at `vaddr` - without anything having been resumed.

typedef enum CUDA_InfoRequestKind
{
  CUDA_InfoRequestKind_Null,
  CUDA_InfoRequestKind_Focus,
  CUDA_InfoRequestKind_ReportBreakpoint,
  CUDA_InfoRequestKind_COUNT
}
CUDA_InfoRequestKind;

typedef U32 CUDA_InfoRequestFlags;
enum
{
  CUDA_InfoRequestFlag_ByLogicalCoords = (1<<0),
  CUDA_InfoRequestFlag_AnyKernel       = (1<<1),
};

typedef struct CUDA_InfoRequest CUDA_InfoRequest;
struct CUDA_InfoRequest
{
  U64 magic;
  U32 kind;
  CUDA_InfoRequestFlags flags;
  U64 regs_vaddr;
  U64 vaddr;
  U64 grid_id;
  CUDA_Dim3 block_idx;
  CUDA_Dim3 thread_idx;
};

////////////////////////////////
//~ jj: PTX Storage Kinds
//
// Value of `DW_AT_address_class` on variables & pointer types in device DWARF.

typedef enum CUDA_PtxStorageKind
{
  CUDA_PtxStorageKind_Unspecified = 0x0,
  CUDA_PtxStorageKind_Code        = 0x1,
  CUDA_PtxStorageKind_Reg         = 0x2,
  CUDA_PtxStorageKind_SReg        = 0x3,
  CUDA_PtxStorageKind_Const       = 0x4,
  CUDA_PtxStorageKind_Global      = 0x5,
  CUDA_PtxStorageKind_Local       = 0x6,
  CUDA_PtxStorageKind_Param       = 0x7,
  CUDA_PtxStorageKind_Shared      = 0x8,
  CUDA_PtxStorageKind_Surf        = 0x9,
  CUDA_PtxStorageKind_Tex         = 0xA,
  CUDA_PtxStorageKind_TexSampler  = 0xB,
  CUDA_PtxStorageKind_Generic     = 0xC,
  CUDA_PtxStorageKind_IParam      = 0xD,
  CUDA_PtxStorageKind_OParam      = 0xE,
  CUDA_PtxStorageKind_Frame       = 0xF,
  CUDA_PtxStorageKind_UReg        = 0x10,
}
CUDA_PtxStorageKind;

////////////////////////////////
//~ jj: PTX -> SASS Register Maps (.nv_debug_info_reg_sass)
//
// Device DWARF locates register variables by the name of a PTX virtual
// register, packed into the `DW_OP_regx` operand (last character lowest).
// Where that register lives, over which instructions, is in this section:
//
//   for each function:
//     cstring  linkage name
//     U32      entry count
//     for each entry:
//       U32      piece index (0 = low 32 bits, 1 = next 32 bits, ...)
//       cstring  PTX register name
//       U32      location; class in the top 8 bits, value in the low 24
//       U32      first function-relative PC at which this entry is live
//       U32      one-past-last function-relative PC
//
// `RegFull` value: register number. `MemLocal`: offset into local memory.
// `LMemRegOffset`: stack register number in bits 16-23, offset in bits 0-15.

typedef enum CUDA_RegMapClass
{
  CUDA_RegMapClass_Invalid       = 0x0,
  CUDA_RegMapClass_RegCC         = 0x1,
  CUDA_RegMapClass_RegPred       = 0x2,
  CUDA_RegMapClass_RegAddr       = 0x3,
  CUDA_RegMapClass_RegHalf       = 0x4,
  CUDA_RegMapClass_RegFull       = 0x5,
  CUDA_RegMapClass_MemLocal      = 0x6,
  CUDA_RegMapClass_LMemRegOffset = 0x7,
  CUDA_RegMapClass_URegPred      = 0x9,
  CUDA_RegMapClass_URegHalf      = 0xA,
  CUDA_RegMapClass_URegFull      = 0xB,
  CUDA_RegMapClass_TempRegSpill  = 0xC,
}
CUDA_RegMapClass;

#define CUDA_REG_MAP_CLASS_SHIFT 24
#define CUDA_REG_MAP_VALUE_MASK  0x00FFFFFFu

typedef struct CUDA_RegMapEntry CUDA_RegMapEntry;
struct CUDA_RegMapEntry
{
  String8 ptx_reg_name;
  U32 piece_idx;
  CUDA_RegMapClass reg_class;
  U32 value;
  Rng1U64 func_off_range;
};

typedef struct CUDA_RegMapFunc CUDA_RegMapFunc;
struct CUDA_RegMapFunc
{
  CUDA_RegMapFunc *next;
  String8 linkage_name;
  CUDA_RegMapEntry *entries;
  U64 entries_count;
};

typedef struct CUDA_RegMap CUDA_RegMap;
struct CUDA_RegMap
{
  CUDA_RegMapFunc *first;
  CUDA_RegMapFunc *last;
  U64 count;
};

////////////////////////////////
//~ jj: Device Exceptions
//
// Reported as exceptions of the host process; the device's own number
// (`CUDBGException_t`) is the low half of the code. `WARP_WIDE`: the device
// only knows the warp, and one of its threads stands in for it.

#define CUDA_EXCEPTION_CODE_BASE      0xC0DA0000u
#define CUDA_EXCEPTION_CODE_MASK      0xFFFF0000u
#define CUDA_EXCEPTION_FLAG_WARP_WIDE 0x8000u

////////////////////////////////
//~ jj: Call Frame Information (.debug_frame)
//
// Standard DWARF, with two twists: frames live in the thread's local memory
// segment, & register numbers carry a `CUDA_RegMapClass` in their top 8 bits.
// A row covers a range of code: the frame address (register + offset), & the
// caller's general purpose registers which are saved in the frame. The dwarf
// layer comes after this one (if at all), so the instructions are named here.

typedef enum CUDA_CfaOp
{
  CUDA_CfaOp_Nop            = 0x00,
  CUDA_CfaOp_SetLoc         = 0x01,
  CUDA_CfaOp_AdvanceLoc1    = 0x02,
  CUDA_CfaOp_AdvanceLoc2    = 0x03,
  CUDA_CfaOp_AdvanceLoc4    = 0x04,
  CUDA_CfaOp_OffsetExt      = 0x05,
  CUDA_CfaOp_RestoreExt     = 0x06,
  CUDA_CfaOp_Undefined      = 0x07,
  CUDA_CfaOp_SameValue      = 0x08,
  CUDA_CfaOp_Register       = 0x09,
  CUDA_CfaOp_RememberState  = 0x0a,
  CUDA_CfaOp_RestoreState   = 0x0b,
  CUDA_CfaOp_DefCfa         = 0x0c,
  CUDA_CfaOp_DefCfaRegister = 0x0d,
  CUDA_CfaOp_DefCfaOffset   = 0x0e,
  CUDA_CfaOp_OffsetExtSf    = 0x11,
  CUDA_CfaOp_DefCfaSf       = 0x12,
  CUDA_CfaOp_DefCfaOffsetSf = 0x13,
  CUDA_CfaOp_ValOffset      = 0x14,
  CUDA_CfaOp_ValOffsetSf    = 0x15,
  CUDA_CfaOp_AdvanceLoc     = 0x40,
  CUDA_CfaOp_Offset         = 0x80,
  CUDA_CfaOp_Restore        = 0xc0,
}
CUDA_CfaOp;

#define CUDA_CFA_OP_MASK_HI      0xc0
#define CUDA_CFA_OP_MASK_OPERAND 0x3f

#define CUDA_CFI_MAX_SAVED_REGS 32

typedef struct CUDA_CfiRow CUDA_CfiRow;
struct CUDA_CfiRow
{
  Rng1U64 vaddr_range;
  U32 cfa_regno;
  S64 cfa_off;
  U64 saved_count;
  U32 saved_regnos[CUDA_CFI_MAX_SAVED_REGS];
  S64 saved_cfa_offs[CUDA_CFI_MAX_SAVED_REGS];
};

typedef struct CUDA_CfiRowNode CUDA_CfiRowNode;
struct CUDA_CfiRowNode
{
  CUDA_CfiRowNode *next;
  CUDA_CfiRow v;
};

typedef struct CUDA_CfiRowList CUDA_CfiRowList;
struct CUDA_CfiRowList
{
  CUDA_CfiRowNode *first;
  CUDA_CfiRowNode *last;
  U64 count;
};

////////////////////////////////
//~ jj: Device Exception Functions

internal String8 cuda_display_string_from_exception_code(Arena *arena, U32 code);

////////////////////////////////
//~ jj: Lane ID Functions

internal U64 cuda_lane_id_make(U32 dev, U32 sm, U32 wp, U32 ln);
internal CUDA_LaneCoords cuda_lane_coords_from_id(U64 lane_id);

////////////////////////////////
//~ jj: Segment Address Functions

internal U64 cuda_seg_addr_make(CUDA_SegKind kind, U64 slot, U64 off);
internal U64 cuda_info_addr_make(CUDA_InfoTable table, U64 off);
internal B32 cuda_seg_addr_unpack(U64 vaddr, CUDA_SegAddr *out);
internal U64 cuda_regs_vaddr_from_warp_ln(U64 warp_regs_vaddr, U64 ln);

////////////////////////////////
//~ jj: Coordinate Functions

//- jj: x-first linear indices, z-major comparison
internal U64 cuda_linear_idx_from_dim3(CUDA_Dim3 idx, CUDA_Dim3 extent);
internal CUDA_Dim3 cuda_dim3_from_linear_idx(U64 linear_idx, CUDA_Dim3 extent);
internal S32 cuda_dim3_compare(CUDA_Dim3 a, CUDA_Dim3 b);

////////////////////////////////
//~ jj: Call Frame Information Functions

internal U64 cuda_cfi_read_initial_length(String8 debug_frame, U64 off, U64 *length_out);
internal CUDA_CfiRow *cuda_cfi_row_list_push(Arena *arena, CUDA_CfiRowList *list);
internal CUDA_CfiRow *cuda_cfi_rows_from_vaddr(Arena *arena, String8 debug_frame, U64 vaddr, U64 *rows_count_out);

////////////////////////////////
//~ jj: Register Block Functions

internal U64 cuda_sp_from_call_depth(U64 call_depth);
internal B32 cuda_reg_block_unwind_step(CUDA_RegBlock *regs);

////////////////////////////////
//~ jj: Debug Info Helper Functions

internal String8 cuda_ptx_reg_name_from_dw_regx(Arena *arena, U64 regx);

//- jj: .nv_debug_info_reg_sass parsing
internal CUDA_RegMap cuda_reg_map_from_data(Arena *arena, String8 data);
internal CUDA_RegMapFunc *cuda_reg_map_func_from_name(CUDA_RegMap *map, String8 linkage_name);

////////////////////////////////
//~ jj: ELF Helper Functions

internal U32 cuda_sm_version_from_elf_flags(U32 e_flags);

////////////////////////////////
//~ jj: Cache Folder Functions

internal String8 cuda_cache_folder(Arena *arena);
internal B32 cuda_section_name_is_ptx(String8 name);
internal String8 cuda_ptx_path_from_image_path(Arena *arena, String8 image_path, String8 ptx);

#endif // CUDA_H
