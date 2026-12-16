// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Generated Code

#include "cuda/generated/cuda.meta.c"

////////////////////////////////
//~ jj: Device Exception Functions

internal String8
cuda_display_string_from_exception_code(Arena *arena, U32 code)
{
  String8 result = {0};
  if((code & CUDA_EXCEPTION_CODE_MASK) == CUDA_EXCEPTION_CODE_BASE)
  {
    //- jj: exception number -> display string
    U32 number = code & ~(CUDA_EXCEPTION_CODE_MASK|CUDA_EXCEPTION_FLAG_WARP_WIDE);
    result = str8_lit("GPU exception");
    for EachElement(idx, cuda_exception_number_table)
    {
      if(cuda_exception_number_table[idx] == number)
      {
        result = cuda_exception_display_string_table[idx];
        break;
      }
    }
    
    //- jj: warp-wide -> append note
    if(code & CUDA_EXCEPTION_FLAG_WARP_WIDE)
    {
      result = str8f(arena, "%S; in this thread's warp - any of its threads may be at fault", result);
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Lane ID Functions

internal U64
cuda_lane_id_make(U32 dev, U32 sm, U32 wp, U32 ln)
{
  U64 result = (((U64)(dev & (CUDA_MAX_DEVICES-1)) << CUDA_LANE_ID_DEV_SHIFT) |
                ((U64)(sm & (CUDA_MAX_SMS-1)) << CUDA_LANE_ID_SM_SHIFT) |
                ((U64)(wp & (CUDA_MAX_WARPS_PER_SM-1)) << CUDA_LANE_ID_WP_SHIFT) |
                ((U64)(ln & (CUDA_MAX_LANES_PER_WARP-1))));
  return result;
}

internal CUDA_LaneCoords
cuda_lane_coords_from_id(U64 lane_id)
{
  CUDA_LaneCoords result = {0};
  result.dev = (U32)((lane_id >> CUDA_LANE_ID_DEV_SHIFT) & (CUDA_MAX_DEVICES-1));
  result.sm  = (U32)((lane_id >> CUDA_LANE_ID_SM_SHIFT) & (CUDA_MAX_SMS-1));
  result.wp  = (U32)((lane_id >> CUDA_LANE_ID_WP_SHIFT) & (CUDA_MAX_WARPS_PER_SM-1));
  result.ln  = (U32)(lane_id & (CUDA_MAX_LANES_PER_WARP-1));
  return result;
}

////////////////////////////////
//~ jj: Segment Address Functions

internal U64
cuda_seg_addr_make(CUDA_SegKind kind, U64 slot, U64 off)
{
  B32 is_info = (kind == CUDA_SegKind_Info);
  U64 slot_shift = is_info ? CUDA_INFO_ADDR_TABLE_SHIFT : CUDA_SEG_ADDR_SLOT_SHIFT;
  U64 slot_mask  = is_info ? CUDA_INFO_ADDR_TABLE_MASK  : CUDA_SEG_ADDR_SLOT_MASK;
  U64 off_mask   = is_info ? CUDA_INFO_ADDR_OFF_MASK    : CUDA_SEG_ADDR_OFF_MASK;
  U64 result = ((CUDA_SEG_ADDR_TAG << CUDA_SEG_ADDR_TAG_SHIFT) |
                (((U64)kind & CUDA_SEG_ADDR_KIND_MASK) << CUDA_SEG_ADDR_KIND_SHIFT) |
                ((slot & slot_mask) << slot_shift) |
                (off & off_mask));
  return result;
}

internal U64
cuda_info_addr_make(CUDA_InfoTable table, U64 off)
{
  U64 result = cuda_seg_addr_make(CUDA_SegKind_Info, table, off);
  return result;
}

internal B32
cuda_seg_addr_unpack(U64 vaddr, CUDA_SegAddr *out)
{
  B32 result = 0;
  CUDA_SegKind kind = (CUDA_SegKind)((vaddr >> CUDA_SEG_ADDR_KIND_SHIFT) & CUDA_SEG_ADDR_KIND_MASK);
  if((vaddr >> CUDA_SEG_ADDR_TAG_SHIFT) == CUDA_SEG_ADDR_TAG && CUDA_SegKind_Null < kind && kind < CUDA_SegKind_COUNT)
  {
    B32 is_info = (kind == CUDA_SegKind_Info);
    U64 slot_shift = is_info ? CUDA_INFO_ADDR_TABLE_SHIFT : CUDA_SEG_ADDR_SLOT_SHIFT;
    U64 slot_mask  = is_info ? CUDA_INFO_ADDR_TABLE_MASK  : CUDA_SEG_ADDR_SLOT_MASK;
    U64 off_mask   = is_info ? CUDA_INFO_ADDR_OFF_MASK    : CUDA_SEG_ADDR_OFF_MASK;
    result = 1;
    out->kind = kind;
    out->slot = (vaddr >> slot_shift) & slot_mask;
    out->off  = vaddr & off_mask;
  }
  return result;
}

internal U64
cuda_regs_vaddr_from_warp_ln(U64 warp_regs_vaddr, U64 ln)
{
  U64 result = warp_regs_vaddr + (ln << CUDA_SEG_ADDR_SLOT_SHIFT);
  return result;
}

////////////////////////////////
//~ jj: Coordinate Functions

//- jj: x-first linear indices, z-major comparison

internal U64
cuda_linear_idx_from_dim3(CUDA_Dim3 idx, CUDA_Dim3 extent)
{
  U64 result = (U64)idx.x + (U64)idx.y*(U64)extent.x + (U64)idx.z*(U64)extent.x*(U64)extent.y;
  return result;
}

internal CUDA_Dim3
cuda_dim3_from_linear_idx(U64 linear_idx, CUDA_Dim3 extent)
{
  CUDA_Dim3 result = {0};
  U64 x = Max(extent.x, 1);
  if(linear_idx < x)
  {
    result.x = (U32)linear_idx;
  }
  else
  {
    U64 y = Max(extent.y, 1);
    U64 row = linear_idx / x;
    result.x = (U32)(linear_idx % x);
    result.y = (U32)(row % y);
    result.z = (U32)(row / y);
  }
  return result;
}

internal S32
cuda_dim3_compare(CUDA_Dim3 a, CUDA_Dim3 b)
{
  S32 result = 0;
  if(a.z != b.z)      { result = (a.z < b.z) ? -1 : +1; }
  else if(a.y != b.y) { result = (a.y < b.y) ? -1 : +1; }
  else if(a.x != b.x) { result = (a.x < b.x) ? -1 : +1; }
  return result;
}

////////////////////////////////
//~ jj: Call Frame Information Functions

internal U64
cuda_cfi_read_initial_length(String8 debug_frame, U64 off, U64 *length_out)
{
  U64 result = 4;
  U32 length32 = 0;
  U64 length = 0;
  str8_deserial_read_struct(debug_frame, off, &length32);
  length = length32;
  if(length32 == max_U32)
  {
    result = 12;
    str8_deserial_read_struct(debug_frame, off + 4, &length);
  }
  length_out[0] = length;
  return result;
}

internal CUDA_CfiRow *
cuda_cfi_row_list_push(Arena *arena, CUDA_CfiRowList *list)
{
  CUDA_CfiRowNode *node = push_array(arena, CUDA_CfiRowNode, 1);
  SLLQueuePush(list->first, list->last, node);
  list->count += 1;
  CUDA_CfiRow *result = &node->v;
  return result;
}

internal CUDA_CfiRow *
cuda_cfi_rows_from_vaddr(Arena *arena, String8 debug_frame, U64 vaddr, U64 *rows_count_out)
{
  Temp scratch = scratch_begin(&arena, 1);
  CUDA_CfiRow *result = 0;
  
  //- jj: find frame description entry (FDE) which covers vaddr
  B32 fde_found = 0;
  U64 id_size = 0;
  U64 cie_off = 0;
  U64 fde_insts_off = 0;
  U64 fde_opl = 0;
  Rng1U64 fde_vaddr_range = {0};
  for(U64 off = 0; off + 4 <= debug_frame.size;)
  {
    // jj: unpack entry extent; stop at an entry which does not fit
    U64 length = 0;
    U64 length_size = cuda_cfi_read_initial_length(debug_frame, off, &length);
    U64 body_off = off + length_size;
    U64 entry_opl = body_off + length;
    if(length == 0 || entry_opl > debug_frame.size || entry_opl <= body_off)
    {
      break;
    }
    
    // jj: unpack entry; an all-ones ID marks a common information entry (CIE)
    B32 is_64bit = (length_size == 12);
    U64 entry_id_size = is_64bit ? 8 : 4;
    U64 entry_id = 0;
    U64 initial_location = 0;
    U64 address_range = 0;
    str8_deserial_read(debug_frame, body_off, &entry_id, entry_id_size, entry_id_size);
    str8_deserial_read_struct(debug_frame, body_off + entry_id_size, &initial_location);
    str8_deserial_read_struct(debug_frame, body_off + entry_id_size + 8, &address_range);
    B32 is_cie = (entry_id == (is_64bit ? max_U64 : (U64)max_U32));
    
    // jj: FDE covers vaddr -> take it; its ID is the offset of its CIE
    if(!is_cie && initial_location <= vaddr && vaddr < initial_location + address_range)
    {
      fde_found       = 1;
      id_size         = entry_id_size;
      cie_off         = entry_id;
      fde_insts_off   = body_off + entry_id_size + 16;
      fde_opl         = entry_opl;
      fde_vaddr_range = r1u64(initial_location, initial_location + address_range);
      break;
    }
    off = entry_opl;
  }
  
  //- jj: unpack its CIE, which is taken to be in the same format (32 or 64 bit) as the FDE
  B32 cie_is_good = 0;
  U64 code_align = 1;
  S64 data_align = 1;
  U64 cie_insts_off = 0;
  U64 cie_opl = 0;
  if(fde_found)
  {
    U64 length = 0;
    U64 off = cie_off + cuda_cfi_read_initial_length(debug_frame, cie_off, &length);
    U8 version = 0;
    String8 augmentation = {0};
    cie_opl = off + length;
    off += id_size;
    off += str8_deserial_read_struct(debug_frame, off, &version);
    off += str8_deserial_read_cstr(debug_frame, off, &augmentation);
    if(version >= 4)
    {
      // jj: skip address size, segment selector size
      off += 2;
    }
    off += str8_deserial_read_uleb128(debug_frame, off, &code_align);
    off += str8_deserial_read_sleb128(debug_frame, off, &data_align);
    if(version == 1) { off += 1; }
    else             { off += str8_deserial_read_uleb128(debug_frame, off, 0); }
    cie_insts_off = off;
    cie_is_good = (cie_opl <= debug_frame.size && cie_insts_off <= cie_opl && augmentation.size == 0);
  }
  
  //- jj: run CIE's instructions, then FDE's; each advance of the location closes a row
  CUDA_CfiRowList rows = {0};
  if(cie_is_good)
  {
    CUDA_CfiRow row = {0};
    CUDA_CfiRow initial_row = {0};
    CUDA_CfiRowNode *top_remembered_row = 0;
    U64 loc = fde_vaddr_range.min;
    Rng1U64 programs[] = {{cie_insts_off, cie_opl}, {fde_insts_off, fde_opl}};
    B32 hit_unsupported_op = 0;
    for EachElement(program_idx, programs)
    {
      // jj: unsupported instruction in CIE's program -> skip FDE's
      if(hit_unsupported_op)
      {
        break;
      }
      
      // jj: on FDE's program -> row left by CIE's is the initial row
      B32 is_fde_program = (program_idx == 1);
      if(is_fde_program)
      {
        initial_row = row;
      }
      
      // jj: run program
      for(U64 off = programs[program_idx].min; off < programs[program_idx].max;)
      {
        // jj: read next opcode
        U8 raw_op = 0;
        off += str8_deserial_read_struct(debug_frame, off, &raw_op);
        
        // jj: unpack opcode (raw opcode can contain implicit operands)
        U8 op = raw_op;
        U64 implicit_operand = 0;
        if((raw_op & CUDA_CFA_OP_MASK_HI) != 0)
        {
          op = (raw_op & CUDA_CFA_OP_MASK_HI);
          implicit_operand = (raw_op & CUDA_CFA_OP_MASK_OPERAND);
        }
        
        // jj: apply opcode to location & frame address; gather rule for register
        U64 new_loc = loc;
        B32 has_reg_rule = 0;
        B32 reg_is_saved = 0;
        B32 reg_is_restored = 0;
        U64 reg = 0;
        S64 reg_cfa_off = 0;
        switch(op)
        {
          case CUDA_CfaOp_Nop:{}break;
          
          //- jj: location adjustments
          case CUDA_CfaOp_SetLoc:
          {
            off += str8_deserial_read_struct(debug_frame, off, &new_loc);
          }break;
          case CUDA_CfaOp_AdvanceLoc:
          {
            new_loc = loc + implicit_operand*code_align;
          }break;
          case CUDA_CfaOp_AdvanceLoc1:
          {
            U8 delta = 0;
            off += str8_deserial_read_struct(debug_frame, off, &delta);
            new_loc = loc + delta*code_align;
          }break;
          case CUDA_CfaOp_AdvanceLoc2:
          {
            U16 delta = 0;
            off += str8_deserial_read_struct(debug_frame, off, &delta);
            new_loc = loc + delta*code_align;
          }break;
          case CUDA_CfaOp_AdvanceLoc4:
          {
            U32 delta = 0;
            off += str8_deserial_read_struct(debug_frame, off, &delta);
            new_loc = loc + delta*code_align;
          }break;
          
          //- jj: row operations
          case CUDA_CfaOp_RememberState:
          {
            CUDA_CfiRowNode *n = push_array(scratch.arena, CUDA_CfiRowNode, 1);
            n->v = row;
            SLLStackPush(top_remembered_row, n);
          }break;
          case CUDA_CfaOp_RestoreState:
          if(top_remembered_row != 0)
          {
            row = top_remembered_row->v;
            SLLStackPop(top_remembered_row);
          }break;
          
          //- jj: register rules
          case CUDA_CfaOp_Offset:
          {
            U64 reg_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &reg_off);
            has_reg_rule = 1;
            reg_is_saved = 1;
            reg = implicit_operand;
            reg_cfa_off = (S64)reg_off*data_align;
          }break;
          case CUDA_CfaOp_OffsetExt:
          {
            U64 reg_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &reg);
            off += str8_deserial_read_uleb128(debug_frame, off, &reg_off);
            has_reg_rule = 1;
            reg_is_saved = 1;
            reg_cfa_off = (S64)reg_off*data_align;
          }break;
          case CUDA_CfaOp_OffsetExtSf:
          {
            S64 reg_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &reg);
            off += str8_deserial_read_sleb128(debug_frame, off, &reg_off);
            has_reg_rule = 1;
            reg_is_saved = 1;
            reg_cfa_off = reg_off*data_align;
          }break;
          case CUDA_CfaOp_Undefined:
          case CUDA_CfaOp_SameValue:
          {
            off += str8_deserial_read_uleb128(debug_frame, off, &reg);
            has_reg_rule = 1;
          }break;
          case CUDA_CfaOp_Register:
          case CUDA_CfaOp_ValOffset:
          {
            off += str8_deserial_read_uleb128(debug_frame, off, 0);
            off += str8_deserial_read_uleb128(debug_frame, off, 0);
          }break;
          case CUDA_CfaOp_ValOffsetSf:
          {
            off += str8_deserial_read_uleb128(debug_frame, off, 0);
            off += str8_deserial_read_sleb128(debug_frame, off, 0);
          }break;
          
          //- jj: frame address rules
          case CUDA_CfaOp_DefCfa:
          {
            U64 cfa_reg = 0;
            U64 cfa_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &cfa_reg);
            off += str8_deserial_read_uleb128(debug_frame, off, &cfa_off);
            row.cfa_regno = (U32)cfa_reg;
            row.cfa_off = (S64)cfa_off;
          }break;
          case CUDA_CfaOp_DefCfaSf:
          {
            U64 cfa_reg = 0;
            S64 cfa_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &cfa_reg);
            off += str8_deserial_read_sleb128(debug_frame, off, &cfa_off);
            row.cfa_regno = (U32)cfa_reg;
            row.cfa_off = cfa_off*data_align;
          }break;
          case CUDA_CfaOp_DefCfaRegister:
          {
            U64 cfa_reg = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &cfa_reg);
            row.cfa_regno = (U32)cfa_reg;
          }break;
          case CUDA_CfaOp_DefCfaOffset:
          {
            U64 cfa_off = 0;
            off += str8_deserial_read_uleb128(debug_frame, off, &cfa_off);
            row.cfa_off = (S64)cfa_off;
          }break;
          case CUDA_CfaOp_DefCfaOffsetSf:
          {
            S64 cfa_off = 0;
            off += str8_deserial_read_sleb128(debug_frame, off, &cfa_off);
            row.cfa_off = cfa_off*data_align;
          }break;
          
          //- jj: register rule resets
          case CUDA_CfaOp_Restore:
          {
            has_reg_rule = 1;
            reg_is_restored = 1;
            reg = implicit_operand;
          }break;
          case CUDA_CfaOp_RestoreExt:
          {
            off += str8_deserial_read_uleb128(debug_frame, off, &reg);
            has_reg_rule = 1;
            reg_is_restored = 1;
          }break;
          
          //- jj: expressions & unknown opcodes are not used by device images
          default:
          {
            hit_unsupported_op = 1;
          }break;
        }
        
        // jj: unsupported instruction -> stop
        if(hit_unsupported_op)
        {
          break;
        }
        
        // jj: apply rule for register; only saved general purpose registers are tracked
        if(has_reg_rule && (reg >> CUDA_REG_MAP_CLASS_SHIFT) == CUDA_RegMapClass_RegFull)
        {
          U32 regno = (U32)(reg & CUDA_REG_MAP_VALUE_MASK);
          
          // jj: restored -> take rule from initial row
          if(reg_is_restored) for EachIndex(idx, initial_row.saved_count)
          {
            if(initial_row.saved_regnos[idx] == regno)
            {
              reg_is_saved = 1;
              reg_cfa_off = initial_row.saved_cfa_offs[idx];
              break;
            }
          }
          
          // jj: find slot of register
          U64 slot = row.saved_count;
          for EachIndex(idx, row.saved_count)
          {
            if(row.saved_regnos[idx] == regno)
            {
              slot = idx;
              break;
            }
          }
          
          // jj: saved -> fill slot; no longer saved -> remove slot
          if(reg_is_saved && slot < CUDA_CFI_MAX_SAVED_REGS)
          {
            row.saved_regnos[slot] = regno;
            row.saved_cfa_offs[slot] = reg_cfa_off;
            if(slot == row.saved_count)
            {
              row.saved_count += 1;
            }
          }
          else if(!reg_is_saved && slot < row.saved_count)
          {
            row.saved_count -= 1;
            row.saved_regnos[slot] = row.saved_regnos[row.saved_count];
            row.saved_cfa_offs[slot] = row.saved_cfa_offs[row.saved_count];
          }
        }
        
        // jj: FDE's program advanced the location -> close row for what was passed
        if(new_loc > loc && is_fde_program)
        {
          CUDA_CfiRow *closed_row = cuda_cfi_row_list_push(scratch.arena, &rows);
          closed_row[0] = row;
          closed_row->vaddr_range = r1u64(loc, new_loc);
        }
        loc = Max(loc, new_loc);
      }
    }
    
    // jj: close row for the rest of the function
    if(loc < fde_vaddr_range.max)
    {
      CUDA_CfiRow *closed_row = cuda_cfi_row_list_push(scratch.arena, &rows);
      closed_row[0] = row;
      closed_row->vaddr_range = r1u64(loc, fde_vaddr_range.max);
    }
  }
  
  //- jj: flatten rows; a frame address is only usable relative to a general purpose register
  result = push_array(arena, CUDA_CfiRow, rows.count);
  {
    U64 idx = 0;
    for EachNode(n, CUDA_CfiRowNode, rows.first)
    {
      result[idx] = n->v;
      if((result[idx].cfa_regno >> CUDA_REG_MAP_CLASS_SHIFT) == CUDA_RegMapClass_RegFull) { result[idx].cfa_regno &= CUDA_REG_MAP_VALUE_MASK; }
      else                                                                             { result[idx].cfa_regno = max_U32; }
      idx += 1;
    }
  }
  if(rows_count_out)
  {
    rows_count_out[0] = rows.count;
  }
  scratch_end(scratch);
  return result;
}

////////////////////////////////
//~ jj: Register Block Functions

internal U64
cuda_sp_from_call_depth(U64 call_depth)
{
  // NOTE(jj): deeper calls -> lower stack pointer, as with a downward-growing stack
  U64 depth = Min(call_depth, CUDA_MAX_CALL_DEPTH);
  U64 result = (CUDA_MAX_CALL_DEPTH + 1 - depth) * CUDA_SP_BYTES_PER_FRAME;
  return result;
}

internal B32
cuda_reg_block_unwind_step(CUDA_RegBlock *regs)
{
  B32 result = 0;
  U64 depth = Min((U64)regs->call_depth, CUDA_MAX_CALL_DEPTH);
  if(depth > 0)
  {
    result = 1;
    regs->pc = regs->ra[0];
    for(U64 idx = 0; idx+1 < depth; idx += 1)
    {
      regs->ra[idx] = regs->ra[idx+1];
    }
    regs->ra[depth-1] = 0;
    regs->call_depth = (U32)(depth-1);
    regs->sp = cuda_sp_from_call_depth(regs->call_depth);
  }
  return result;
}

////////////////////////////////
//~ jj: Debug Info Helper Functions

internal String8
cuda_ptx_reg_name_from_dw_regx(Arena *arena, U64 regx)
{
  U8 chars[sizeof(regx)] = {0};
  U64 first_char_idx = ArrayCount(chars);
  for(U64 rest = regx; rest != 0; rest >>= 8)
  {
    first_char_idx -= 1;
    chars[first_char_idx] = (U8)(rest & 0xff);
  }
  String8 result = str8_copy(arena, str8(chars + first_char_idx, ArrayCount(chars) - first_char_idx));
  return result;
}

//- jj: .nv_debug_info_reg_sass parsing

internal CUDA_RegMap
cuda_reg_map_from_data(Arena *arena, String8 data)
{
  CUDA_RegMap result = {0};
  for(U64 off = 0; off < data.size;)
  {
    //- jj: read function header
    String8 linkage_name = {0};
    U32 entry_count = 0;
    off += str8_deserial_read_cstr(data, off, &linkage_name);
    U64 entry_count_size = str8_deserial_read_struct(data, off, &entry_count);
    off += entry_count_size;
    
    //- jj: no function, or more entries (17 bytes each, or more) than can follow -> stop
    if(linkage_name.size == 0 || entry_count_size == 0 || (U64)entry_count*17 > data.size - off)
    {
      break;
    }
    
    //- jj: push function
    CUDA_RegMapFunc *func = push_array(arena, CUDA_RegMapFunc, 1);
    SLLQueuePush(result.first, result.last, func);
    result.count += 1;
    func->linkage_name = linkage_name;
    func->entries = push_array(arena, CUDA_RegMapEntry, entry_count);
    
    //- jj: read entries; stop at a truncated one
    B32 is_truncated = 0;
    for EachIndex(entry_idx, entry_count)
    {
      U32 piece_idx = 0;
      String8 ptx_reg_name = {0};
      U32 location = 0;
      U32 func_off_range[2] = {0};
      off += str8_deserial_read_struct(data, off, &piece_idx);
      off += str8_deserial_read_cstr(data, off, &ptx_reg_name);
      off += str8_deserial_read_struct(data, off, &location);
      U64 func_off_range_size = str8_deserial_read_array(data, off, func_off_range, ArrayCount(func_off_range));
      off += func_off_range_size;
      if(func_off_range_size != sizeof(func_off_range))
      {
        is_truncated = 1;
        break;
      }
      CUDA_RegMapEntry *entry = &func->entries[func->entries_count];
      func->entries_count += 1;
      entry->ptx_reg_name   = ptx_reg_name;
      entry->piece_idx      = piece_idx;
      entry->reg_class      = (CUDA_RegMapClass)(location >> CUDA_REG_MAP_CLASS_SHIFT);
      entry->value          = location & CUDA_REG_MAP_VALUE_MASK;
      entry->func_off_range = r1u64(func_off_range[0], func_off_range[1]);
    }
    if(is_truncated)
    {
      break;
    }
  }
  return result;
}

internal CUDA_RegMapFunc *
cuda_reg_map_func_from_name(CUDA_RegMap *map, String8 linkage_name)
{
  CUDA_RegMapFunc *result = 0;
  for EachNode(func, CUDA_RegMapFunc, map->first)
  {
    if(str8_match(func->linkage_name, linkage_name, 0))
    {
      result = func;
      break;
    }
  }
  return result;
}

////////////////////////////////
//~ jj: ELF Helper Functions

internal U32
cuda_sm_version_from_elf_flags(U32 e_flags)
{
  U32 result = (e_flags >> 8) & 0xff;
  return result;
}

////////////////////////////////
//~ jj: Cache Folder Functions

internal String8
cuda_cache_folder(Arena *arena)
{
  String8 cache_folder = get_process_info()->user_program_cache_data_path;
  String8 raddbg_folder = str8f(arena, "%S/raddbg", cache_folder);
  String8 result = str8f(arena, "%S/cuda", raddbg_folder);
  make_directory(cache_folder);
  make_directory(raddbg_folder);
  make_directory(result);
  return result;
}

internal B32
cuda_section_name_is_ptx(String8 name)
{
  return str8_match(name, str8_lit(".nv_debug_ptx_txt"), 0) || str8_starts_with(name, str8_lit(".nv_debug_ptx_txt."));
}

internal String8
cuda_ptx_path_from_image_path(Arena *arena, String8 image_path, String8 ptx)
{
  // jj: next to the image, named after its first name part & the ptx itself: images differ from run to run, their ptx (& breakpoints in it) does not
  String8 image_name = str8_skip_last_slash(image_path);
  String8 stem = str8_prefix(image_name, str8_find_needle(image_name, 0, str8_lit("."), 0));
  String8 result = str8f(arena, "%S%S.%016I64x.ptx", str8_chop(image_path, image_name.size), stem, u64_hash_from_str8(ptx));
  return result;
}
