// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Coordinate & Name Helpers

internal CUDA_Dim3
lnx_dmn_cuda_dim3_from_cu_dim3(CuDim3 v)
{
  CUDA_Dim3 result = {v.x, v.y, v.z};
  return result;
}

internal String8
lnx_dmn_cuda_string_from_coords(Arena *arena, CUDA_Dim3 v, CUDA_Dim3 extent)
{
  String8 result = {0};
  if(extent.z > 1)
  {
    result = str8f(arena, "(%u,%u,%u)", v.x, v.y, v.z);
  }
  else if(extent.y > 1)
  {
    result = str8f(arena, "(%u,%u)", v.x, v.y);
  }
  else
  {
    result = str8f(arena, "(%u)", v.x);
  }
  return result;
}

internal String8
lnx_dmn_cuda_display_name_from_symbol(Arena *arena, String8 symbol)
{
  Temp scratch = scratch_begin(&arena, 1);
  
  //- jj: _Z<size><name>... -> name; _ZN<size><a><size><b>...E... -> a::b
  String8List parts = {0};
  B32 is_nested = str8_match(str8_prefix(symbol, 3), str8_lit("_ZN"), 0);
  String8 rest = str8_skip(symbol, is_nested ? 3 : 2);
  for(B32 done = !str8_match(str8_prefix(symbol, 2), str8_lit("_Z"), 0); !done;)
  {
    U64 digits_size = 0;
    for(;digits_size < rest.size && char_is_digit(rest.str[digits_size], 10);)
    {
      digits_size += 1;
    }
    U64 name_size = u64_from_str8(str8_prefix(rest, digits_size), 10);
    done = (digits_size == 0 || name_size > rest.size - digits_size);
    if(!done)
    {
      str8_list_push(scratch.arena, &parts, str8_substr(rest, r1u64(digits_size, digits_size + name_size)));
      rest = str8_skip(rest, digits_size + name_size);
      done = !is_nested;
    }
  }
  
  //- jj: anything else -> raw symbol
  String8 result = {0};
  if(parts.node_count != 0)
  {
    StringJoin join = {.sep = str8_lit("::")};
    result = str8_list_join(arena, &parts, &join);
  }
  else
  {
    result = str8_copy(arena, symbol);
  }
  scratch_end(scratch);
  return result;
}

////////////////////////////////
//~ jj: ELF Helpers

internal LNX_DMN_CudaSymbolArray
lnx_dmn_cuda_symbols_from_elf_bin(Arena *arena, String8 data, ELF_Bin *bin, ELF_ShType symtab_type)
{
  LNX_DMN_CudaSymbolArray result = {0};
  ELF_Class elf_class = bin->hdr.e_ident[ELF_Identifier_Class];
  U64 sym_size = elf_sym_size_from_class(elf_class);
  for EachIndex(shdr_idx, bin->shdrs.count)
  {
    ELF_Shdr64 *shdr = &bin->shdrs.v[shdr_idx];
    if(result.v == 0 && sym_size != 0 && shdr->sh_type == symtab_type && shdr->sh_link < bin->shdrs.count)
    {
      ELF_Shdr64 *strings_shdr = &bin->shdrs.v[shdr->sh_link];
      String8 syms_data = str8_substr(data, r1u64(shdr->sh_offset, shdr->sh_offset + shdr->sh_size));
      String8 strings = str8_substr(data, r1u64(strings_shdr->sh_offset, strings_shdr->sh_offset + strings_shdr->sh_size));
      result.count = syms_data.size/sym_size;
      result.v = push_array(arena, LNX_DMN_CudaSymbol, result.count);
      for EachIndex(sym_idx, result.count)
      {
        ELF_Sym64 sym = elf_sym64_from_class_data(elf_class, str8_skip(syms_data, sym_idx*sym_size));
        str8_deserial_read_cstr(strings, sym.st_name, &result.v[sym_idx].name);
        result.v[sym_idx].vaddr_range = r1u64(sym.st_value, sym.st_value + sym.st_size);
        result.v[sym_idx].type = ELF_ST_TYPE(sym.st_info);
      }
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Entity Helpers

internal LNX_DMN_CudaThread *
lnx_dmn_cuda_thread_from_handle(DMN_Handle handle)
{
  return (LNX_DMN_CudaThread *)lnx_dmn_entity_from_handle(handle, LNX_DMN_EntityKind_CudaThread);
}

internal LNX_DMN_CudaModule *
lnx_dmn_cuda_module_from_vaddr_range(Rng1U64 range)
{
  LNX_DMN_CudaModule *result = 0;
  for EachNode(module, LNX_DMN_CudaModule, lnx_dmn_cuda_state->first_module)
  {
    if(range.min < module->vaddr_range.max && module->vaddr_range.min < range.max)
    {
      result = module;
      break;
    }
  }
  return result;
}

internal LNX_DMN_CudaModule *
lnx_dmn_cuda_module_from_vaddr(U64 vaddr)
{
  return lnx_dmn_cuda_module_from_vaddr_range(r1u64(vaddr, vaddr+1));
}

internal String8
lnx_dmn_cuda_symbol_name_from_vaddr(U64 vaddr)
{
  String8 result = {0};
  LNX_DMN_CudaModule *module = lnx_dmn_cuda_module_from_vaddr(vaddr);
  if(module != 0)
  {
    for EachIndex(idx, module->symbols.count)
    {
      if(contains_1u64(module->symbols.v[idx].vaddr_range, vaddr))
      {
        result = module->symbols.v[idx].name;
        break;
      }
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Per-Stop Caches

internal LNX_DMN_CudaGrid *
lnx_dmn_cuda_grid_from_id(U32 dev, U64 grid_id)
{
  LNX_DMN_CudaGrid *result = 0;
  for EachNode(grid, LNX_DMN_CudaGrid, lnx_dmn_cuda_state->first_grid)
  {
    if(grid->dev == dev && grid->grid_id == grid_id)
    {
      result = grid;
      break;
    }
  }
  if(result == 0)
  {
    result = push_array(lnx_dmn_cuda_state->stop_arena, LNX_DMN_CudaGrid, 1);
    SLLStackPush(lnx_dmn_cuda_state->first_grid, result);
    result->dev     = dev;
    result->grid_id = grid_id;
    
    //- jj: ask the agent about the grid
    result->good = (lnx_dmn_cudbg.getGridInfo(dev, grid_id, &result->info) == CUDBG_SUCCESS);
    if(result->good)
    {
      result->is_system = (result->info.type == CUDBG_KNL_TYPE_SYSTEM);
      result->grid_dim  = lnx_dmn_cuda_dim3_from_cu_dim3(result->info.gridDim);
      result->block_dim = lnx_dmn_cuda_dim3_from_cu_dim3(result->info.blockDim);
    }
    
    //- jj: unknown dimensions -> coordinates degrade to plain linear indices
    if(result->grid_dim.x == 0 || result->grid_dim.y == 0 || result->grid_dim.z == 0)
    {
      result->grid_dim = (CUDA_Dim3){(U32)max_S32, 1, 1};
    }
    if(result->block_dim.x == 0 || result->block_dim.y == 0 || result->block_dim.z == 0)
    {
      result->block_dim = (CUDA_Dim3){(U32)max_S32, 1, 1};
    }
  }
  return result;
}

internal void
lnx_dmn_cuda_stop_caches_reset(void)
{
  arena_clear(lnx_dmn_cuda_state->stop_arena);
  lnx_dmn_cuda_state->stop_gen += 1;
  lnx_dmn_cuda_state->first_grid = 0;
  lnx_dmn_cuda_state->info = 0;
  lnx_dmn_cuda_state->scratch_regs = 0;
  MemoryZeroArray(lnx_dmn_cuda_state->local_floor_slots);
  for EachNode(thread, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
  {
    thread->regs = 0;
  }
  for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
  {
    for EachIndex(warp_idx, lnx_dmn_cuda_state->devices[dev].warps_count)
    {
      lnx_dmn_cuda_state->devices[dev].warps[warp_idx].lane_exceptions = 0;
      lnx_dmn_cuda_state->devices[dev].warps[warp_idx].resources = 0;
      lnx_dmn_cuda_state->devices[dev].warps[warp_idx].info = 0;
    }
  }
}

////////////////////////////////
//~ jj: Device Modules

internal void
lnx_dmn_cuda_module_release(LNX_DMN_CudaModule *module)
{
  Temp scratch = scratch_begin(0, 0);
  
  //- jj: delete image, & the debug info converted from it; its ptx stays
  delete_file_at_path(module->path);
  delete_file_at_path(str8f(scratch.arena, "%S.rdi", module->path));
  
  //- jj: release
  DLLRemove(lnx_dmn_cuda_state->first_module, lnx_dmn_cuda_state->last_module, module);
  arena_release(module->arena);
  lnx_dmn_entity_release((LNX_DMN_Entity *)module);
  scratch_end(scratch);
}

internal void
lnx_dmn_cuda_module_report_unload_and_release(Arena *arena, DMN_EventList *events, LNX_DMN_CudaModule *module)
{
  DMN_Event *e = dmn_event_list_push(arena, events);
  e->kind    = DMN_EventKind_UnloadModule;
  e->process = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
  e->module  = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)module);
  e->string  = str8_copy(arena, module->path);
  lnx_dmn_cuda_module_release(module);
}

////////////////////////////////
//~ jj: Device Mirror

//- jj: lane <-> warp

internal LNX_DMN_CudaWarp *
lnx_dmn_cuda_warp_from_coords(U32 dev, U32 sm, U32 wp)
{
  LNX_DMN_CudaWarp *result = 0;
  if(dev < lnx_dmn_cuda_state->devices_count && sm < lnx_dmn_cuda_state->devices[dev].sm_count && wp < lnx_dmn_cuda_state->devices[dev].warps_per_sm)
  {
    result = &lnx_dmn_cuda_state->devices[dev].warps[(U64)sm*lnx_dmn_cuda_state->devices[dev].warps_per_sm + wp];
  }
  return result;
}

internal LNX_DMN_CudaWarp *
lnx_dmn_cuda_warp_from_lane_id(U64 lane_id)
{
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  LNX_DMN_CudaWarp *result = lnx_dmn_cuda_warp_from_coords(coords.dev, coords.sm, coords.wp);
  if(result != 0 && !(result->valid_lanes & (1u<<coords.ln)))
  {
    result = 0;
  }
  return result;
}

internal U64
lnx_dmn_cuda_lane_id_from_warp(U32 dev, LNX_DMN_CudaWarp *warp)
{
  LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
  U64 warp_idx = (U64)(warp - device->warps);
  U64 result = cuda_lane_id_make(dev, (U32)(warp_idx/device->warps_per_sm), (U32)(warp_idx%device->warps_per_sm), 0);
  return result;
}

internal CUDA_Dim3
lnx_dmn_cuda_thread_idx_from_warp_lane(LNX_DMN_CudaWarp *warp, LNX_DMN_CudaGrid *grid, U32 ln)
{
  // jj: lanes of a warp hold consecutive threads of one block (x, then y, then z), starting at the warp's base thread index
  U64 base_linear_idx = cuda_linear_idx_from_dim3(warp->base_thread_idx, grid->block_dim);
  CUDA_Dim3 result = cuda_dim3_from_linear_idx(base_linear_idx + ln, grid->block_dim);
  return result;
}

internal B32
lnx_dmn_cuda_lane_id_from_thread_key(LNX_DMN_CudaThreadKey *key, U64 *lane_id_out)
{
  B32 result = 0;
  if(key->dev < lnx_dmn_cuda_state->devices_count)
  {
    LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[key->dev];
    LNX_DMN_CudaGrid *grid = lnx_dmn_cuda_grid_from_id(key->dev, key->grid_id);
    U64 thread_linear_idx = cuda_linear_idx_from_dim3(key->thread_idx, grid->block_dim);
    for EachIndex(warp_idx, device->warps_count)
    {
      LNX_DMN_CudaWarp *warp = &device->warps[warp_idx];
      if(warp->valid_lanes != 0 && warp->grid_id == key->grid_id && MemoryMatchStruct(&warp->block_idx, &key->block_idx))
      {
        U64 base_linear_idx = cuda_linear_idx_from_dim3(warp->base_thread_idx, grid->block_dim);
        if(base_linear_idx <= thread_linear_idx && thread_linear_idx < base_linear_idx + CUDBG_MAX_LANES && (warp->valid_lanes & (1u<<(thread_linear_idx - base_linear_idx))) &&
           cuda_dim3_compare(cuda_dim3_from_linear_idx(thread_linear_idx, grid->block_dim), key->thread_idx) == 0)
        {
          result = 1;
          *lane_id_out = lnx_dmn_cuda_lane_id_from_warp(key->dev, warp)|(thread_linear_idx - base_linear_idx);
          break;
        }
      }
    }
  }
  return result;
}

//- jj: details which are read on demand

internal U32
lnx_dmn_cuda_exception_from_lane_id(U64 lane_id)
{
  U32 result = CUDBG_EXCEPTION_NONE;
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_coords(coords.dev, coords.sm, coords.wp);
  if(warp != 0 && warp->exception != CUDBG_EXCEPTION_NONE)
  {
    //- jj: first look this stop -> ask the device which lanes of the warp it blames (batched device state does not say)
    if(warp->lane_exceptions == 0)
    {
      warp->lane_exceptions = push_array(lnx_dmn_cuda_state->stop_arena, U32, CUDBG_MAX_LANES);
      CUDBGWarpState state = {0};
      B32 good = (lnx_dmn_cuda_state->devices_suspended && lnx_dmn_cudbg.readWarpState(coords.dev, coords.sm, coords.wp, &state) == CUDBG_SUCCESS);
      U32 executing_lanes = (warp->valid_lanes & warp->active_lanes);
      U32 blamed_lanes = 0;
      for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
      {
        warp->lane_exceptions[ln] = good ? (U32)state.lane[ln].exception : CUDBG_EXCEPTION_NONE;
        if((warp->valid_lanes & (1u<<ln)) && warp->lane_exceptions[ln] != CUDBG_EXCEPTION_NONE)
        {
          blamed_lanes |= (1u<<ln);
        }
      }
      if(good && state.errorPCValid)
      {
        warp->error_pc = state.errorPC;
        warp->error_pc_valid = 1;
      }
      
      //- jj: the warp as a whole faulted, but no lane says that it did -> blame every lane which was executing
      if(blamed_lanes == 0)
      {
        blamed_lanes = executing_lanes;
        for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
        {
          if(blamed_lanes & (1u<<ln))
          {
            warp->lane_exceptions[ln] = warp->exception;
          }
        }
      }
      
      //- jj: every lane which was executing is blamed -> nothing is known about which one is at fault
      if(count_bits_set32(blamed_lanes) > 1 && (blamed_lanes & executing_lanes) == executing_lanes)
      {
        for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
        {
          if(blamed_lanes & (1u<<ln))
          {
            warp->lane_exceptions[ln] |= CUDA_EXCEPTION_FLAG_WARP_WIDE;
          }
        }
      }
    }
    result = warp->lane_exceptions[coords.ln];
  }
  return result;
}

internal CUDBGWarpResources *
lnx_dmn_cuda_resources_from_lane_id(U64 lane_id)
{
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_coords(coords.dev, coords.sm, coords.wp);
  if(warp->resources == 0)
  {
    warp->resources = push_array(lnx_dmn_cuda_state->stop_arena, CUDBGWarpResources, 1);
    lnx_dmn_cudbg.readWarpResources(coords.dev, coords.sm, coords.wp, warp->resources);
  }
  return warp->resources;
}

//- jj: refreshing

internal B32
lnx_dmn_cuda_mirror_apply_device_info(U32 dev, String8 data)
{
  // jj: the response holds the SMs, warps & lanes which are valid & changed, in index order: fixed-size records,
  // each followed by the attributes which its flags announce
  LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
  CUDBGDeviceInfoSizes *sizes = &device->info_sizes;
  U64 off = 0;
  
  //- jj: device record & attributes
  CUDBGDeviceInfo device_info = {0};
  str8_deserial_read_struct(data, off, &device_info);
  off += sizes->deviceInfoSize;
  B32 is_full = (device_info.responseType == CUDBG_RESPONSE_TYPE_FULL);
  String8 sm_update_mask = {0};
  String8 sm_active_mask = {0};
  for(U32 attribute = 0; attribute < 32; attribute += 1)
  {
    if(device_info.deviceAttributeFlags & (1u<<attribute))
    {
      String8 attribute_data = str8_substr(data, r1u64(off, off + sizes->deviceInfoAttributeSizes[attribute]));
      switch(attribute)
      {
        default:{}break;
        case CUDBG_DEVICE_ATTRIBUTE_SM_UPDATE_MASK:{sm_update_mask = attribute_data;}break;
        case CUDBG_DEVICE_ATTRIBUTE_SM_ACTIVE_MASK:{sm_active_mask = attribute_data;}break;
      }
      off += sizes->deviceInfoAttributeSizes[attribute];
    }
  }
  B32 good = (sm_active_mask.size*8 >= device->sm_count && (sm_update_mask.size == 0 || sm_update_mask.size*8 >= device->sm_count));
  if(good)
  {
    //- jj: a full response describes everything which exists
    if(is_full)
    {
      MemoryZero(device->warps, sizeof(LNX_DMN_CudaWarp)*device->warps_count);
    }
    
    //- jj: an update does not say which warps are no longer at a breakpoint (that ends when anything runs, & is no change to a warp) -> clear, then apply
    if(!is_full)
    {
      for EachIndex(warp_idx, device->warps_count)
      {
        device->warps[warp_idx].is_broken = 0;
        device->warps[warp_idx].hit_bp_handle = CUDBG_BREAKPOINT_HANDLE_INVALID;
      }
    }
    
    //- jj: SMs
    for(U32 sm = 0; sm < device->sm_count; sm += 1)
    {
      B32 sm_is_updated = (is_full || sm_update_mask.size == 0 || !!(sm_update_mask.str[sm/8] & (1u<<(sm%8))));
      B32 sm_is_active = !!(sm_active_mask.str[sm/8] & (1u<<(sm%8)));
      LNX_DMN_CudaWarp *sm_warps = &device->warps[(U64)sm*device->warps_per_sm];
      
      // jj: nothing is running on the SM anymore
      if(sm_is_updated && !sm_is_active)
      {
        MemoryZero(sm_warps, sizeof(LNX_DMN_CudaWarp)*device->warps_per_sm);
      }
      
      // jj: SM record & attributes, then its warps
      if(sm_is_updated && sm_is_active)
      {
        CUDBGSMInfo sm_info = {0};
        str8_deserial_read_struct(data, off, &sm_info);
        off += sizes->smInfoSize;
        U64 warp_update_mask = max_U64;
        for(U32 attribute = 0; attribute < 32; attribute += 1)
        {
          if(sm_info.smAttributeFlags & (1u<<attribute))
          {
            if(attribute == CUDBG_SM_ATTRIBUTE_WARP_UPDATE_MASK)
            {
              str8_deserial_read(data, off, &warp_update_mask, Min(sizeof(warp_update_mask), sizes->smInfoAttributeSizes[attribute]), 1);
            }
            off += sizes->smInfoAttributeSizes[attribute];
          }
        }
        for(U32 wp = 0; wp < device->warps_per_sm; wp += 1)
        {
          LNX_DMN_CudaWarp *warp = &sm_warps[wp];
          B32 warp_is_valid = !!(sm_info.warpValidMask & (1ull<<wp));
          B32 warp_is_updated = !!(warp_update_mask & (1ull<<wp));
          
          // jj: nothing is running in the slot anymore
          if(!warp_is_valid && warp->valid_lanes != 0)
          {
            MemoryZeroStruct(warp);
          }
          
          // jj: valid -> is it at a breakpoint?
          if(warp_is_valid)
          {
            warp->is_broken = !!(sm_info.warpBrokenMask & (1ull<<wp));
            if(!warp->is_broken)
            {
              warp->hit_bp_handle = CUDBG_BREAKPOINT_HANDLE_INVALID;
            }
          }
          
          // jj: warp record & attributes, then its lanes
          if(warp_is_valid && warp_is_updated)
          {
            CUDBGWarpInfo warp_info = {0};
            str8_deserial_read_struct(data, off, &warp_info);
            off += sizes->warpInfoSize;
            U32 lane_update_mask = max_U32;
            U32 exception = CUDBG_EXCEPTION_NONE;
            U64 error_pc = 0;
            U64 hit_bp_handle = CUDBG_BREAKPOINT_HANDLE_INVALID;
            for(U32 attribute = 0; attribute < 32; attribute += 1)
            {
              if(warp_info.warpAttributeFlags & (1u<<attribute))
              {
                U64 attribute_size = sizes->warpInfoAttributeSizes[attribute];
                switch(attribute)
                {
                  default:{}break;
                  case CUDBG_WARP_ATTRIBUTE_LANE_UPDATE_MASK:      {str8_deserial_read(data, off, &lane_update_mask, Min(sizeof(lane_update_mask), attribute_size), 1);}break;
                  case CUDBG_WARP_ATTRIBUTE_EXCEPTION:             {str8_deserial_read(data, off, &exception, Min(sizeof(exception), attribute_size), 1);}break;
                  case CUDBG_WARP_ATTRIBUTE_ERRORPC:               {str8_deserial_read(data, off, &error_pc, Min(sizeof(error_pc), attribute_size), 1);}break;
                  case CUDBG_WARP_ATTRIBUTE_HIT_BREAKPOINT_HANDLE: {str8_deserial_read(data, off, &hit_bp_handle, Min(sizeof(hit_bp_handle), attribute_size), 1);}break;
                }
                off += attribute_size;
              }
            }
            warp->grid_id         = warp_info.gridId;
            warp->block_idx       = lnx_dmn_cuda_dim3_from_cu_dim3(warp_info.blockIdx);
            warp->base_thread_idx = lnx_dmn_cuda_dim3_from_cu_dim3(warp_info.baseThreadIdx);
            warp->valid_lanes     = warp_info.validLanes;
            warp->active_lanes    = warp_info.activeLanes;
            warp->exception       = exception;
            warp->error_pc        = error_pc;
            warp->error_pc_valid  = !!(warp_info.warpAttributeFlags & (1u<<CUDBG_WARP_ATTRIBUTE_ERRORPC));
            warp->hit_bp_handle   = warp->is_broken ? hit_bp_handle : CUDBG_BREAKPOINT_HANDLE_INVALID;
            for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
            {
              if(warp_info.validLanes & lane_update_mask & (1u<<ln))
              {
                CUDBGLaneInfo lane_info = {0};
                str8_deserial_read_struct(data, off, &lane_info);
                off += sizes->laneInfoSize;
                if(warp_info.warpAttributeFlags & (1u<<CUDBG_WARP_ATTRIBUTE_LANE_ATTRIBUTES))
                {
                  U32 lane_attribute_flags = 0;
                  str8_deserial_read_struct(data, off, &lane_attribute_flags);
                  off += sizeof(lane_attribute_flags);
                  for(U32 attribute = 0; attribute < 32; attribute += 1)
                  {
                    if(lane_attribute_flags & (1u<<attribute))
                    {
                      off += sizes->laneInfoAttributeSizes[attribute];
                    }
                  }
                }
                warp->pcs[ln] = lane_info.virtualPC;
              }
            }
          }
        }
      }
    }
  }
  
  //- jj: a walk which ran past the end of the response did not mirror the agent's
  B32 result = (good && off <= data.size);
  return result;
}

internal void
lnx_dmn_cuda_mirror_refresh(void)
{
  Temp scratch = scratch_begin(0, 0);
  lnx_dmn_cuda_stop_caches_reset();
  for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
  {
    LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
    
    //- jj: ask for everything which changed since the last time; or, the first time, for everything
    U32 info_size = 0;
    U8 *info = push_array_no_zero(scratch.arena, U8, device->info_sizes.requiredBufferSize);
    CUDBGResult info_result = lnx_dmn_cudbg.getDeviceInfo(dev, device->mirror_is_valid ? CUDBG_RESPONSE_TYPE_UPDATE : CUDBG_RESPONSE_TYPE_FULL, info, device->info_sizes.requiredBufferSize, &info_size);
    device->mirror_is_valid = (info_result == CUDBG_SUCCESS && lnx_dmn_cuda_mirror_apply_device_info(dev, str8(info, info_size)));
    
    //- jj: unusable -> nothing is known about the device, until its next (full) response
    if(!device->mirror_is_valid && !lnx_dmn_cuda_state->is_broken)
    {
      MemoryZero(device->warps, sizeof(LNX_DMN_CudaWarp)*device->warps_count);
      log_infof("cuda: failed to read the state of device %u (%s)\n", dev, cudbgGetErrorString(info_result));
    }
    
    //- jj: threads which have an exception are said to be at the offending instruction; devices report most exceptions late, the warp having moved on
    for EachIndex(warp_idx, device->warps_count)
    {
      LNX_DMN_CudaWarp *warp = &device->warps[warp_idx];
      if(warp->valid_lanes != 0 && warp->exception != CUDBG_EXCEPTION_NONE)
      {
        U64 warp_lane_id = lnx_dmn_cuda_lane_id_from_warp(dev, warp);
        for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
        {
          if((warp->valid_lanes & (1u<<ln)) && lnx_dmn_cuda_exception_from_lane_id(warp_lane_id|ln) != CUDBG_EXCEPTION_NONE &&
             warp->error_pc_valid && lnx_dmn_cuda_module_from_vaddr(warp->error_pc) != 0)
          {
            warp->pcs[ln] = warp->error_pc;
          }
        }
      }
    }
  }
  scratch_end(scratch);
}

////////////////////////////////
//~ jj: Device Threads

internal void
lnx_dmn_cuda_thread_release(LNX_DMN_CudaThread *thread)
{
  DLLRemove(lnx_dmn_cuda_state->first_thread, lnx_dmn_cuda_state->last_thread, thread);
  lnx_dmn_cuda_state->thread_count -= 1;
  lnx_dmn_entity_release((LNX_DMN_Entity *)thread);
}

internal void
lnx_dmn_cuda_info_mark_debugger_thread(U64 lane_id, B32 is_debugger_thread)
{
  // jj: which threads are debugger threads is the one thing in the tables which changes while devices stay suspended
  LNX_DMN_CudaInfo *info = lnx_dmn_cuda_state->info;
  if(info != 0)
  {
    LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(lane_id);
    if(warp != 0 && warp->info != 0)
    {
      U32 ln = cuda_lane_coords_from_id(lane_id).ln;
      U32 group_idx = warp->info->lane_group_idxs[ln];
      CUDA_InfoGroup *group = &info->groups[group_idx];
      if(is_debugger_thread)
      {
        warp->info->debugger_thread_lanes |= (1u<<ln);
        group->flags |= CUDA_InfoThreadFlag_DebuggerThread;
      }
      else
      {
        warp->info->debugger_thread_lanes &= ~(1u<<ln);
        group->flags &= ~CUDA_InfoThreadFlag_DebuggerThread;
        for EachNode(t, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
        {
          LNX_DMN_CudaWarp *other = lnx_dmn_cuda_warp_from_lane_id(t->lane_id);
          if(other != 0 && other->info != 0 && other->info->lane_group_idxs[cuda_lane_coords_from_id(t->lane_id).ln] == group_idx)
          {
            group->flags |= CUDA_InfoThreadFlag_DebuggerThread;
            break;
          }
        }
      }
    }
    info->header.debugger_thread_count = lnx_dmn_cuda_state->thread_count;
  }
}

internal void
lnx_dmn_cuda_thread_report_exit_and_release(Arena *arena, DMN_EventList *events, LNX_DMN_CudaThread *thread)
{
  U64 lane_id = thread->lane_id;
  DMN_Event *e = dmn_event_list_push(arena, events);
  e->kind    = DMN_EventKind_ExitThread;
  e->process = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
  e->thread  = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
  lnx_dmn_cuda_thread_release(thread);
  lnx_dmn_cuda_info_mark_debugger_thread(lane_id, 0);
}

internal void
lnx_dmn_cuda_thread_sync_with_lane(LNX_DMN_CudaThread *thread, U64 lane_id)
{
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  thread->lane_id   = lane_id;
  thread->pc        = lnx_dmn_cuda_warp_from_lane_id(lane_id)->pcs[coords.ln];
  thread->exception = lnx_dmn_cuda_exception_from_lane_id(lane_id);
}

internal LNX_DMN_CudaThread *
lnx_dmn_cuda_thread_pin(Arena *arena, DMN_EventList *events, U64 lane_id)
{
  LNX_DMN_CudaThread *thread = 0;
  LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(lane_id);
  if(warp != 0)
  {
    Temp scratch = scratch_begin(&arena, 1);
    CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
    LNX_DMN_CudaGrid *grid = lnx_dmn_cuda_grid_from_id(coords.dev, warp->grid_id);
    LNX_DMN_CudaThreadKey key = {.grid_id = warp->grid_id, .block_idx = warp->block_idx, .thread_idx = lnx_dmn_cuda_thread_idx_from_warp_lane(warp, grid, coords.ln), .dev = coords.dev};
    
    //- jj: lane's thread is a debugger thread already -> take that
    for EachNode(t, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
    {
      if(MemoryMatchStruct(&t->key, &key))
      {
        thread = t;
        break;
      }
    }
    
    //- jj: otherwise -> make it one
    if(thread == 0)
    {
      // jj: make room: the least recently used thread goes
      if(lnx_dmn_cuda_state->thread_count >= lnx_dmn_cuda_state->max_threads)
      {
        LNX_DMN_CudaThread *focus = lnx_dmn_cuda_thread_from_handle(lnx_dmn_cuda_state->focus_thread);
        LNX_DMN_CudaThread *victim = 0;
        for EachNode(t, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
        {
          if(t != focus && (victim == 0 || t->use_serial < victim->use_serial))
          {
            victim = t;
          }
        }
        lnx_dmn_cuda_thread_report_exit_and_release(arena, events, victim);
      }
      
      // jj: allocate
      thread = &lnx_dmn_entity_alloc(LNX_DMN_EntityKind_CudaThread)->cuda_thread;
      thread->key = key;
      DLLPushBack(lnx_dmn_cuda_state->first_thread, lnx_dmn_cuda_state->last_thread, thread);
      lnx_dmn_cuda_state->thread_count += 1;
      
      // jj: report creation
      {
        DMN_Event *e = dmn_event_list_push(arena, events);
        e->kind                = DMN_EventKind_CreateThread;
        e->process             = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
        e->thread              = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
        e->arch                = Arch_cuda;
        e->code                = e->thread.u32[0];
        e->instruction_pointer = warp->pcs[coords.ln];
      }
      
      // jj: report name: "<kernel> block (b) thread (t)"
      {
        String8 kernel_name = str8_lit("kernel");
        String8 symbol_name = grid->good ? lnx_dmn_cuda_symbol_name_from_vaddr(grid->info.functionEntry) : str8_zero();
        if(symbol_name.size != 0)
        {
          kernel_name = lnx_dmn_cuda_display_name_from_symbol(scratch.arena, symbol_name);
        }
        DMN_Event *e = dmn_event_list_push(arena, events);
        e->kind    = DMN_EventKind_SetThreadName;
        e->process = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
        e->thread  = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
        e->string  = str8f(arena, "%S block %S thread %S", kernel_name,
                           lnx_dmn_cuda_string_from_coords(scratch.arena, key.block_idx, grid->grid_dim),
                           lnx_dmn_cuda_string_from_coords(scratch.arena, key.thread_idx, grid->block_dim));
      }
    }
    
    //- jj: bring up to date, mark as used
    lnx_dmn_cuda_thread_sync_with_lane(thread, lane_id);
    lnx_dmn_cuda_info_mark_debugger_thread(lane_id, 1);
    lnx_dmn_cuda_state->use_serial += 1;
    thread->use_serial = lnx_dmn_cuda_state->use_serial;
    scratch_end(scratch);
  }
  return thread;
}

internal void
lnx_dmn_cuda_threads_revalidate(Arena *arena, DMN_EventList *events)
{
  for(LNX_DMN_CudaThread *thread = lnx_dmn_cuda_state->first_thread, *next = 0; thread != 0; thread = next)
  {
    next = thread->next;
    
    //- jj: usually, threads stay where they are
    U64 lane_id = thread->lane_id;
    B32 found = 0;
    LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(lane_id);
    if(warp != 0 && warp->grid_id == thread->key.grid_id && MemoryMatchStruct(&warp->block_idx, &thread->key.block_idx))
    {
      LNX_DMN_CudaGrid *grid = lnx_dmn_cuda_grid_from_id(thread->key.dev, thread->key.grid_id);
      CUDA_Dim3 thread_idx = lnx_dmn_cuda_thread_idx_from_warp_lane(warp, grid, cuda_lane_coords_from_id(lane_id).ln);
      found = MemoryMatchStruct(&thread_idx, &thread->key.thread_idx);
    }
    
    //- jj: otherwise, look for where it went
    if(!found)
    {
      found = lnx_dmn_cuda_lane_id_from_thread_key(&thread->key, &lane_id);
    }
    
    //- jj: still exists -> bring up to date; gone -> report
    if(found) { lnx_dmn_cuda_thread_sync_with_lane(thread, lane_id); }
    else      { lnx_dmn_cuda_thread_report_exit_and_release(arena, events, thread); }
  }
  
  //- jj: threads are on a device, & none is a debugger thread -> the lowest becomes one: something to select, & to report threadless stops on
  for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count && lnx_dmn_cuda_state->first_thread == 0; dev += 1)
  {
    for EachIndex(warp_idx, lnx_dmn_cuda_state->devices[dev].warps_count)
    {
      LNX_DMN_CudaWarp *warp = &lnx_dmn_cuda_state->devices[dev].warps[warp_idx];
      LNX_DMN_CudaGrid *grid = (warp->valid_lanes != 0) ? lnx_dmn_cuda_grid_from_id(dev, warp->grid_id) : 0;
      if(grid != 0 && !grid->is_system)
      {
        lnx_dmn_cuda_thread_pin(arena, events, lnx_dmn_cuda_lane_id_from_warp(dev, warp)|ctz32(warp->valid_lanes));
        break;
      }
    }
  }
}

internal DMN_Handle
lnx_dmn_cuda_thread_handle_from_last_use(void)
{
  LNX_DMN_CudaThread *result = lnx_dmn_cuda_state->first_thread;
  for EachNode(thread, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
  {
    if(thread->use_serial > result->use_serial)
    {
      result = thread;
    }
  }
  return (result != 0) ? lnx_dmn_handle_from_entity((LNX_DMN_Entity *)result) : dmn_handle_zero();
}

////////////////////////////////
//~ jj: Register Blocks

internal CUDA_RegBlock *
lnx_dmn_cuda_regs_from_lane_id(U64 lane_id, LNX_DMN_CudaRegSections want)
{
  Temp scratch = scratch_begin(0, 0);
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(lane_id);
  
  //- jj: lane -> this stop's register block: a debugger thread's own, or the one which all other lanes share
  LNX_DMN_CudaLaneRegs **slot = &lnx_dmn_cuda_state->scratch_regs;
  for EachNode(thread, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
  {
    if(thread->lane_id == lane_id)
    {
      slot = &thread->regs;
      break;
    }
  }
  if(*slot == 0)
  {
    *slot = push_array(lnx_dmn_cuda_state->stop_arena, LNX_DMN_CudaLaneRegs, 1);
  }
  LNX_DMN_CudaLaneRegs *lane_regs = *slot;
  CUDA_RegBlock *regs = &lane_regs->regs;
  
  //- jj: identity, coordinates, & everything else which the mirror knows
  if(lane_regs->lane_id != lane_id || !(lane_regs->sections & LNX_DMN_CudaRegSection_Shallow))
  {
    MemoryZeroStruct(regs);
    lane_regs->lane_id  = lane_id;
    lane_regs->sections = LNX_DMN_CudaRegSection_Shallow;
    regs->dev = coords.dev;
    regs->sm  = coords.sm;
    regs->wp  = coords.wp;
    regs->ln  = coords.ln;
    regs->sp  = cuda_sp_from_call_depth(0);
    if(warp != 0)
    {
      LNX_DMN_CudaGrid *grid = lnx_dmn_cuda_grid_from_id(coords.dev, warp->grid_id);
      regs->pc          = warp->pcs[coords.ln];
      regs->param_base  = cuda_seg_addr_make(CUDA_SegKind_Param, lane_id, 0);
      regs->local_base  = cuda_seg_addr_make(CUDA_SegKind_Local, lane_id, 0);
      regs->shared_base = cuda_seg_addr_make(CUDA_SegKind_Shared, lane_id, 0);
      regs->grid_id     = warp->grid_id;
      regs->threadIdx   = lnx_dmn_cuda_thread_idx_from_warp_lane(warp, grid, coords.ln);
      regs->blockIdx    = warp->block_idx;
      regs->blockDim    = grid->block_dim;
      regs->gridDim     = grid->grid_dim;
      regs->exception   = lnx_dmn_cuda_exception_from_lane_id(lane_id) & ~CUDA_EXCEPTION_FLAG_WARP_WIDE;
      regs->valid       = !!lnx_dmn_cuda_state->devices_suspended;
    }
  }
  
  //- jj: hardware state: a request (or two) per section; none for a lane without a thread, or a running device
  LNX_DMN_CudaRegSections need = (want & ~lane_regs->sections);
  lane_regs->sections |= want;
  if(need != 0 && warp != 0 && lnx_dmn_cuda_state->devices_suspended && !lnx_dmn_cuda_state->is_broken)
  {
    LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[coords.dev];
    
    // jj: general purpose registers: as many as the warp's code uses
    if(need & LNX_DMN_CudaRegSection_R)
    {
      U32 reg_count = Min(device->reg_count, CUDA_REG_COUNT-1);
      U32 warp_reg_count = lnx_dmn_cuda_resources_from_lane_id(lane_id)->numRegisters;
      if(warp_reg_count != 0)
      {
        reg_count = Min(reg_count, warp_reg_count);
      }
      lnx_dmn_cudbg.readRegisterRange60(coords.dev, coords.sm, coords.wp, coords.ln, 0, reg_count, regs->r);
    }
    
    // jj: predicate registers
    if((need & LNX_DMN_CudaRegSection_P) && device->pred_count != 0)
    {
      lnx_dmn_cudbg.readPredicates(coords.dev, coords.sm, coords.wp, coords.ln, device->pred_count, regs->p);
    }
    
    // jj: condition code register
    if(need & LNX_DMN_CudaRegSection_CC)
    {
      lnx_dmn_cudbg.readCCRegister(coords.dev, coords.sm, coords.wp, coords.ln, &regs->cc);
    }
    
    // jj: return address stack: call depth, syscall call depth, then one address per call
    if(need & LNX_DMN_CudaRegSection_RA)
    {
      U32 call_depth = 0;
      U32 syscall_call_depth = 0;
      if(lnx_dmn_cudbg.readAllVirtualReturnAddresses(coords.dev, coords.sm, coords.wp, coords.ln, regs->ra, CUDA_MAX_CALL_DEPTH, &call_depth, &syscall_call_depth) == CUDBG_SUCCESS)
      {
        regs->call_depth = Min(call_depth, CUDA_MAX_CALL_DEPTH);
      }
      regs->sp = cuda_sp_from_call_depth(regs->call_depth);
    }
  }
  scratch_end(scratch);
  return regs;
}

internal B32
lnx_dmn_cuda_write_regs(U64 lane_id, CUDA_RegBlock *new_regs)
{
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(lane_id);
  CUDA_RegBlock *regs = lnx_dmn_cuda_regs_from_lane_id(lane_id, LNX_DMN_CudaRegSection_All);
  if(regs->valid)
  {
    //- jj: general purpose registers which differ: a request each
    for EachIndex(regno, CUDA_REG_COUNT-1)
    {
      if(new_regs->r[regno] != regs->r[regno] && lnx_dmn_cudbg.writeRegister(coords.dev, coords.sm, coords.wp, coords.ln, (U32)regno, new_regs->r[regno]) == CUDBG_SUCCESS)
      {
        regs->r[regno] = new_regs->r[regno];
      }
    }
    
    //- jj: predicate registers: all of them in one request
    U32 pred_count = lnx_dmn_cuda_state->devices[coords.dev].pred_count;
    if(!MemoryMatchArray(new_regs->p, regs->p) && lnx_dmn_cudbg.writePredicates(coords.dev, coords.sm, coords.wp, coords.ln, pred_count, new_regs->p) == CUDBG_SUCCESS)
    {
      MemoryCopy(regs->p, new_regs->p, sizeof(regs->p[0])*pred_count);
    }
    
    //- jj: condition code register; a device which has none takes the write & keeps reading zero -> read back what it holds
    if(new_regs->cc != regs->cc && lnx_dmn_cudbg.writeCCRegister(coords.dev, coords.sm, coords.wp, coords.ln, new_regs->cc) == CUDBG_SUCCESS)
    {
      lnx_dmn_cudbg.readCCRegister(coords.dev, coords.sm, coords.wp, coords.ln, &regs->cc);
    }
  }
  
  //- jj: good -> the lane's registers are now what was asked for; nothing else in a block can be written
  B32 result = MemoryMatchStruct(new_regs, regs);
  return result;
}

////////////////////////////////
//~ jj: Device State Tables

internal int
lnx_dmn_cuda_info_run_compare(LNX_DMN_CudaInfoRun *a, LNX_DMN_CudaInfoRun *b)
{
  int result = 0;
  if(0){}
  else if(a->grid->dev != b->grid->dev)                             { result = (a->grid->dev < b->grid->dev) ? -1 : +1; }
  else if(a->grid->grid_id != b->grid->grid_id)                     { result = (a->grid->grid_id < b->grid->grid_id) ? -1 : +1; }
  else if(a->vaddr != b->vaddr)                                     { result = (a->vaddr < b->vaddr) ? -1 : +1; }
  else if(a->block_linear_idx != b->block_linear_idx)               { result = (a->block_linear_idx < b->block_linear_idx) ? -1 : +1; }
  else if(a->first_thread_linear_idx != b->first_thread_linear_idx) { result = (a->first_thread_linear_idx < b->first_thread_linear_idx) ? -1 : +1; }
  return result;
}

internal int
lnx_dmn_cuda_info_warp_compare(CUDA_InfoWarp *a, CUDA_InfoWarp *b)
{
  int result = 0;
  if(a->kernel_idx != b->kernel_idx)
  {
    result = (a->kernel_idx < b->kernel_idx) ? -1 : +1;
  }
  if(result == 0)
  {
    result = cuda_dim3_compare(a->block_idx, b->block_idx);
  }
  if(result == 0)
  {
    result = cuda_dim3_compare(a->base_thread_idx, b->base_thread_idx);
  }
  return result;
}

internal LNX_DMN_CudaInfo *
lnx_dmn_cuda_info_from_mirror(void)
{
  if(lnx_dmn_cuda_state->info == 0)
  {
    Temp scratch = scratch_begin(0, 0);
    B32 is_live = (lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken && lnx_dmn_cuda_state->devices_suspended);
    
    //- jj: gather runs: the lanes of one warp which are at one program counter (commonly one or two runs per warp)
    typedef struct RunNode RunNode;
    struct RunNode
    {
      RunNode *next;
      LNX_DMN_CudaInfoRun v;
    };
    RunNode *first_run = 0;
    RunNode *last_run = 0;
    U64 runs_count = 0;
    U64 threads_count = 0;
    U64 warps_count = 0;
    U32 live_devices_count = is_live ? lnx_dmn_cuda_state->devices_count : 0;
    for(U32 dev = 0; dev < live_devices_count; dev += 1)
    {
      LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
      for EachIndex(warp_idx, device->warps_count)
      {
        LNX_DMN_CudaWarp *warp = &device->warps[warp_idx];
        LNX_DMN_CudaGrid *grid = (warp->valid_lanes != 0) ? lnx_dmn_cuda_grid_from_id(dev, warp->grid_id) : 0;
        if(grid != 0 && !grid->is_system)
        {
          for(U32 lanes_left = warp->valid_lanes; lanes_left != 0;)
          {
            // jj: take every remaining lane which is at the program counter of the lowest remaining one
            U32 first_lane = (U32)ctz32(lanes_left);
            U32 run_lanes = 0;
            for(U32 ln = first_lane; ln < CUDBG_MAX_LANES; ln += 1)
            {
              if((lanes_left & (1u<<ln)) && warp->pcs[ln] == warp->pcs[first_lane])
              {
                run_lanes |= (1u<<ln);
              }
            }
            lanes_left &= ~run_lanes;
            
            // jj: push
            RunNode *n = push_array(scratch.arena, RunNode, 1);
            SLLQueuePush(first_run, last_run, n);
            n->v.grid                    = grid;
            n->v.warp                    = warp;
            n->v.vaddr                   = warp->pcs[first_lane];
            n->v.block_linear_idx        = cuda_linear_idx_from_dim3(warp->block_idx, grid->grid_dim);
            n->v.first_thread_linear_idx = cuda_linear_idx_from_dim3(warp->base_thread_idx, grid->block_dim) + first_lane;
            n->v.warp_lane_id            = lnx_dmn_cuda_lane_id_from_warp(dev, warp);
            n->v.warp_seq                = warps_count;
            n->v.lanes                   = run_lanes;
            runs_count += 1;
          }
          threads_count += count_bits_set32(warp->valid_lanes);
          warps_count += 1;
        }
      }
    }
    
    //- jj: flatten & sort runs: by kernel, then program counter, then block & thread
    LNX_DMN_CudaInfoRun *runs = push_array_no_zero(scratch.arena, LNX_DMN_CudaInfoRun, runs_count);
    {
      U64 run_idx = 0;
      for EachNode(n, RunNode, first_run)
      {
        runs[run_idx] = n->v;
        run_idx += 1;
      }
    }
    quick_sort(runs, runs_count, sizeof(runs[0]), lnx_dmn_cuda_info_run_compare);
    
    //- jj: count kernels & groups
    U64 kernels_count = 0;
    U64 groups_count = 0;
    for EachIndex(run_idx, runs_count)
    {
      B32 new_kernel = (run_idx == 0 || runs[run_idx].grid != runs[run_idx-1].grid);
      B32 new_group = (new_kernel || runs[run_idx].vaddr != runs[run_idx-1].vaddr);
      kernels_count += !!new_kernel;
      groups_count += !!new_group;
    }
    
    //- jj: allocate tables, fill header
    LNX_DMN_CudaInfo *info = push_array(lnx_dmn_cuda_state->stop_arena, LNX_DMN_CudaInfo, 1);
    info->kernels = push_array(lnx_dmn_cuda_state->stop_arena, CUDA_InfoKernel, kernels_count);
    info->groups  = push_array(lnx_dmn_cuda_state->stop_arena, CUDA_InfoGroup, groups_count);
    info->thread_lane_ids = push_array_no_zero(lnx_dmn_cuda_state->stop_arena, U32, threads_count);
    info->warps   = push_array(lnx_dmn_cuda_state->stop_arena, CUDA_InfoWarp, warps_count);
    info->header.magic                 = CUDA_INFO_MAGIC;
    info->header.version               = CUDA_INFO_VERSION;
    info->header.gen                   = lnx_dmn_cuda_state->stop_gen;
    info->header.device_count          = lnx_dmn_cuda_state->devices_count;
    info->header.kernel_count          = kernels_count;
    info->header.group_count           = groups_count;
    info->header.thread_count          = threads_count;
    info->header.is_suspended          = is_live;
    info->header.debugger_thread_count = lnx_dmn_cuda_state->thread_count;
    info->header.debugger_thread_limit = lnx_dmn_cuda_state->max_threads;
    info->header.warp_count            = warps_count;
    for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
    {
      info->header.thread_capacity += lnx_dmn_cuda_state->devices[dev].warps_count*lnx_dmn_cuda_state->devices[dev].lanes_per_warp;
    }
    
    //- jj: fill kernels, groups, threads & warps
    {
      U64 kernel_idx = 0;
      U64 group_idx = 0;
      U64 thread_idx = 0;
      CUDA_InfoKernel *kernel = 0;
      CUDA_InfoGroup *group = 0;
      for EachIndex(run_idx, runs_count)
      {
        LNX_DMN_CudaInfoRun *run = &runs[run_idx];
        LNX_DMN_CudaWarp *warp = run->warp;
        LNX_DMN_CudaGrid *grid = run->grid;
        B32 new_kernel = (run_idx == 0 || run->grid != runs[run_idx-1].grid);
        B32 new_group = (new_kernel || run->vaddr != runs[run_idx-1].vaddr);
        B32 new_block = (new_group || run->block_linear_idx != runs[run_idx-1].block_linear_idx);
        if(new_kernel)
        {
          kernel = &info->kernels[kernel_idx];
          kernel_idx += 1;
          kernel->grid_id          = grid->grid_id;
          kernel->entry_vaddr      = grid->info.functionEntry;
          String8 name = lnx_dmn_cuda_display_name_from_symbol(scratch.arena, lnx_dmn_cuda_symbol_name_from_vaddr(grid->info.functionEntry));
          MemoryCopy(kernel->name, name.str, Min(name.size, sizeof(kernel->name)-1));
          kernel->context          = grid->info.context;
          kernel->first_group_idx  = group_idx;
          kernel->first_thread_idx = thread_idx;
          kernel->grid_dim         = grid->grid_dim;
          kernel->block_dim        = grid->block_dim;
          kernel->dev              = grid->dev;
          kernel->host_tid         = grid->info.tid;
        }
        if(new_group)
        {
          group = &info->groups[group_idx];
          group_idx += 1;
          group->kernel_idx       = kernel_idx - 1;
          group->vaddr            = run->vaddr;
          group->first_thread_idx = thread_idx;
          group->first_block_idx  = warp->block_idx;
          kernel->group_count += 1;
        }
        if(new_block)
        {
          group->block_count += 1;
          group->last_block_idx = warp->block_idx;
        }
        
        // jj: the warp's own record: filled by its first run, extended by the rest
        B32 warp_is_at_breakpoint = (warp->is_broken && warp->hit_bp_handle != CUDBG_BREAKPOINT_HANDLE_INVALID);
        CUDA_InfoWarp *info_warp = &info->warps[run->warp_seq];
        if(info_warp->valid_lanes == 0)
        {
          info_warp->regs_vaddr            = cuda_seg_addr_make(CUDA_SegKind_Regs, run->warp_lane_id, 0);
          info_warp->kernel_idx            = kernel_idx - 1;
          info_warp->block_idx             = warp->block_idx;
          info_warp->base_thread_idx       = warp->base_thread_idx;
          info_warp->valid_lanes           = warp->valid_lanes;
          info_warp->active_lanes          = warp->active_lanes;
          info_warp->flags                 = warp_is_at_breakpoint ? CUDA_InfoWarpFlag_AtBreakpoint : 0;
        }
        else
        {
          info_warp->flags |= CUDA_InfoWarpFlag_Diverged;
        }
        
        // A header or map read only needs the lane order and summary flags.
        U32 count = count_bits_set32(run->lanes);
        group->thread_count += count;
        kernel->thread_count += count;
        if(warp->active_lanes & run->lanes)
        {
          group->flags |= CUDA_InfoThreadFlag_Active;
          if(warp_is_at_breakpoint) { group->flags |= CUDA_InfoThreadFlag_AtBreakpoint; }
        }
        for(U32 lanes = run->lanes; lanes != 0; lanes &= lanes-1)
        {
          U32 ln = (U32)ctz32(lanes);
          U64 lane_id = run->warp_lane_id|ln;
          info->thread_lane_ids[thread_idx++] = (U32)lane_id;
          info_warp->lane_group_idxs[ln] = (U32)(group_idx - 1);
          if(warp->exception != CUDBG_EXCEPTION_NONE)
          {
            U32 exception = lnx_dmn_cuda_exception_from_lane_id(lane_id);
            if(exception != CUDBG_EXCEPTION_NONE)
            {
              info_warp->exception_lanes |= (1u<<ln);
              group->flags |= CUDA_InfoThreadFlag_HasException;
              kernel->flags |= CUDA_InfoKernelFlag_HasException;
              if(group->exception == CUDBG_EXCEPTION_NONE) { group->exception = exception & ~CUDA_EXCEPTION_FLAG_WARP_WIDE; }
            }
          }
        }
      }
    }
    
    //- jj: sort warps by kernel, block & thread; find each kernel's, & count its blocks
    quick_sort(info->warps, warps_count, sizeof(info->warps[0]), lnx_dmn_cuda_info_warp_compare);
    for EachIndex(warp_idx, warps_count)
    {
      CUDA_InfoWarp *warp = &info->warps[warp_idx];
      CUDA_SegAddr addr = {0};
      cuda_seg_addr_unpack(warp->regs_vaddr, &addr);
      CUDA_LaneCoords coords = cuda_lane_coords_from_id(addr.slot);
      lnx_dmn_cuda_warp_from_coords(coords.dev, coords.sm, coords.wp)->info = warp;
      CUDA_InfoKernel *kernel = &info->kernels[warp->kernel_idx];
      if(kernel->warp_count == 0)
      {
        kernel->first_warp_idx = warp_idx;
      }
      kernel->block_count += (kernel->warp_count == 0 || !MemoryMatchStruct(&warp->block_idx, &warp[-1].block_idx));
      kernel->warp_count += 1;
    }
    lnx_dmn_cuda_state->info = info;
    for EachNode(t, LNX_DMN_CudaThread, lnx_dmn_cuda_state->first_thread)
    {
      lnx_dmn_cuda_info_mark_debugger_thread(t->lane_id, 1);
    }
    scratch_end(scratch);
  }
  return lnx_dmn_cuda_state->info;
}

// The memory cache can request any byte range, including parts of the first and last records.
internal void
lnx_dmn_cuda_info_read_threads(LNX_DMN_CudaInfo *info, U64 off, void *dst, U64 size)
{
  U64 idx = off/sizeof(CUDA_InfoThread);
  U64 skip = off%sizeof(CUDA_InfoThread);
  for(U64 copied = 0; copied < size; idx += 1, skip = 0)
  {
    U32 lane_id = info->thread_lane_ids[idx];
    U32 ln = cuda_lane_coords_from_id(lane_id).ln;
    U32 lane_bit = 1u<<ln;
    LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_lane_id(lane_id);
    CUDA_InfoWarp *w = warp->info;
    CUDA_Dim3 block_dim = info->kernels[w->kernel_idx].block_dim;
    U64 base = cuda_linear_idx_from_dim3(w->base_thread_idx, block_dim);
    CUDA_InfoThread thread = {0};
    thread.regs_vaddr = cuda_regs_vaddr_from_warp_ln(w->regs_vaddr, ln);
    thread.vaddr      = warp->pcs[ln];
    thread.grid_id    = warp->grid_id;
    thread.kernel_idx = w->kernel_idx;
    thread.block_idx  = w->block_idx;
    thread.thread_idx = cuda_dim3_from_linear_idx(base + ln, block_dim);
    if(w->active_lanes & lane_bit)
    {
      thread.flags |= CUDA_InfoThreadFlag_Active;
      if(w->flags & CUDA_InfoWarpFlag_AtBreakpoint) { thread.flags |= CUDA_InfoThreadFlag_AtBreakpoint; }
    }
    if(w->exception_lanes & lane_bit)
    {
      thread.flags |= CUDA_InfoThreadFlag_HasException;
      thread.exception = warp->lane_exceptions[ln] & ~CUDA_EXCEPTION_FLAG_WARP_WIDE;
    }
    if(w->debugger_thread_lanes & lane_bit) { thread.flags |= CUDA_InfoThreadFlag_DebuggerThread; }
    if(skip == 0 && size - copied >= sizeof(thread))
    {
      MemoryCopy((U8 *)dst + copied, &thread, sizeof(thread));
      copied += sizeof(thread);
    }
    else
    {
      U64 n = Min(size - copied, sizeof(thread) - skip);
      MemoryCopy((U8 *)dst + copied, (U8 *)&thread + skip, n);
      copied += n;
    }
  }
}

////////////////////////////////
//~ jj: Device Traps

internal B32
lnx_dmn_cuda_trap_is_device(DMN_Trap *trap)
{
  // jj: device traps are not written into memory; the debug agent is handed them
  B32 result = (lnx_dmn_cuda_state->process != 0 && dmn_handle_match(trap->process, lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process)) && lnx_dmn_cuda_module_from_vaddr(trap->vaddr) != 0);
  return result;
}

internal DMN_Trap *
lnx_dmn_cuda_trap_from_vaddr(DMN_RunCtrls *ctrls, U64 vaddr)
{
  DMN_Trap *result = 0;
  DMN_Handle process_handle = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
  for EachNode(n, DMN_TrapChunkNode, ctrls->traps.first)
  {
    for EachIndex(n_idx, n->count)
    {
      DMN_Trap *trap = n->v+n_idx;
      if(result == 0 && trap->flags == 0 && trap->vaddr == vaddr && dmn_handle_match(trap->process, process_handle))
      {
        result = trap;
      }
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Device Stops

internal void
lnx_dmn_cuda_suspend_devices(void)
{
  if(!lnx_dmn_cuda_state->devices_suspended)
  {
    lnx_dmn_cuda_state->devices_suspended = (lnx_dmn_cudbg.suspendAllDevices(0) == CUDBG_SUCCESS);
  }
}

internal B32
lnx_dmn_cuda_event_list_has_stop(DMN_EventList *events)
{
  B32 result = 0;
  for EachNode(n, DMN_EventNode, events->first)
  {
    switch(n->v.kind)
    {
      default:{}break;
      case DMN_EventKind_Breakpoint:
      case DMN_EventKind_Trap:
      case DMN_EventKind_SingleStep:
      case DMN_EventKind_Exception:
      case DMN_EventKind_Halt:
      case DMN_EventKind_Error:
      {
        result = 1;
      }break;
    }
  }
  return result;
}

internal void
lnx_dmn_cuda_push_event_exception(Arena *arena, DMN_EventList *events, DMN_Handle thread, U64 vaddr, U32 exception)
{
  DMN_Event *e = dmn_event_list_push(arena, events);
  e->kind                = DMN_EventKind_Exception;
  e->process             = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
  e->thread              = thread;
  e->instruction_pointer = vaddr;
  e->address             = vaddr;
  e->code                = CUDA_EXCEPTION_CODE_BASE | exception;
  e->exception_repeated  = 1;
}

internal void
lnx_dmn_cuda_stop_offer(LNX_DMN_CudaStop *stop, LNX_DMN_CudaStop *candidate)
{
  B32 is_better = 0;
  S32 block_compare = cuda_dim3_compare(candidate->block_idx, stop->block_idx);
  if(0){}
  else if(!stop->has_lane)                       { is_better = 1; }
  else if(stop->is_focus != candidate->is_focus) { is_better = candidate->is_focus; }
  else if(stop->grid_id != candidate->grid_id)   { is_better = (candidate->grid_id < stop->grid_id); }
  else                                           { is_better = (block_compare < 0 || (block_compare == 0 && candidate->thread_linear_idx < stop->thread_linear_idx)); }
  if(is_better)
  {
    *stop = *candidate;
  }
}

internal LNX_DMN_CudaStopArray
lnx_dmn_cuda_stops_from_ctrls(Arena *arena, DMN_RunCtrls *ctrls)
{
  Temp scratch = scratch_begin(&arena, 1);
  LNX_DMN_CudaThread *focus = lnx_dmn_cuda_thread_from_handle(lnx_dmn_cuda_state->focus_thread);
  U64 focus_lane_id = (focus != 0) ? focus->lane_id : max_U64;
  
  //- jj: one slot per cause (an exception, each breakpoint, a trap compiled into device code), attributed to the focused thread if it took part, else the lowest
  LNX_DMN_CudaStopArray result = {0};
  result.count = lnx_dmn_cuda_state->bp_count + 2;
  result.v = push_array(arena, LNX_DMN_CudaStop, result.count);
  LNX_DMN_CudaStop *exception_stop = &result.v[0];
  LNX_DMN_CudaStop *bp_stops = &result.v[1];
  LNX_DMN_CudaStop *trap_stop = &result.v[result.count-1];
  
  //- jj: walk the mirror
  for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
  {
    LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
    for EachIndex(warp_idx, device->warps_count)
    {
      LNX_DMN_CudaWarp *warp = &device->warps[warp_idx];
      B32 has_exception = (warp->exception != CUDBG_EXCEPTION_NONE);
      B32 is_at_breakpoint = (warp->is_broken && warp->hit_bp_handle != CUDBG_BREAKPOINT_HANDLE_INVALID);
      LNX_DMN_CudaGrid *grid = (warp->valid_lanes != 0 && (has_exception || is_at_breakpoint)) ? lnx_dmn_cuda_grid_from_id(dev, warp->grid_id) : 0;
      if(grid != 0 && !grid->is_system)
      {
        U64 warp_lane_id = lnx_dmn_cuda_lane_id_from_warp(dev, warp);
        U64 base_linear_idx = cuda_linear_idx_from_dim3(warp->base_thread_idx, grid->block_dim);
        B32 holds_focus = (focus_lane_id != max_U64 && (focus_lane_id & ~(U64)(CUDA_MAX_LANES_PER_WARP-1)) == warp_lane_id);
        U32 focus_ln = (U32)(focus_lane_id & (CUDA_MAX_LANES_PER_WARP-1));
        LNX_DMN_CudaStop warp_stop = {.has_lane = 1, .grid_id = warp->grid_id, .block_idx = warp->block_idx};
        
        // jj: exceptions: of each lane which has one
        if(has_exception)
        {
          for(U32 ln = 0; ln < CUDBG_MAX_LANES; ln += 1)
          {
            U32 exception = (warp->valid_lanes & (1u<<ln)) ? lnx_dmn_cuda_exception_from_lane_id(warp_lane_id|ln) : CUDBG_EXCEPTION_NONE;
            if(exception != CUDBG_EXCEPTION_NONE)
            {
              LNX_DMN_CudaStop candidate = warp_stop;
              candidate.kind              = DMN_EventKind_Exception;
              candidate.exception         = exception;
              candidate.is_focus          = (holds_focus && ln == focus_ln);
              candidate.lane_id           = warp_lane_id|ln;
              candidate.thread_linear_idx = base_linear_idx + ln;
              lnx_dmn_cuda_stop_offer(exception_stop, &candidate);
            }
          }
        }
        
        // jj: breakpoints & traps: every active lane of the warp arrived
        U32 lanes = (warp->valid_lanes & warp->active_lanes);
        if(is_at_breakpoint && lanes != 0)
        {
          U32 ln = (holds_focus && (lanes & (1u<<focus_ln))) ? focus_ln : (U32)ctz32(lanes);
          LNX_DMN_CudaStop candidate = warp_stop;
          candidate.kind              = (warp->hit_bp_handle == CUDBG_BREAKPOINT_HANDLE_TRAP) ? DMN_EventKind_Trap : DMN_EventKind_Breakpoint;
          candidate.is_focus          = (holds_focus && ln == focus_ln);
          candidate.lane_id           = warp_lane_id|ln;
          candidate.thread_linear_idx = base_linear_idx + ln;
          if(warp->hit_bp_handle == CUDBG_BREAKPOINT_HANDLE_TRAP)
          {
            lnx_dmn_cuda_stop_offer(trap_stop, &candidate);
          }
          else
          {
            U64 bp_idx = 0;
            for EachNode(bp, LNX_DMN_CudaBreakpoint, lnx_dmn_cuda_state->first_bp)
            {
              if(bp->handle == warp->hit_bp_handle && bp->dev == dev)
              {
                lnx_dmn_cuda_stop_offer(&bp_stops[bp_idx], &candidate);
                break;
              }
              bp_idx += 1;
            }
          }
        }
      }
    }
  }
  
  //- jj: no thread has an exception -> look for one which a device raised for a multiprocessor as a whole (e.g. by warps which are gone already)
  if(exception_stop->kind == DMN_EventKind_Null && lnx_dmn_cuda_state->devices_suspended && !lnx_dmn_cuda_state->is_broken)
  {
    for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
    {
      LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
      
      // jj: which multiprocessors have an exception?
      U64 sm_mask[(CUDA_MAX_SMS+63)/64] = {0};
      if(exception_stop->kind == DMN_EventKind_Null)
      {
        lnx_dmn_cudbg.readDeviceExceptionState(dev, sm_mask, ArrayCount(sm_mask));
      }
      for(U32 sm = 0; sm < device->sm_count; sm += 1)
      {
        if(exception_stop->kind == DMN_EventKind_Null && (sm_mask[sm/64] & (1ull<<(sm%64))))
        {
          // jj: which one? exception, error pc, whether the error pc is valid
          CUDBGException_t exception = CUDBG_EXCEPTION_NONE;
          U64 error_pc = 0;
          bool error_pc_valid = 0;
          if(lnx_dmn_cudbg.readSmException(dev, sm, &exception, &error_pc, &error_pc_valid) == CUDBG_SUCCESS && exception != CUDBG_EXCEPTION_NONE)
          {
            exception_stop->kind      = DMN_EventKind_Exception;
            exception_stop->exception = exception;
            exception_stop->vaddr     = error_pc_valid ? error_pc : 0;
            
            // jj: a thread on that multiprocessor, if there is any, is the best guess
            for(U32 wp = 0; wp < device->warps_per_sm; wp += 1)
            {
              LNX_DMN_CudaWarp *warp = lnx_dmn_cuda_warp_from_coords(dev, sm, wp);
              if(!exception_stop->has_lane && warp->valid_lanes != 0 && !lnx_dmn_cuda_grid_from_id(dev, warp->grid_id)->is_system)
              {
                exception_stop->has_lane = 1;
                exception_stop->lane_id = cuda_lane_id_make(dev, sm, wp, (U32)ctz32(warp->valid_lanes));
              }
            }
          }
        }
      }
    }
  }
  
  //- jj: a breakpoint is a cause only if this run still has its trap
  {
    U64 bp_idx = 0;
    for EachNode(bp, LNX_DMN_CudaBreakpoint, lnx_dmn_cuda_state->first_bp)
    {
      DMN_Trap *trap = lnx_dmn_cuda_trap_from_vaddr(ctrls, bp->vaddr);
      if(trap != 0)
      {
        bp_stops[bp_idx].vaddr = bp->vaddr;
        bp_stops[bp_idx].trap_id = trap->id;
      }
      else
      {
        MemoryZeroStruct(&bp_stops[bp_idx]);
      }
      bp_idx += 1;
    }
  }
  
  //- jj: drop empty slots; what is left is in order of importance
  {
    U64 count = 0;
    for EachIndex(idx, result.count)
    {
      if(result.v[idx].kind != DMN_EventKind_Null)
      {
        result.v[count] = result.v[idx];
        count += 1;
      }
    }
    result.count = count;
  }
  scratch_end(scratch);
  return result;
}

internal void
lnx_dmn_cuda_push_stop_events(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls)
{
  Temp scratch = scratch_begin(&arena, 1);
  LNX_DMN_CudaStopArray stops = lnx_dmn_cuda_stops_from_ctrls(scratch.arena, ctrls);
  for EachIndex(idx, stops.count)
  {
    // jj: the thread which the cause is attributed to becomes a debugger thread
    LNX_DMN_CudaStop *stop = &stops.v[idx];
    LNX_DMN_CudaThread *thread = stop->has_lane ? lnx_dmn_cuda_thread_pin(arena, events, stop->lane_id) : 0;
    
    //- jj: an exception with no thread to blame is reported on the host
    if(!stop->has_lane)
    {
      lnx_dmn_cuda_push_event_exception(arena, events, lnx_dmn_handle_from_thread(lnx_dmn_cuda_state->process->first_thread), stop->vaddr, stop->exception);
    }
    
    //- jj: exception of a thread
    else if(thread != 0 && stop->kind == DMN_EventKind_Exception)
    {
      lnx_dmn_cuda_push_event_exception(arena, events, lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread), thread->pc, stop->exception);
    }
    
    //- jj: thread at a breakpoint, or at a trap
    else if(thread != 0)
    {
      DMN_Event *e = dmn_event_list_push(arena, events);
      e->kind                = stop->kind;
      e->process             = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
      e->thread              = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
      e->instruction_pointer = (stop->kind == DMN_EventKind_Breakpoint) ? stop->vaddr : thread->pc;
      e->user_data           = stop->trap_id;
    }
  }
  scratch_end(scratch);
}

////////////////////////////////
//~ jj: Stepping One Device Thread

internal B32
lnx_dmn_cuda_single_step(Arena *arena, DMN_EventList *events, LNX_DMN_CudaThread *thread)
{
  //- jj: step the thread's warp, by one instruction
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(thread->lane_id);
  U64 warp_mask = 0;
  CUDBGResult step_result = lnx_dmn_cudbg.singleStepWarp(coords.dev, coords.sm, coords.wp, coords.ln, 1, CUDBG_SINGLE_STEP_FLAGS_NONE, &warp_mask);
  B32 result = (step_result == CUDBG_SUCCESS);
  
  //- jj: stepped -> bring the mirror & threads up to date
  if(result)
  {
    lnx_dmn_cuda_mirror_refresh();
    lnx_dmn_cuda_threads_revalidate(arena, events);
  }
  else
  {
    log_infof("cuda: single step failed (%s)\n", cudbgGetErrorString(step_result));
  }
  return result;
}

internal B32
lnx_dmn_cuda_resume_warp(LNX_DMN_CudaThread *thread, U64 vaddr)
{
  //- jj: resume the thread's warp until it gets to a breakpoint; the agent says when it stopped
  CUDA_LaneCoords coords = cuda_lane_coords_from_id(thread->lane_id);
  B32 result = (lnx_dmn_cudbg.resumeWarpsUntilPC(coords.dev, coords.sm, 1ull<<coords.wp, vaddr, CUDBG_SINGLE_STEP_FLAGS_NON_BLOCKING) == CUDBG_SUCCESS);
  if(result)
  {
    lnx_dmn_cuda_state->devices_suspended      = 0;
    lnx_dmn_cuda_state->devices_ran_since_scan = 1;
    lnx_dmn_cuda_state->mirror_is_stale        = 1;
    lnx_dmn_cuda_state->solo_thread            = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
    lnx_dmn_cuda_state->solo_is_running        = 1;
  }
  return result;
}

internal B32
lnx_dmn_cuda_push_solo_arrival_events(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls, DMN_Handle thread_handle)
{
  B32 result = 0;
  LNX_DMN_CudaThread *thread = lnx_dmn_cuda_thread_from_handle(thread_handle);
  DMN_Trap *trap = (thread != 0) ? lnx_dmn_cuda_trap_from_vaddr(ctrls, thread->pc) : 0;
  
  //- jj: the thread is gone (it ran off of the end of its kernel) -> nothing is left to step; the run ends in a halt, on a thread which is still there
  if(thread == 0)
  {
    DMN_Event *e = dmn_event_list_push(arena, events);
    e->kind    = DMN_EventKind_Halt;
    e->process = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
    e->thread  = lnx_dmn_cuda_thread_handle_from_last_use();
    result = 1;
  }
  
  //- jj: the thread got to one of the step's traps
  else if(trap != 0)
  {
    DMN_Event *e = dmn_event_list_push(arena, events);
    e->kind                = DMN_EventKind_Breakpoint;
    e->process             = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
    e->thread              = thread_handle;
    e->instruction_pointer = thread->pc;
    e->user_data           = trap->id;
    result = 1;
  }
  return result;
}

////////////////////////////////
//~ jj: Device Memory

internal CUDBGResult
lnx_dmn_cuda_read_memory(CUDA_SegKind kind, U64 lane_id, U64 off, void *dst, U64 size)
{
  CUDBGResult result = CUDBG_ERROR_INVALID_ARGS;
  CUDA_LaneCoords lane = cuda_lane_coords_from_id(lane_id);
  switch(kind)
  {
    default:{}break;
    case CUDA_SegKind_Null:   {result = lnx_dmn_cudbg.readGlobalMemory(off, dst, (U32)size);}break;
    case CUDA_SegKind_Param:  {result = lnx_dmn_cudbg.readParamMemory(lane.dev, lane.sm, lane.wp, off, dst, (U32)size);}break;
    case CUDA_SegKind_Local:  {result = lnx_dmn_cudbg.readLocalMemory(lane.dev, lane.sm, lane.wp, lane.ln, off, dst, (U32)size);}break;
    case CUDA_SegKind_Shared: {result = lnx_dmn_cudbg.readSharedMemory(lane.dev, lane.sm, lane.wp, off, dst, (U32)size);}break;
  }
  return result;
}

internal U64
lnx_dmn_cuda_read_param_memory(U64 lane_id, U64 off, void *dst, U64 size)
{
  // jj: a read fails as a whole if any of it is not backed by parameters, & their extent is not known -> a failed read is
  // retried as two halves, down to 8 bytes; what cannot be read is zeroed. returns the number of bytes read.
  U64 result = 0;
  if(size != 0 && !lnx_dmn_cuda_state->is_broken)
  {
    if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Param, lane_id, off, dst, size) == CUDBG_SUCCESS)
    {
      result = size;
    }
    else if(size > 8)
    {
      U64 split = AlignDownPow2(off + size/2, 8);
      if(split <= off || split >= off + size)
      {
        split = off + size/2;
      }
      result += lnx_dmn_cuda_read_param_memory(lane_id, off, dst, split - off);
      result += lnx_dmn_cuda_read_param_memory(lane_id, split, (U8 *)dst + (split - off), off + size - split);
    }
    else
    {
      MemoryZero(dst, size);
    }
  }
  return result;
}

////////////////////////////////
//~ jj: Hooks (Called By The Linux Demon)

//- jj: layer init

internal void
lnx_dmn_cuda_init(void)
{
  Arena *arena = arena_alloc();
  lnx_dmn_cuda_state = push_array(arena, LNX_DMN_CudaState, 1);
  lnx_dmn_cuda_state->arena          = arena;
  lnx_dmn_cuda_state->mutex          = mutex_alloc();
  lnx_dmn_cuda_state->max_threads    = 16;
  for EachElement(idx, lnx_dmn_cuda_state->pipe_fds) { lnx_dmn_cuda_state->pipe_fds[idx] = -1; }
  lnx_dmn_cuda_state->child_event_fd = -1;
}

internal void
lnx_dmn_cuda_init_session_resources(void)
{
  lnx_dmn_cuda_state->session_arena  = arena_alloc();
  lnx_dmn_cuda_state->stop_arena     = arena_alloc();
  lnx_dmn_cuda_state->child_event_fd = eventfd(0, EFD_NONBLOCK|EFD_CLOEXEC);
  
  //- jj: delete what has been in the cache folder for more than a week: ptx texts, & what a debugger which was killed left
  Temp scratch = scratch_begin(0, 0);
  DenseTime week = 7ull*24*60*61*1000;
  DenseTime now = dense_time_from_date_time(now_time_universal());
  lnx_dmn_cuda_state->cache_folder = cuda_cache_folder(lnx_dmn_cuda_state->arena);
  FileIter *it = file_iter_begin(scratch.arena, lnx_dmn_cuda_state->cache_folder, FileIterFlag_SkipFolders);
  for(FileInfo info = {0}; file_iter_next(scratch.arena, it, &info);)
  {
    if(info.props.modified + week < now)
    {
      delete_file_at_path(str8f(scratch.arena, "%S/%S", lnx_dmn_cuda_state->cache_folder, info.name));
    }
  }
  file_iter_end(it);
  scratch_end(scratch);
}

//- jj: debuggee lifetime

internal void
lnx_dmn_cuda_notify_host_module_load(LNX_DMN_Process *process, String8 module_path, U64 base_vaddr)
{
  if(str8_match(str8_skip_last_slash(module_path), str8_lit("libcuda.so"), StringMatchFlag_RightSideSloppy)) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    if(lnx_dmn_cuda_state->session_arena == 0)
    {
      lnx_dmn_cuda_init_session_resources();
    }

    //- jj: only one CUDA debuggee at a time is supported
    if(lnx_dmn_cuda_state->process != 0)
    {
      log_user_errorf("A second CUDA process (%d) was launched; only the first can have its GPU code debugged.", (int)process->pid);
    }
    
    //- jj: have the driver bring up its debug agent for us; good -> watch for host stops alongside the agent
    B32 is_attach = 0;
    if(lnx_dmn_cuda_state->process == 0 && lnx_dmn_cuda_state->child_event_fd >= 0 && lnx_dmn_cuda_agent_begin(process, module_path, base_vaddr, &is_attach))
    {
      lnx_dmn_cuda_state->process                = process;
      lnx_dmn_cuda_state->is_initialized         = 0;
      lnx_dmn_cuda_state->is_broken              = 0;
      lnx_dmn_cuda_state->attach_is_pending      = is_attach;
      lnx_dmn_cuda_state->devices_suspended      = 0;
      lnx_dmn_cuda_state->devices_ran_since_scan = 1;
      lnx_dmn_cuda_state->device_stop_pending    = 0;
      sigaction(SIGCHLD, &(struct sigaction){.sa_handler = lnx_dmn_cuda_sigchld, .sa_flags = SA_RESTART}, &lnx_dmn_cuda_state->saved_sigchld);
    }
  }
}

internal void
lnx_dmn_cuda_notify_process_exit(Arena *arena, DMN_EventList *events, LNX_DMN_Process *process, B32 report_events)
{
  //- jj: process was let go of while its driver was still attaching -> see the attach through, then let go of devices
  // NOTE(jj): a driver which loses its debugger before the attach is complete crashes
  if(lnx_dmn_cuda_state->process == process && process->state == LNX_DMN_ProcessState_Detached)
  {
    DMN_RunCtrls ctrls = {0};
    for(U64 ms = 0; lnx_dmn_cuda_state->attach_is_pending && !lnx_dmn_cuda_state->is_broken && ms < 20000; ms += 1)
    {
      sleep_ms(1);
      lnx_dmn_cuda_handle_stop(arena, events, &ctrls, 0);
    }
    lnx_dmn_cuda_notify_process_detach(process);
  }
  if(lnx_dmn_cuda_state->process == process) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    //- jj: threads
    for(LNX_DMN_CudaThread *thread = lnx_dmn_cuda_state->first_thread, *next = 0; thread != 0; thread = next)
    {
      next = thread->next;
      if(report_events) { lnx_dmn_cuda_thread_report_exit_and_release(arena, events, thread); }
      else              { lnx_dmn_cuda_thread_release(thread); }
    }
    
    //- jj: modules
    for(LNX_DMN_CudaModule *module = lnx_dmn_cuda_state->first_module, *next = 0; module != 0; module = next)
    {
      next = module->next;
      if(report_events) { lnx_dmn_cuda_module_report_unload_and_release(arena, events, module); }
      else              { lnx_dmn_cuda_module_release(module); }
    }
    
    //- jj: breakpoints; the agent & its devices' state die with the debuggee
    for(LNX_DMN_CudaBreakpoint *bp = lnx_dmn_cuda_state->first_bp, *next = 0; bp != 0; bp = next)
    {
      next = bp->next;
      DLLRemove(lnx_dmn_cuda_state->first_bp, lnx_dmn_cuda_state->last_bp, bp);
      SLLStackPush(lnx_dmn_cuda_state->free_bp, bp);
    }
    lnx_dmn_cuda_state->bp_count = 0;
    
    //- jj: session, & everything which was known through it
    lnx_dmn_cuda_agent_end();
    arena_clear(lnx_dmn_cuda_state->session_arena);
    lnx_dmn_cuda_state->devices_count = 0;
    MemoryZeroStruct(&lnx_dmn_cuda_state->image_events);
    MemoryZeroArray(lnx_dmn_cuda_state->devices);
    lnx_dmn_cuda_state->process             = 0;
    lnx_dmn_cuda_state->is_initialized      = 0;
    lnx_dmn_cuda_state->is_broken           = 0;
    lnx_dmn_cuda_state->devices_suspended   = 0;
    lnx_dmn_cuda_state->device_stop_pending = 0;
    lnx_dmn_cuda_state->mirror_is_stale     = 0;
    lnx_dmn_cuda_state->solo_is_running     = 0;
    lnx_dmn_cuda_state->solo_needs_step     = 0;
    lnx_dmn_cuda_state->focus_thread        = dmn_handle_zero();
    sigaction(SIGCHLD, &lnx_dmn_cuda_state->saved_sigchld, 0);
    MemoryZeroStruct(&lnx_dmn_cuda_state->request);
    lnx_dmn_cuda_stop_caches_reset();
  }
}

internal void
lnx_dmn_cuda_notify_process_kill(LNX_DMN_Process *process)
{
  if(lnx_dmn_cuda_state->process == process) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    //- jj: the debuggee is about to be killed -> let the agent shut down cleanly first
    if(lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken)
    {
      lnx_dmn_cudbg.finalize();
      lnx_dmn_cuda_state->is_broken = 1;
    }
  }
}

internal void
lnx_dmn_cuda_notify_process_detach(LNX_DMN_Process *process)
{
  if(lnx_dmn_cuda_state->process == process && lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken && !lnx_dmn_cuda_state->attach_is_pending) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    //- jj: take breakpoints out; devices run until no warp is left at one, then hold still
    // NOTE(jj): a warp which already got to a breakpoint reports it when it runs, taken out or not, & its device waits for an answer - forever, once the agent is gone
    for EachNode(bp, LNX_DMN_CudaBreakpoint, lnx_dmn_cuda_state->first_bp)
    {
      lnx_dmn_cudbg.removeBreakpoint(bp->handle);
    }
    for(B32 is_at_breakpoint = 1; is_at_breakpoint && !lnx_dmn_cuda_state->is_broken;)
    {
      lnx_dmn_cudbg.resumeAllDevices();
      lnx_dmn_cuda_state->devices_suspended = 0;
      lnx_dmn_cuda_suspend_devices();
      lnx_dmn_cuda_mirror_refresh();
      is_at_breakpoint = 0;
      for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
      {
        for EachIndex(warp_idx, lnx_dmn_cuda_state->devices[dev].warps_count)
        {
          LNX_DMN_CudaWarp *warp = &lnx_dmn_cuda_state->devices[dev].warps[warp_idx];
          is_at_breakpoint |= (warp->is_broken && warp->hit_bp_handle != CUDBG_BREAKPOINT_HANDLE_INVALID && warp->hit_bp_handle != CUDBG_BREAKPOINT_HANDLE_TRAP);
        }
      }
    }
    
    //- jj: request driver cleanup & let devices run before releasing the host threads
    lnx_dmn_cuda_agent_release(process);
    lnx_dmn_cudbg.resumeAllDevices();
    lnx_dmn_cuda_state->is_initialized = 0;
  }
}

internal void
lnx_dmn_cuda_notify_process_detached(LNX_DMN_Process *process, B32 detached)
{
  if(detached && process == lnx_dmn_cuda_state->process && !lnx_dmn_cuda_state->attach_is_pending) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    lnx_dmn_cuda_agent_end();
  }
}

//- jj: run control

internal void
lnx_dmn_cuda_sigchld(int signo)
{
  int saved_errno = errno;
  eventfd_write(lnx_dmn_cuda_state->child_event_fd, 1);
  errno = saved_errno;
}

internal void
lnx_dmn_cuda_wait(pid_t tid)
{
  sigset_t mask;
  pthread_sigmask(SIG_SETMASK, 0, &mask);
  sigdelset(&mask, SIGCHLD);
  for(;;)
  {
    U64 count = 0;
    eventfd_read(lnx_dmn_cuda_state->child_event_fd, &count);
    siginfo_t info = {0};
    if(LNX_RETRY_ON_EINTR(waitid(P_ALL, 0, &info, WSTOPPED|WEXITED|WNOHANG|WNOWAIT|__WALL|__WNOTHREAD)) < 0 || info.si_pid != 0) { break; }
    if(lnx_dmn_cuda_agent_wait(lnx_dmn_cuda_state->child_event_fd, &mask))
    {
      LNX_RETRY_ON_EINTR(ptrace(PTRACE_INTERRUPT, tid, 0, 0));
      break;
    }
  }
}

internal B32
lnx_dmn_cuda_prepare_run(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls)
{
  B32 run_handled = 0;
  if(lnx_dmn_cuda_state->process != 0) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    Temp scratch = scratch_begin(&arena, 1);
    B32 is_live = (lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken && !lnx_dmn_cuda_state->attach_is_pending);
    B32 is_single_stepping = !dmn_handle_match(ctrls->single_step_thread, dmn_handle_zero());
    LNX_DMN_CudaThread *step_thread = lnx_dmn_cuda_thread_from_handle(ctrls->single_step_thread);
    
    //- jj: remember which device thread the caller cares about most
    if(lnx_dmn_cuda_thread_from_handle(ctrls->priority_thread) != 0)
    {
      lnx_dmn_cuda_state->focus_thread = ctrls->priority_thread;
    }
    if(step_thread != 0)
    {
      lnx_dmn_cuda_state->focus_thread = ctrls->single_step_thread;
    }
    LNX_DMN_CudaThread *focus = lnx_dmn_cuda_thread_from_handle(lnx_dmn_cuda_state->focus_thread);
    if(focus != 0)
    {
      lnx_dmn_cuda_state->use_serial += 1;
      focus->use_serial = lnx_dmn_cuda_state->use_serial;
    }
    
    //- jj: make the breakpoints which are inserted on devices match the device traps of this run
    // NOTE(jj): they stay in across stops, for the agent to resume warps which sit on one; host single-steps & requests have no device traps, & leave them alone
    if(is_live && (!is_single_stepping || step_thread != 0) && lnx_dmn_cuda_state->request.kind == CUDA_InfoRequestKind_Null)
    {
      for EachNode(bp, LNX_DMN_CudaBreakpoint, lnx_dmn_cuda_state->first_bp)
      {
        bp->is_wanted = 0;
      }
      for EachNode(n, DMN_TrapChunkNode, ctrls->traps.first)
      {
        for EachIndex(n_idx, n->count)
        {
          DMN_Trap *trap = n->v+n_idx;
          if(trap->flags == 0 && lnx_dmn_cuda_trap_is_device(trap))
          {
            LNX_DMN_CudaModule *module = lnx_dmn_cuda_module_from_vaddr(trap->vaddr);
            
            // jj: trap -> breakpoint which is inserted already
            LNX_DMN_CudaBreakpoint *bp = 0;
            for EachNode(b, LNX_DMN_CudaBreakpoint, lnx_dmn_cuda_state->first_bp)
            {
              if(b->vaddr == trap->vaddr && b->dev == module->dev)
              {
                bp = b;
                break;
              }
            }
            
            // jj: none -> insert
            if(bp == 0)
            {
              CUDBGBreakpointHandle handle = CUDBG_BREAKPOINT_HANDLE_INVALID;
              CUDBGResult insert_result = lnx_dmn_cudbg.insertBreakpoint(module->dev, trap->vaddr, &handle);
              if(insert_result == CUDBG_SUCCESS)
              {
                bp = lnx_dmn_cuda_state->free_bp;
                if(bp != 0) { SLLStackPop(lnx_dmn_cuda_state->free_bp); }
                else        { bp = push_array_no_zero(lnx_dmn_cuda_state->arena, LNX_DMN_CudaBreakpoint, 1); }
                MemoryZeroStruct(bp);
                DLLPushBack(lnx_dmn_cuda_state->first_bp, lnx_dmn_cuda_state->last_bp, bp);
                lnx_dmn_cuda_state->bp_count += 1;
                bp->dev   = module->dev;
                bp->vaddr = trap->vaddr;
                bp->handle = handle;
              }
              else
              {
                log_infof("cuda: failed to insert device breakpoint at 0x%I64x (%s)\n", trap->vaddr, cudbgGetErrorString(insert_result));
              }
            }
            if(bp != 0)
            {
              bp->is_wanted = 1;
            }
          }
        }
      }
      for(LNX_DMN_CudaBreakpoint *bp = lnx_dmn_cuda_state->first_bp, *next = 0; bp != 0; bp = next)
      {
        next = bp->next;
        if(!bp->is_wanted)
        {
          lnx_dmn_cudbg.removeBreakpoint(bp->handle);
          DLLRemove(lnx_dmn_cuda_state->first_bp, lnx_dmn_cuda_state->last_bp, bp);
          SLLStackPush(lnx_dmn_cuda_state->free_bp, bp);
          lnx_dmn_cuda_state->bp_count -= 1;
        }
      }
    }
    
    //- jj: a request was left for this run (see `CUDA_InfoRequest`) -> carry it out; nothing gets resumed
    if(lnx_dmn_cuda_state->request.kind != CUDA_InfoRequestKind_Null)
    {
      CUDA_InfoRequest request = lnx_dmn_cuda_state->request;
      MemoryZeroStruct(&lnx_dmn_cuda_state->request);
      run_handled = 1;
      B32 found_lane = 0;
      U64 lane_id = 0;
      
      // jj: lane by logical coordinates: in the kernel which was asked for, or in any - the focused thread's first
      if(is_live && lnx_dmn_cuda_state->devices_suspended && (request.flags & CUDA_InfoRequestFlag_ByLogicalCoords))
      {
        LNX_DMN_CudaThreadKey key = {.grid_id = request.grid_id, .block_idx = request.block_idx, .thread_idx = request.thread_idx};
        if(!(request.flags & CUDA_InfoRequestFlag_AnyKernel))
        {
          for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
          {
            key.dev = dev;
            found_lane = (found_lane || lnx_dmn_cuda_lane_id_from_thread_key(&key, &lane_id));
          }
        }
        else
        {
          LNX_DMN_CudaInfo *info = lnx_dmn_cuda_info_from_mirror();
          if(focus != 0)
          {
            key.dev = focus->key.dev;
            key.grid_id = focus->key.grid_id;
            found_lane = lnx_dmn_cuda_lane_id_from_thread_key(&key, &lane_id);
          }
          for EachIndex(kernel_idx, info->header.kernel_count)
          {
            key.dev = info->kernels[kernel_idx].dev;
            key.grid_id = info->kernels[kernel_idx].grid_id;
            found_lane = (found_lane || lnx_dmn_cuda_lane_id_from_thread_key(&key, &lane_id));
          }
        }
      }
      
      // jj: lane by the address of its register block
      CUDA_SegAddr seg_addr = {0};
      if(is_live && lnx_dmn_cuda_state->devices_suspended && !(request.flags & CUDA_InfoRequestFlag_ByLogicalCoords) &&
         cuda_seg_addr_unpack(request.regs_vaddr, &seg_addr) && seg_addr.kind == CUDA_SegKind_Regs && lnx_dmn_cuda_warp_from_lane_id(seg_addr.slot) != 0)
      {
        found_lane = 1;
        lane_id = seg_addr.slot;
      }
      
      // jj: lane -> debugger thread, which becomes the focus
      LNX_DMN_CudaThread *thread = found_lane ? lnx_dmn_cuda_thread_pin(arena, events, lane_id) : 0;
      if(thread != 0)
      {
        lnx_dmn_cuda_state->focus_thread = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)thread);
      }
      
      // jj: report: the thread hitting the breakpoint which was asked for, or else a halt on it
      DMN_Trap *trap = (request.kind == CUDA_InfoRequestKind_ReportBreakpoint) ? lnx_dmn_cuda_trap_from_vaddr(ctrls, request.vaddr) : 0;
      DMN_Event *e = dmn_event_list_push(arena, events);
      e->kind    = DMN_EventKind_Halt;
      e->process = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
      if(thread != 0)
      {
        e->thread              = lnx_dmn_cuda_state->focus_thread;
        e->instruction_pointer = thread->pc;
      }
      if(thread != 0 && trap != 0)
      {
        e->kind                = DMN_EventKind_Breakpoint;
        e->instruction_pointer = request.vaddr;
        e->user_data           = trap->id;
      }
    }
    
    //- jj: single-stepping a device thread -> step its warp, synchronously; host & all other warps stay stopped
    else if(step_thread != 0)
    {
      run_handled = 1;
      B32 stepped = 0;
      if(is_live)
      {
        lnx_dmn_cuda_suspend_devices();
        stepped = lnx_dmn_cuda_single_step(arena, events, step_thread);
      }
      LNX_DMN_CudaThread *thread = lnx_dmn_cuda_thread_from_handle(ctrls->single_step_thread);
      if(!stepped)
      {
        DMN_Event *e = dmn_event_list_push(arena, events);
        e->kind       = DMN_EventKind_Error;
        e->error_kind = DMN_ErrorKind_UnexpectedFailure;
        e->process    = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
        e->thread     = ctrls->single_step_thread;
      }
      else if(thread != 0 && thread->exception != CUDBG_EXCEPTION_NONE)
      {
        lnx_dmn_cuda_push_event_exception(arena, events, ctrls->single_step_thread, thread->pc, thread->exception);
      }
      else if(thread == 0)
      {
        lnx_dmn_cuda_push_solo_arrival_events(arena, events, ctrls, ctrls->single_step_thread);
      }
      else
      {
        DMN_Event *e = dmn_event_list_push(arena, events);
        e->kind                = DMN_EventKind_SingleStep;
        e->process             = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
        e->thread              = ctrls->single_step_thread;
        e->instruction_pointer = thread->pc;
        e->address             = e->instruction_pointer;
      }
    }
    
    //- jj: single-stepping a thread which no longer exists -> report; a debuggee which was never resumed cannot be waited on
    else if(is_single_stepping && lnx_dmn_thread_from_handle(ctrls->single_step_thread) == 0)
    {
      run_handled = 1;
      DMN_Event *e = dmn_event_list_push(arena, events);
      e->kind       = DMN_EventKind_Error;
      e->error_kind = DMN_ErrorKind_InvalidHandle;
      e->thread     = ctrls->single_step_thread;
    }
    
    //- jj: otherwise -> devices run along with the host, unless the run is confined to host threads
    else if(is_live)
    {
      // jj: a host single-step, or a set of unfrozen host threads, leaves devices frozen
      B32 mentions_devices = 0;
      for EachIndex(idx, ctrls->run_entity_count)
      {
        B32 is_process = dmn_handle_match(ctrls->run_entities[idx], lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process));
        B32 is_device_thread = (lnx_dmn_cuda_thread_from_handle(ctrls->run_entities[idx]) != 0);
        mentions_devices = (mentions_devices || (ctrls->run_entities_are_processes ? is_process : is_device_thread));
      }
      B32 devices_run = !is_single_stepping;
      if(ctrls->run_entities_are_unfrozen)       { devices_run = (devices_run && mentions_devices); }
      else if(ctrls->run_entities_are_processes) { devices_run = (devices_run && !mentions_devices); }
      
      // jj: devices stopped for a reason which was held back (the host was reporting a stop of its own) -> that is this run's result; nothing gets resumed
      if(devices_run && lnx_dmn_cuda_state->device_stop_pending && lnx_dmn_cuda_state->devices_suspended)
      {
        lnx_dmn_cuda_state->device_stop_pending = 0;
        U64 events_count_before = events->count;
        lnx_dmn_cuda_push_stop_events(arena, events, ctrls);
        run_handled = (events->count != events_count_before);
      }
      
      // jj: ID-less trap in device code -> this run is a step of a device thread
      B32 is_device_step = 0;
      U64 step_vaddr = 0;
      for EachNode(n, DMN_TrapChunkNode, ctrls->traps.first)
      {
        for EachIndex(n_idx, n->count)
        {
          DMN_Trap *trap = n->v+n_idx;
          if(!is_device_step && trap->flags == 0 && trap->id == 0 && lnx_dmn_cuda_trap_is_device(trap))
          {
            is_device_step = 1;
            step_vaddr = trap->vaddr;
          }
        }
      }
      
      // jj: step of a device thread -> only the warp of the focused thread runs
      B32 warp_is_running = 0;
      if(!run_handled && devices_run && lnx_dmn_cuda_state->devices_suspended && is_device_step)
      {
        LNX_DMN_CudaThread *thread = lnx_dmn_cuda_thread_from_handle(lnx_dmn_cuda_state->focus_thread);
        B32 stepped = 0;
        if(thread != 0 && !lnx_dmn_cuda_state->solo_needs_step)
        {
          warp_is_running = lnx_dmn_cuda_resume_warp(thread, step_vaddr);
        }
        
        // jj: the warp got nowhere by being resumed (e.g. it is at a barrier which other warps have to arrive at) -> single step
        if(thread != 0 && !warp_is_running)
        {
          lnx_dmn_cuda_state->solo_needs_step = 0;
          stepped = lnx_dmn_cuda_single_step(arena, events, thread);
          thread = lnx_dmn_cuda_thread_from_handle(lnx_dmn_cuda_state->focus_thread);
        }
        if(stepped && thread != 0 && thread->exception != CUDBG_EXCEPTION_NONE)
        {
          lnx_dmn_cuda_push_event_exception(arena, events, lnx_dmn_cuda_state->focus_thread, thread->pc, thread->exception);
          run_handled = 1;
        }
        else if(stepped || thread == 0)
        {
          run_handled = lnx_dmn_cuda_push_solo_arrival_events(arena, events, ctrls, lnx_dmn_cuda_state->focus_thread);
        }
        if(stepped && !run_handled)
        {
          warp_is_running = lnx_dmn_cuda_resume_warp(thread, step_vaddr);
          lnx_dmn_cuda_state->solo_needs_step = !warp_is_running;
        }
      }
      
      // jj: nothing above accounts for this run -> all devices run
      if(!run_handled && !warp_is_running && devices_run)
      {
        // jj: a device which took an exception would drop it when resumed, & tell the debuggee that all went well -> the debuggee ends here
        B32 has_exception = 0;
        for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
        {
          for EachIndex(warp_idx, lnx_dmn_cuda_state->devices[dev].warps_count)
          {
            LNX_DMN_CudaWarp *warp = &lnx_dmn_cuda_state->devices[dev].warps[warp_idx];
            has_exception = (has_exception || (warp->valid_lanes != 0 && warp->exception != CUDBG_EXCEPTION_NONE));
          }
        }
        if(lnx_dmn_cuda_state->devices_suspended && has_exception)
        {
          lnx_dmn_cudbg.finalize();
          lnx_dmn_cuda_state->is_broken = 1;
          kill(lnx_dmn_cuda_state->process->pid, SIGKILL);
        }
        if(lnx_dmn_cuda_state->devices_suspended)
        {
          lnx_dmn_cuda_state->devices_suspended = (lnx_dmn_cudbg.resumeAllDevices() != CUDBG_SUCCESS);
        }
        if(!lnx_dmn_cuda_state->devices_suspended)
        {
          lnx_dmn_cuda_state->devices_ran_since_scan = 1;
          lnx_dmn_cuda_state->mirror_is_stale = 1;
        }
      }
    }
    scratch_end(scratch);
  }
  return run_handled;
}

internal void
lnx_dmn_cuda_handle_stop(Arena *arena, DMN_EventList *events, DMN_RunCtrls *ctrls, B32 host_halted)
{
  if(lnx_dmn_cuda_state->process != 0 && !lnx_dmn_cuda_state->is_broken) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    Temp scratch = scratch_begin(&arena, 1);
    
    //- jj: connect to the agent as soon as it can be reached
    lnx_dmn_cuda_agent_poll();
    if(!lnx_dmn_cuda_state->is_initialized && lnx_dmn_cuda_state->is_connected)
    {
      CUDBGResult init_result = lnx_dmn_cudbg.initialize();
      lnx_dmn_cuda_state->is_initialized = (init_result == CUDBG_SUCCESS);
      if(!lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken)
      {
        lnx_dmn_cuda_state->is_broken = 1;
        log_user_errorf("The CUDA debug agent refused the session (%s); GPU code cannot be debugged.", cudbgGetErrorString(init_result));
      }
      
      // jj: gather device shapes
      U32 devices_count = 0;
      if(lnx_dmn_cuda_state->is_initialized)
      {
        lnx_dmn_cudbg.getNumDevices(&devices_count);
      }
      if(devices_count > ArrayCount(lnx_dmn_cuda_state->devices))
      {
        log_user_errorf("%u GPUs found; only the first %u can be debugged.", devices_count, (U32)ArrayCount(lnx_dmn_cuda_state->devices));
      }
      lnx_dmn_cuda_state->devices_count = Min(devices_count, ArrayCount(lnx_dmn_cuda_state->devices));
      for(U32 dev = 0; dev < lnx_dmn_cuda_state->devices_count; dev += 1)
      {
        LNX_DMN_CudaDevice *device = &lnx_dmn_cuda_state->devices[dev];
        lnx_dmn_cudbg.getNumSMs(dev, &device->sm_count);
        lnx_dmn_cudbg.getNumWarps(dev, &device->warps_per_sm);
        lnx_dmn_cudbg.getNumLanes(dev, &device->lanes_per_warp);
        lnx_dmn_cudbg.getNumRegisters(dev, &device->reg_count);
        lnx_dmn_cudbg.getNumPredicates(dev, &device->pred_count);
        device->sm_count       = Min(device->sm_count, CUDBG_MAX_SMS);
        device->warps_per_sm   = Min(device->warps_per_sm, CUDBG_MAX_WARPS);
        device->lanes_per_warp = Min(device->lanes_per_warp, CUDBG_MAX_LANES);
        device->reg_count      = Min(device->reg_count, CUDA_REG_COUNT);
        device->pred_count     = Min(device->pred_count, CUDA_PRED_COUNT);
        device->warps_count = (U64)device->sm_count*device->warps_per_sm;
        device->warps = push_array(lnx_dmn_cuda_state->session_arena, LNX_DMN_CudaWarp, device->warps_count);
        
        // jj: batched device state is how the mirror is kept; a driver which cannot provide it cannot be debugged
        CUDBGResult sizes_result = lnx_dmn_cudbg.getDeviceInfoSizes(dev, &device->info_sizes);
        B32 has_batched_state = (sizes_result == CUDBG_SUCCESS && device->info_sizes.requiredBufferSize != 0 &&
                                 device->info_sizes.deviceInfoSize >= sizeof(CUDBGDeviceInfo) && device->info_sizes.smInfoSize >= sizeof(CUDBGSMInfo) &&
                                 device->info_sizes.warpInfoSize >= sizeof(CUDBGWarpInfo) && device->info_sizes.laneInfoSize >= sizeof(CUDBGLaneInfo));
        if(!has_batched_state && !lnx_dmn_cuda_state->is_broken)
        {
          lnx_dmn_cuda_state->is_broken = 1;
          log_user_errorf("The CUDA driver cannot report batched device state; GPU code cannot be debugged.");
        }
      }
    }
    
    //- jj: drain the agent's event queues
    // NOTE(jj): a synchronous event blocks a host thread of the debuggee until acknowledged; that thread is stopped right now -> acknowledge immediately
    B32 devices_suspended_themselves = 0;
    if(lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken)
    {
      CUDBGEventQueueType queues[] = {CUDBG_EVENT_QUEUE_TYPE_ASYNC, CUDBG_EVENT_QUEUE_TYPE_SYNC};
      for EachElement(queue_idx, queues)
      {
        for(B32 done = 0; !done;)
        {
          Temp temp = temp_begin(scratch.arena);
          CUDBGEvent event = {0};
          lnx_dmn_cudbg.getNextEvent(queues[queue_idx], &event);
          done = (event.kind == CUDBG_EVENT_INVALID);
          
          //- jj: functions of an image were loaded lazily -> the image is loaded again, as one more module, which has them
          // NOTE(jj): an image's code sections only have the addresses of the functions which were loaded last.
          if(event.kind == CUDBG_EVENT_ELF_IMAGE_LOADED)
          {
            str8_list_push_front(lnx_dmn_cuda_state->session_arena, &lnx_dmn_cuda_state->image_events, str8_copy(lnx_dmn_cuda_state->session_arena, str8_struct(&event)));
          }
          if(event.kind == CUDBG_EVENT_FUNCTIONS_LOADED)
          {
            for EachNode(n, String8Node, lnx_dmn_cuda_state->image_events.first)
            {
              CUDBGEvent *loaded = (CUDBGEvent *)n->string.str;
              if(loaded->cases.elfImageLoaded.dev == event.cases.functionsLoaded.dev && loaded->cases.elfImageLoaded.handle == event.cases.functionsLoaded.elfImageHandle)
              {
                event = *loaded;
                break;
              }
            }
          }
          switch(event.kind)
          {
            default:{}break;
            
            //- jj: device code was loaded -> surface its image as a module; images of the driver's own kernels are not
            case CUDBG_EVENT_ELF_IMAGE_LOADED:
            if(!(event.cases.elfImageLoaded.properties & CUDBG_ELF_IMAGE_PROPERTIES_SYSTEM) && sizeof(ELF_Hdr64) <= event.cases.elfImageLoaded.size && event.cases.elfImageLoaded.size < GB(1))
            {
              // jj: fetch the image, with its code & debug info relocated to device addresses
              String8 image = str8(push_array_no_zero(temp.arena, U8, event.cases.elfImageLoaded.size), event.cases.elfImageLoaded.size);
              CUDBGResult image_result = lnx_dmn_cudbg.getElfImageByHandle(event.cases.elfImageLoaded.dev, event.cases.elfImageLoaded.handle, CUDBG_ELF_IMAGE_TYPE_RELOCATED, image.str, image.size);
              if(image_result != CUDBG_SUCCESS) { break; }
              ELF_Bin bin = elf_bin_from_data(temp.arena, image);
              if(bin.hdr.e_machine != ELF_MachineKind_CUDA) { break; }
              
              // jj: find the image's code sections
              ELF_Shdr64 **code_shdrs = push_array_no_zero(temp.arena, ELF_Shdr64 *, bin.shdrs.count);
              U64 code_shdrs_count = 0;
              for EachIndex(shdr_idx, bin.shdrs.count)
              {
                ELF_Shdr64 *shdr = &bin.shdrs.v[shdr_idx];
                if(shdr->sh_type == ELF_ShType_ProgBits && (shdr->sh_flags & ELF_Shf_ExecInstr) && shdr->sh_addr != 0 && shdr->sh_size != 0)
                {
                  code_shdrs[code_shdrs_count] = shdr;
                  code_shdrs_count += 1;
                }
              }
              
              if(code_shdrs_count == 0) { break; }

              // Symbols, the executable name and PTX are shared by all stretches of this image.
              LNX_DMN_CudaSymbolArray image_symbols = lnx_dmn_cuda_symbols_from_elf_bin(temp.arena, image, &bin, ELF_ShType_Symtab);
              String8 stem = str8_copy(temp.arena, str8_skip_last_slash(full_path_from_path(temp.arena, str8f(temp.arena, "/proc/%d/exe", lnx_dmn_cuda_state->process->pid))));
              for EachIndex(idx, stem.size)
              {
                if(!char_is_alpha(stem.str[idx]) && !char_is_digit(stem.str[idx], 10) && stem.str[idx] != '_')
                {
                  stem.str[idx] = '_';
                }
              }
              B32 ptx_processed = 0;

              // jj: each stretch of addresses which has code of the image -> one module
              // NOTE(jj): a device has several places for code, far apart, & a large image is spread over them; a stretch's image is a copy in which no other code has an address
              U64 stretch_size_max = MB(256);
              for(Rng1U64 vaddr_range = {0};;)
              {
                // jj: the stretch begins at the lowest code past the last one
                U64 stretch_min = max_U64;
                for EachIndex(idx, code_shdrs_count)
                {
                  if(vaddr_range.max <= code_shdrs[idx]->sh_addr)
                  {
                    stretch_min = Min(stretch_min, code_shdrs[idx]->sh_addr);
                  }
                }
                if(stretch_min == max_U64)
                {
                  break;
                }
                
                // jj: keep a flat copy of the stretch's code; take the addresses of all other code out of the module's image
                // NOTE(jj): code reads are answered from the copy; a device only answers while suspended, & refuses reads which touch the gaps between functions
                Temp stretch_temp = temp_begin(temp.arena);
                Arena *module_arena = arena_alloc();
                String8 module_image = image;
                vaddr_range = r1u64(stretch_min, stretch_min);
                for EachIndex(idx, code_shdrs_count)
                {
                  B32 is_in_stretch = (stretch_min <= code_shdrs[idx]->sh_addr && code_shdrs[idx]->sh_addr - stretch_min < stretch_size_max);
                  vaddr_range.max = Max(vaddr_range.max, is_in_stretch ? code_shdrs[idx]->sh_addr + code_shdrs[idx]->sh_size : 0);
                  if(!is_in_stretch)
                  {
                    if(module_image.str == image.str)
                    {
                      module_image = str8_copy(temp.arena, image);
                    }
                    ((ELF_Shdr64 *)(module_image.str + bin.hdr.e_shoff))[code_shdrs[idx] - bin.shdrs.v].sh_addr = 0;
                  }
                }
                U8 *code = push_array(module_arena, U8, dim_1u64(vaddr_range));
                for EachIndex(idx, code_shdrs_count)
                {
                  if(contains_1u64(vaddr_range, code_shdrs[idx]->sh_addr))
                  {
                    String8 section_data = str8_substr(image, r1u64(code_shdrs[idx]->sh_offset, code_shdrs[idx]->sh_offset + code_shdrs[idx]->sh_size));
                    MemoryCopy(code + (code_shdrs[idx]->sh_addr - vaddr_range.min), section_data.str, section_data.size);
                  }
                }
                
                // jj: gather the image's function symbols
                LNX_DMN_CudaSymbolArray symbols = {push_array_no_zero(module_arena, LNX_DMN_CudaSymbol, image_symbols.count)};
                for EachIndex(idx, image_symbols.count)
                {
                  if(image_symbols.v[idx].type == ELF_SymType_Func && contains_1u64(vaddr_range, image_symbols.v[idx].vaddr_range.min))
                  {
                    symbols.v[symbols.count] = image_symbols.v[idx];
                    symbols.v[symbols.count].name = str8_copy(module_arena, image_symbols.v[idx].name);
                    symbols.count += 1;
                  }
                }
                
                // jj: store the module's image where the debug info layer can find it, named after the program & its own contents
                String8 path = str8f(module_arena, "%S/%S.%016I64x.%u.cuda.elf", lnx_dmn_cuda_state->cache_folder, stem, u64_hash_from_str8(module_image), get_process_info()->pid);
                B32 good = (properties_from_file_path(path).size == module_image.size || write_data_to_file_path(path, module_image));
                
                // jj: image has ptx -> store it too, as text: its lines end in NULs
                if(good && !ptx_processed) for EachIndex(shdr_idx, bin.shdrs.count)
                {
                  ELF_Shdr64 *shdr = &bin.shdrs.v[shdr_idx];
                  if(cuda_section_name_is_ptx(elf_name_from_shdr64(image, &bin, shdr)))
                  {
                    String8 ptx = str8_substr(image, r1u64(shdr->sh_offset, shdr->sh_offset + shdr->sh_size));
                    String8 ptx_path = cuda_ptx_path_from_image_path(temp.arena, path, ptx);
                    if(properties_from_file_path(ptx_path).size == ptx.size) { continue; }
                    ptx = str8_copy(temp.arena, ptx);
                    for EachIndex(idx, ptx.size)
                    {
                      if(ptx.str[idx] == 0) { ptx.str[idx] = '\n'; }
                    }
                    write_data_to_file_path(ptx_path, ptx);
                  }
                }
                
                ptx_processed |= good;

                // jj: good -> allocate module, report
                if(good)
                {
                  LNX_DMN_CudaModule *module = &lnx_dmn_entity_alloc(LNX_DMN_EntityKind_CudaModule)->cuda_module;
                  DLLPushBack(lnx_dmn_cuda_state->first_module, lnx_dmn_cuda_state->last_module, module);
                  module->arena       = module_arena;
                  module->dev         = event.cases.elfImageLoaded.dev;
                  module->elf_handle  = event.cases.elfImageLoaded.handle;
                  module->vaddr_range = vaddr_range;
                  module->path        = path;
                  module->symbols     = symbols;
                  module->code        = code;
                  DMN_ModuleInfo *module_info = push_array(arena, DMN_ModuleInfo, 1);
                  module_info->arch            = Arch_cuda;
                  module_info->vsize           = dim_1u64(vaddr_range);
                  module_info->module_path     = str8_copy(arena, path);
                  module_info->debug_info_path = module_info->module_path;
                  DMN_Event *e = dmn_event_list_push(arena, events);
                  e->kind        = DMN_EventKind_LoadModule;
                  e->process     = lnx_dmn_handle_from_process(lnx_dmn_cuda_state->process);
                  e->thread      = lnx_dmn_handle_from_thread(lnx_dmn_cuda_state->process->first_thread);
                  e->module      = lnx_dmn_handle_from_entity((LNX_DMN_Entity *)module);
                  e->arch        = Arch_cuda;
                  e->address     = vaddr_range.min;
                  e->size        = dim_1u64(vaddr_range);
                  e->string      = module_info->module_path;
                  e->module_info = module_info;
                }
                else
                {
                  arena_release(module_arena);
                }
                temp_end(stretch_temp);
              }
            }break;
            
            //- jj: device code was unloaded -> so is its module
            case CUDBG_EVENT_ELF_IMAGE_UNLOADED:
            {
              for(LNX_DMN_CudaModule *module = lnx_dmn_cuda_state->first_module, *next = 0; module != 0; module = next)
              {
                next = module->next;
                if(module->dev == event.cases.elfImageUnloaded.dev && module->elf_handle == event.cases.elfImageUnloaded.handle)
                {
                  lnx_dmn_cuda_module_report_unload_and_release(arena, events, module);
                }
              }
            }break;
            
            //- jj: devices stopped by themselves
            case CUDBG_EVENT_ALL_DEVICES_SUSPENDED:
            case CUDBG_EVENT_SINGLE_STEP_COMPLETE:
            {
              devices_suspended_themselves = 1;
              lnx_dmn_cuda_state->devices_suspended = 1;
            }break;
            case CUDBG_EVENT_INTERNAL_ERROR:
            {
              log_infof("cuda: the CUDA debug agent reported an internal error (%s)\n", cudbgGetErrorString(event.cases.internalError.errorType));
            }break;
            
            //- jj: attach is complete -> devices can be debugged; freeze them, for this run's breakpoints to go in
            // NOTE(jj): until then devices run on, even when they say that they are suspended, & a breakpoint inserted into a running device is hit seconds later, or never
            case CUDBG_EVENT_ATTACH_COMPLETE:
            {
              lnx_dmn_cuda_state->attach_is_pending = 0;
              lnx_dmn_cuda_suspend_devices();
            }break;
          }
          temp_end(temp);
        }
      }
      lnx_dmn_cudbg.acknowledgeSyncEvents();
    }
    
    //- jj: this stop is going to be seen by the caller, or the devices have something to say -> freeze the devices
    B32 devices_must_freeze = (lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken && !lnx_dmn_cuda_state->attach_is_pending && (host_halted || events->count != 0 || devices_suspended_themselves));
    if(devices_must_freeze)
    {
      lnx_dmn_cuda_suspend_devices();
    }
    
    //- jj: frozen -> bring the mirror & device threads up to date, report why devices stopped
    if(devices_must_freeze && lnx_dmn_cuda_state->devices_suspended)
    {
      // jj: host reports a stop of its own in this batch -> devices' reasons are held back until devices would next be resumed;
      // callers stop at the first stopping event of a batch, & device threads which sit on a breakpoint do not hit it again
      B32 host_is_stopping = (host_halted || lnx_dmn_cuda_event_list_has_stop(events));
      if(lnx_dmn_cuda_state->mirror_is_stale)
      {
        lnx_dmn_cuda_state->mirror_is_stale = 0;
        lnx_dmn_cuda_mirror_refresh();
        lnx_dmn_cuda_threads_revalidate(arena, events);
      }
      if(lnx_dmn_cuda_state->devices_ran_since_scan && host_is_stopping)
      {
        lnx_dmn_cuda_state->device_stop_pending = (lnx_dmn_cuda_stops_from_ctrls(scratch.arena, ctrls).count != 0);
      }
      if(lnx_dmn_cuda_state->devices_ran_since_scan && !host_is_stopping)
      {
        lnx_dmn_cuda_state->device_stop_pending = 0;
        lnx_dmn_cuda_push_stop_events(arena, events, ctrls);
        
        // jj: one warp was running, to step a thread, and nothing above explains why it stopped -> it arrived (or is gone), or the next run moves it along
        if(lnx_dmn_cuda_state->solo_is_running && !lnx_dmn_cuda_event_list_has_stop(events) && !lnx_dmn_cuda_push_solo_arrival_events(arena, events, ctrls, lnx_dmn_cuda_state->solo_thread))
        {
          lnx_dmn_cuda_state->solo_needs_step = 1;
        }
      }
      lnx_dmn_cuda_state->devices_ran_since_scan = 0;
      lnx_dmn_cuda_state->solo_is_running = 0;
    }
    scratch_end(scratch);
  }
}

//- jj: introspection

internal B32
lnx_dmn_cuda_thread_read_reg_block(DMN_Handle thread_handle, void *reg_block)
{
  B32 result = 0;
  MutexScope(lnx_dmn_cuda_state->mutex)
  {
    LNX_DMN_CudaThread *thread = lnx_dmn_cuda_thread_from_handle(thread_handle);
    if(thread != 0)
    {
      MemoryCopy(reg_block, lnx_dmn_cuda_regs_from_lane_id(thread->lane_id, LNX_DMN_CudaRegSection_All), sizeof(CUDA_RegBlock));
      result = 1;
    }
  }
  return result;
}

internal B32
lnx_dmn_cuda_thread_write_reg_block(DMN_Handle thread_handle, void *reg_block)
{
  B32 result = 0;
  MutexScope(lnx_dmn_cuda_state->mutex)
  {
    LNX_DMN_CudaThread *thread = lnx_dmn_cuda_thread_from_handle(thread_handle);
    if(thread != 0)
    {
      result = lnx_dmn_cuda_write_regs(thread->lane_id, (CUDA_RegBlock *)reg_block);
    }
  }
  return result;
}

internal B32
lnx_dmn_cuda_vaddr_is_device_only(LNX_DMN_Process *process, U64 vaddr)
{
  CUDA_SegAddr seg_addr = {0};
  B32 result = (lnx_dmn_cuda_state->process == process && (cuda_seg_addr_unpack(vaddr, &seg_addr) || lnx_dmn_cuda_module_from_vaddr_range(r1u64(vaddr, vaddr + KB(4))) != 0));
  return result;
}

internal B32
lnx_dmn_cuda_process_read(LNX_DMN_Process *process, Rng1U64 range, void *dst, U64 *size_out)
{
  U64 size = dim_1u64(range);
  if(lnx_dmn_cuda_state->process == process && size != 0 && size <= max_U32) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    B32 is_live = (lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken);
    CUDA_SegAddr seg_addr = {0};
    B32 is_seg_addr = cuda_seg_addr_unpack(range.min, &seg_addr);
    LNX_DMN_CudaModule *module = is_seg_addr ? 0 : lnx_dmn_cuda_module_from_vaddr_range(range);
    
    //- jj: synthetic address -> a memory segment of a lane, its register block, or a device state table
    if(is_seg_addr)
    {
      B32 has_lane = (seg_addr.kind != CUDA_SegKind_Info && is_live && lnx_dmn_cuda_warp_from_lane_id(seg_addr.slot) != 0);
      B32 has_lane_memory = (has_lane && lnx_dmn_cuda_state->devices_suspended);
      U64 seg_size = Min(size, (CUDA_SEG_ADDR_OFF_MASK + 1) - seg_addr.off);
      Rng1U64 stretch = {0};
      String8 blob = {0};
      B32 has_blob = 0;
      LNX_DMN_CudaInfo *thread_table = 0;
      switch(seg_addr.kind)
      {
        default:{}break;
        
        //- jj: parameters are sparse -> any successful read makes the whole range count as read
        case CUDA_SegKind_Param:
        if(has_lane_memory && lnx_dmn_cuda_read_param_memory(seg_addr.slot, seg_addr.off, dst, seg_size) != 0)
        {
          *size_out = seg_size;
        }break;
        
        //- jj: a block's shared memory is one stretch which begins at zero; the device says how long it is
        case CUDA_SegKind_Shared:
        if(has_lane_memory)
        {
          stretch = r1u64(0, lnx_dmn_cuda_resources_from_lane_id(seg_addr.slot)->sharedMemSize);
        }break;
        
        //- jj: a thread's local memory is its stack: one stretch, which ends at the top of the segment; its start is bisected for (once per lane per stop) -> any read is one request
        case CUDA_SegKind_Local:
        if(has_lane_memory)
        {
          LNX_DMN_CudaLocalFloor *floor = 0;
          U64 slot_idx = seg_addr.slot%ArrayCount(lnx_dmn_cuda_state->local_floor_slots);
          for EachNode(n, LNX_DMN_CudaLocalFloor, lnx_dmn_cuda_state->local_floor_slots[slot_idx])
          {
            if(n->lane_id == seg_addr.slot)
            {
              floor = n;
              break;
            }
          }
          if(floor == 0)
          {
            U32 probe = 0;
            floor = push_array(lnx_dmn_cuda_state->stop_arena, LNX_DMN_CudaLocalFloor, 1);
            SLLStackPush(lnx_dmn_cuda_state->local_floor_slots[slot_idx], floor);
            floor->lane_id = seg_addr.slot;
            floor->floor = CUDA_SEG_ADDR_OFF_MASK + 1;
            if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Local, seg_addr.slot, 0, &probe, sizeof(probe)) == CUDBG_SUCCESS)
            {
              floor->floor = 0;
            }
            else if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Local, seg_addr.slot, floor->floor - sizeof(probe), &probe, sizeof(probe)) == CUDBG_SUCCESS)
            {
              U64 unreadable = 0;
              for(floor->floor -= sizeof(probe); floor->floor - unreadable > sizeof(probe);)
              {
                U64 mid = AlignDownPow2(unreadable + (floor->floor - unreadable)/2, sizeof(probe));
                if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Local, seg_addr.slot, mid, &probe, sizeof(probe)) == CUDBG_SUCCESS) { floor->floor = mid; }
                else                                                                                                      { unreadable = mid; }
              }
            }
          }
          stretch = r1u64(floor->floor, CUDA_SEG_ADDR_OFF_MASK + 1);
        }break;
        
        //- jj: the register block of a lane; only the sections which the range touches are fetched from the device
        case CUDA_SegKind_Regs:
        if(has_lane)
        {
          struct
          {
            U64 off;
            U64 size;
            LNX_DMN_CudaRegSections section;
          }
          section_table[] =
          {
            {OffsetOf(CUDA_RegBlock, r),          sizeof(Member(CUDA_RegBlock, r)),          LNX_DMN_CudaRegSection_R},
            {OffsetOf(CUDA_RegBlock, p),          sizeof(Member(CUDA_RegBlock, p)),          LNX_DMN_CudaRegSection_P},
            {OffsetOf(CUDA_RegBlock, cc),         sizeof(Member(CUDA_RegBlock, cc)),         LNX_DMN_CudaRegSection_CC},
            {OffsetOf(CUDA_RegBlock, sp),         sizeof(Member(CUDA_RegBlock, sp)),         LNX_DMN_CudaRegSection_RA},
            {OffsetOf(CUDA_RegBlock, call_depth), sizeof(Member(CUDA_RegBlock, call_depth)), LNX_DMN_CudaRegSection_RA},
            {OffsetOf(CUDA_RegBlock, ra),         sizeof(Member(CUDA_RegBlock, ra)),         LNX_DMN_CudaRegSection_RA},
          };
          LNX_DMN_CudaRegSections sections = LNX_DMN_CudaRegSection_Shallow;
          for EachElement(idx, section_table)
          {
            if(seg_addr.off < section_table[idx].off + section_table[idx].size && section_table[idx].off < seg_addr.off + size)
            {
              sections |= section_table[idx].section;
            }
          }
          blob = str8_struct(lnx_dmn_cuda_regs_from_lane_id(seg_addr.slot, sections));
          has_blob = 1;
        }break;
        
        //- jj: device state tables
        case CUDA_SegKind_Info:
        {
          LNX_DMN_CudaInfo *info = lnx_dmn_cuda_info_from_mirror();
          has_blob = (seg_addr.slot < CUDA_InfoTable_Request);
          switch(seg_addr.slot)
          {
            default:{}break;
            case CUDA_InfoTable_Header:  {blob = str8_struct(&info->header);}break;
            case CUDA_InfoTable_Kernels: {blob = str8_array(info->kernels, info->header.kernel_count);}break;
            case CUDA_InfoTable_Groups:  {blob = str8_array(info->groups, info->header.group_count);}break;
            case CUDA_InfoTable_Threads: {thread_table = info; blob.size = sizeof(CUDA_InfoThread)*info->header.thread_count;}break;
            case CUDA_InfoTable_Warps:   {blob = str8_array(info->warps, info->header.warp_count);}break;
          }
        }break;
      }
      
      //- jj: stretch of device memory -> the readable part of the range is read in one go; the rest counts as read, as zeroes
      if(dim_1u64(stretch) != 0)
      {
        Rng1U64 read_range = intersect_1u64(stretch, r1u64(seg_addr.off, seg_addr.off + seg_size));
        B32 read_range_is_empty = (read_range.min >= read_range.max);
        MemoryZero(dst, seg_size);
        if(read_range_is_empty || lnx_dmn_cuda_read_memory(seg_addr.kind, seg_addr.slot, read_range.min, (U8 *)dst + (read_range.min - seg_addr.off), dim_1u64(read_range)) == CUDBG_SUCCESS)
        {
          *size_out = seg_size;
        }
      }
      
      //- jj: register block or table -> copy; reads past its end succeed, with zeroes, up to the end of its last page (readers read whole pages)
      if(has_blob && seg_addr.off < AlignPow2(Max(blob.size, 1), KB(4)))
      {
        U64 available = blob.size - Min(seg_addr.off, blob.size);
        U64 copy_size = Min(size, available);
        *size_out = Min(size, AlignPow2(Max(blob.size, 1), KB(4)) - seg_addr.off);
        if(thread_table != 0)
        {
          lnx_dmn_cuda_info_read_threads(thread_table, seg_addr.off, dst, copy_size);
        }
        else if(copy_size != 0)
        {
          MemoryCopy(dst, blob.str + seg_addr.off, copy_size);
        }
        MemoryZero((U8 *)dst + copy_size, *size_out - copy_size);
      }
    }
    
    //- jj: device code -> from the copy of the image; a read which begins shortly before it (as whole-page reads do) has zeroes there
    else if(module != 0)
    {
      Rng1U64 code_range = intersect_1u64(range, module->vaddr_range);
      *size_out = code_range.max - range.min;
      MemoryZero(dst, *size_out);
      MemoryCopy((U8 *)dst + (code_range.min - range.min), module->code + (code_range.min - module->vaddr_range.min), dim_1u64(code_range));
    }
    
    //- jj: device memory in the unified address space -> the readable prefix
    else if(is_live && lnx_dmn_cuda_state->devices_suspended && range.min < (1ull << 48))
    {
      if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Null, 0, range.min, dst, size) == CUDBG_SUCCESS)
      {
        *size_out = size;
      }
      
      // jj: failed as a whole -> page by page, up to the first one which cannot be read
      else if(size > KB(4))
      {
        for(U64 piece_size = 0; *size_out < size; *size_out += piece_size)
        {
          piece_size = Min(size - *size_out, AlignPow2(range.min + *size_out + 1, KB(4)) - (range.min + *size_out));
          if(lnx_dmn_cuda_read_memory(CUDA_SegKind_Null, 0, range.min + *size_out, (U8 *)dst + *size_out, piece_size) != CUDBG_SUCCESS) { break; }
        }
      }
    }
  }
  
  //- jj: device memory is asked for first, and the host only for what the device has no say in
  // NOTE(jj): the CUDA driver reserves the host address ranges which mirror device memory -> the host "successfully" reads meaningless bytes there
  B32 result = (*size_out != 0 || lnx_dmn_cuda_vaddr_is_device_only(process, range.min));
  return result;
}

internal B32
lnx_dmn_cuda_process_write(LNX_DMN_Process *process, Rng1U64 range, void *src, B32 *good_out)
{
  U64 size = dim_1u64(range);
  B32 is_device_memory = 0;
  if(lnx_dmn_cuda_state->process == process && size != 0 && size <= max_U32) MutexScope(lnx_dmn_cuda_state->mutex)
  {
    B32 is_live = (lnx_dmn_cuda_state->is_initialized && !lnx_dmn_cuda_state->is_broken && lnx_dmn_cuda_state->devices_suspended);
    CUDA_SegAddr seg_addr = {0};
    B32 is_seg_addr = cuda_seg_addr_unpack(range.min, &seg_addr);
    B32 has_lane = (is_seg_addr && seg_addr.kind != CUDA_SegKind_Info && is_live && lnx_dmn_cuda_warp_from_lane_id(seg_addr.slot) != 0);
    U8 probe = 0;

    //- jj: a request, which the next run carries out
    if(is_seg_addr && seg_addr.kind == CUDA_SegKind_Info)
    {
      CUDA_InfoRequest request = {0};
      if(seg_addr.slot == CUDA_InfoTable_Request && seg_addr.off == 0 && size >= sizeof(request))
      {
        MemoryCopyStruct(&request, (CUDA_InfoRequest *)src);
      }
      if(request.magic == CUDA_INFO_MAGIC && request.kind < CUDA_InfoRequestKind_COUNT)
      {
        lnx_dmn_cuda_state->request = request;
        *good_out = 1;
      }
    }
    
    //- jj: the register block of a lane -> patch a copy, write the registers which that changes
    else if(is_seg_addr && seg_addr.kind == CUDA_SegKind_Regs)
    {
      if(has_lane && seg_addr.off + size <= sizeof(CUDA_RegBlock))
      {
        CUDA_RegBlock regs = *lnx_dmn_cuda_regs_from_lane_id(seg_addr.slot, LNX_DMN_CudaRegSection_All);
        MemoryCopy((U8 *)&regs + seg_addr.off, src, size);
        *good_out = lnx_dmn_cuda_write_regs(seg_addr.slot, &regs);
      }
    }
    
    //- jj: a memory segment of a lane, or memory which a device demonstrably owns -> through the device; all else must reach the host (e.g. traps written into host code)
    else if(has_lane || (!is_seg_addr && is_live && lnx_dmn_cuda_module_from_vaddr(range.min) == 0 && range.min < (1ull << 48) &&
                         lnx_dmn_cuda_read_memory(CUDA_SegKind_Null, 0, range.min, &probe, sizeof(probe)) == CUDBG_SUCCESS))
    {
      CUDA_LaneCoords lane = cuda_lane_coords_from_id(seg_addr.slot);
      U64 off = is_seg_addr ? seg_addr.off : range.min;
      CUDBGResult write_result = CUDBG_ERROR_INVALID_ARGS;
      switch(seg_addr.kind)
      {
        default:{}break;
        case CUDA_SegKind_Null:   {write_result = lnx_dmn_cudbg.writeGlobalMemory(off, src, (U32)size);}break;
        case CUDA_SegKind_Param:  {write_result = lnx_dmn_cudbg.writeParamMemory(lane.dev, lane.sm, lane.wp, off, src, (U32)size);}break;
        case CUDA_SegKind_Local:  {write_result = lnx_dmn_cudbg.writeLocalMemory(lane.dev, lane.sm, lane.wp, lane.ln, off, src, (U32)size);}break;
        case CUDA_SegKind_Shared: {write_result = lnx_dmn_cudbg.writeSharedMemory(lane.dev, lane.sm, lane.wp, off, src, (U32)size);}break;
      }
      *good_out = (write_result == CUDBG_SUCCESS);
      is_device_memory = 1;
    }
  }
  B32 result = (*good_out || is_device_memory || lnx_dmn_cuda_vaddr_is_device_only(process, range.min));
  return result;
}
