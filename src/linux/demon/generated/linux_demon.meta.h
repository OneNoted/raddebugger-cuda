// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

//- GENERATED CODE

#ifndef LINUX_DEMON_META_H
#define LINUX_DEMON_META_H

typedef enum LNX_DMN_ProbeKind
{
LNX_DMN_ProbeKind_Null,
LNX_DMN_ProbeKind_InitStart,
LNX_DMN_ProbeKind_InitComplete,
LNX_DMN_ProbeKind_RelocStart,
LNX_DMN_ProbeKind_RelocComplete,
LNX_DMN_ProbeKind_MapStart,
LNX_DMN_ProbeKind_MapComplete,
LNX_DMN_ProbeKind_UnmapStart,
LNX_DMN_ProbeKind_UnmapComplete,
LNX_DMN_ProbeKind_LongJmp,
LNX_DMN_ProbeKind_LongJmpTarget,
LNX_DMN_ProbeKind_SetJmp,
LNX_DMN_ProbeKind_COUNT,
} LNX_DMN_ProbeKind;

typedef enum LNX_DMN_CudaPipe
{
LNX_DMN_CudaPipe_Request,
LNX_DMN_CudaPipe_Response,
LNX_DMN_CudaPipe_Callback,
LNX_DMN_CudaPipe_COUNT,
} LNX_DMN_CudaPipe;

#define LNX_DMN_CudaDriverVar_XList \
X(InitiateDebuggerAttachProcedureFd, 0)\
X(ResumeForAttachDetach, 0)\
X(IpcFlag, 1)\
X(ApiClientPid, pid)\
X(RpcEnabled, 1)\
X(ApiClientRevision, CUDBG_API_VERSION_REVISION)\
X(SessionId, lnx_dmn_cuda_state->session_id)\
X(EnableLaunchBlocking, 0)\
X(DebuggerCapabilities, CUDBG_DEBUGGER_CAPABILITY_SUSPEND_EVENTS|CUDBG_DEBUGGER_CAPABILITY_REPORT_EXCEPTIONS_IN_EXITED_WARPS|CUDBG_DEBUGGER_CAPABILITY_NO_CONTEXT_PUSH_POP_EVENTS|CUDBG_DEBUGGER_CAPABILITY_FLUSH_PRINTF_ON_SUSPEND)\
X(ReportDriverApiErrorFlags, CUDBG_REPORT_DRIVER_API_ERROR_FLAGS_SUPPRESS_NOT_READY)\

#define LNX_DMN_CudaCall_XList \
X(initialize, (void), Parts(str8_array(((U32[]){CUDBG_API_VERSION_MAJOR, CUDBG_API_VERSION_MINOR, CUDBG_API_VERSION_REVISION}), 3)), Parts(str8_struct(&(U32[3]){0})))\
X(finalize, (void), Parts(), Parts())\
X(getNumDevices, (U32 *n), Parts(), Parts(str8_struct(n)))\
X(getNumSMs, (U32 dev, U32 *n), Parts(In(dev)), Parts(str8_struct(n)))\
X(getNumWarps, (U32 dev, U32 *n), Parts(In(dev)), Parts(str8_struct(n)))\
X(getNumLanes, (U32 dev, U32 *n), Parts(In(dev)), Parts(str8_struct(n)))\
X(getNumRegisters, (U32 dev, U32 *n), Parts(In(dev)), Parts(str8_struct(n)))\
X(getNumPredicates, (U32 dev, U32 *n), Parts(In(dev)), Parts(str8_struct(n)))\
X(getDeviceInfoSizes, (U32 dev, CUDBGDeviceInfoSizes *sizes), Parts(In(dev)), Parts(str8_struct(sizes)))\
X(getDeviceInfo, (U32 dev, CUDBGDeviceInfoQueryType_t type, void *buf, U32 size, U32 *length), Parts(In(dev), In(type), In(size)), Parts(str8_struct(length), str8(buf, size)))\
X(getGridInfo, (U32 dev, U64 grid_id, CUDBGGridInfo *info), Parts(In(dev), In(grid_id)), Parts(str8_struct(info)))\
X(getNextEvent, (CUDBGEventQueueType queue, CUDBGEvent *event), Parts(In(queue)), Parts(str8_struct(event)))\
X(acknowledgeSyncEvents, (void), Parts(), Parts())\
X(getElfImageByHandle, (U32 dev, U64 handle, CUDBGElfImageType type, void *buf, U64 size), Parts(In(dev), In(handle), In(type), In(size)), Parts(str8(buf, size)))\
X(suspendAllDevices, (U32 non_blocking), Parts(In(non_blocking)), Parts())\
X(resumeAllDevices, (void), Parts(), Parts())\
X(singleStepWarp, (Warp, U32 lane_hint, U32 steps, U32 flags, U64 *mask), Parts(InWarp, In(lane_hint), In(steps), In(flags)), Parts(str8_struct(mask)))\
X(resumeWarpsUntilPC, (U32 dev, U32 sm, U64 mask, U64 pc, U32 flags), Parts(In(dev), In(sm), In(mask), In(pc), In(flags)), Parts())\
X(insertBreakpoint, (U32 dev, U64 addr, U64 *handle), Parts(In(dev), In(addr)), Parts(str8_struct(handle)))\
X(removeBreakpoint, (U64 handle), Parts(In(handle)), Parts())\
X(readWarpState, (Warp, CUDBGWarpState *state), Parts(InWarp), Parts(str8_struct(state)))\
X(readWarpResources, (Warp, CUDBGWarpResources *resources), Parts(InWarp), Parts(str8_struct(resources)))\
X(readValidWarps, (U32 dev, U32 sm, U64 *mask), Parts(In(dev), In(sm)), Parts(str8_struct(mask)))\
X(readBrokenWarps, (U32 dev, U32 sm, U64 *mask), Parts(In(dev), In(sm)), Parts(str8_struct(mask)))\
X(getWarpHitBreakpoint, (Warp, U64 *handle), Parts(InWarp), Parts(str8_struct(handle)))\
X(readRegister, (Lane, U32 reg, U32 *val), Parts(InLane, In(reg)), Parts(str8_struct(val)))\
X(readRegisterRange60, (Lane, U32 first, U32 n, U32 *regs), Parts(InLane, In(first), In(n)), Parts(str8_array(regs, n)))\
X(readPredicates, (Lane, U32 n, U32 *preds), Parts(InLane, In(n)), Parts(str8_array(preds, n)))\
X(readCCRegister, (Lane, U32 *val), Parts(InLane), Parts(str8_struct(val)))\
X(readAllVirtualReturnAddresses, (Lane, U64 *addrs, U32 n, U32 *depth, U32 *sys_depth), Parts(InLane, In(n)), Parts(str8_struct(depth), str8_struct(sys_depth), str8_array(addrs, n)))\
X(readDeviceExceptionState, (U32 dev, U64 *mask, U32 n), Parts(In(dev), In(n)), Parts(str8_array(mask, n)))\
X(readSmException, (U32 dev, U32 sm, CUDBGException_t *exception, U64 *pc, bool *valid), Parts(In(dev), In(sm)), Parts(str8_struct(exception), str8_struct(pc), str8_struct(valid)))\
X(readGlobalMemory, (U64 addr, void *buf, U32 size), Parts(In(addr), In(size)), Parts(str8(buf, size)))\
X(readParamMemory, (Warp, U64 addr, void *buf, U32 size), Parts(InWarp, In(addr), In(size)), Parts(str8(buf, size)))\
X(readLocalMemory, (Lane, U64 addr, void *buf, U32 size), Parts(InLane, In(addr), In(size)), Parts(str8(buf, size)))\
X(readSharedMemory, (Warp, U64 addr, void *buf, U32 size), Parts(InWarp, In(addr), In(size)), Parts(str8(buf, size)))\
X(writeRegister, (Lane, U32 reg, U32 val), Parts(InLane, In(reg), In(val)), Parts())\
X(writePredicates, (Lane, U32 n, const U32 *preds), Parts(InLane, In(n), str8_array(preds, n)), Parts())\
X(writeCCRegister, (Lane, U32 val), Parts(InLane, In(val)), Parts())\
X(writeGlobalMemory, (U64 addr, const void *buf, U32 size), Parts(In(addr), In(size), str8((U8 *)buf, size)), Parts())\
X(writeParamMemory, (Warp, U64 addr, const void *buf, U32 size), Parts(InWarp, In(addr), In(size), str8((U8 *)buf, size)), Parts())\
X(writeLocalMemory, (Lane, U64 addr, const void *buf, U32 size), Parts(InLane, In(addr), In(size), str8((U8 *)buf, size)), Parts())\
X(writeSharedMemory, (Warp, U64 addr, const void *buf, U32 size), Parts(InWarp, In(addr), In(size), str8((U8 *)buf, size)), Parts())\
X(clearAttachState, (void), Parts(), Parts())\
X(requestCleanupOnDetach, (U32 flag), Parts(In(flag)), Parts())\

C_LINKAGE_BEGIN
extern U8 lnx_dmn_probe_kind_args_count_table[12];
extern String8 lnx_dmn_probe_kind_string_table[12];
extern String8 lnx_dmn_cuda_pipe_names[3];

C_LINKAGE_END

#endif // LINUX_DEMON_META_H
