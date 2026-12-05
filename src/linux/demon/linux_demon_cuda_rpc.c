// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ jj: Debug Agent Transport

internal CUDBGResult
lnx_dmn_cuda_agent_lost(void)
{
  lnx_dmn_cuda_state->is_broken = 1;
  log_infof("cuda: lost communication with the CUDA debug agent\n");
  return CUDBG_ERROR_COMMUNICATION_FAILURE;
}

internal B32
lnx_dmn_cuda_pipe_transfer(int fd, short events, String8 data, U64 endt_us)
{
  //- jj: contain SIGPIPE on the writing thread
  sigset_t pipe_mask, old_mask, pending;
  if(events == POLLOUT)
  {
    sigemptyset(&pipe_mask);
    sigaddset(&pipe_mask, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &pipe_mask, &old_mask);
    sigpending(&pending);
  }
  U64 off = 0;
  for(;off < data.size;)
  {
    U64 now = now_time_us();
    struct pollfd pfd = {fd, events};
    if(now >= endt_us) { break; }
    int ready = poll(&pfd, 1, (endt_us-now+999)/1000);
    if(ready < 0 && errno == EINTR) { continue; }
    if(ready <= 0 || !(pfd.revents & events)) { break; }
    U8 discard[4096];
    String8 part = data.str ? str8_skip(data, off) : str8(discard, Min(sizeof(discard), data.size-off));
    ssize_t n = events == POLLIN ? read(fd, part.str, part.size) : write(fd, part.str, part.size);
    if(n < 0 && (errno == EINTR || errno == EAGAIN)) { continue; }
    if(n < 0 && events == POLLOUT && errno == EPIPE && !sigismember(&pending, SIGPIPE))
    {
      LNX_RETRY_ON_EINTR(sigtimedwait(&pipe_mask, 0, &(struct timespec){0}));
    }
    if(n <= 0) { break; }
    off += n;
  }
  if(events == POLLOUT) { pthread_sigmask(SIG_SETMASK, &old_mask, 0); }
  return (off == data.size);
}

internal CUDBGResult
lnx_dmn_cuda_rpc(CUDBGAPIREQ_t id, String8 *in, U64 in_count, String8 *out, U64 out_count)
{
  CUDBGResult result = CUDBG_ERROR_COMMUNICATION_FAILURE;
  if(lnx_dmn_cuda_state->is_connected && !lnx_dmn_cuda_state->is_broken)
  {
    Temp scratch = scratch_begin(0, 0);
    U64 endt_us = now_time_us() + Million(5);
    
    //- jj: frame the request
    String8List parts = {0};
    for EachIndex(idx, in_count) { str8_list_push(scratch.arena, &parts, in[idx]); }
    struct {U64 size; U32 version, id;} header = {sizeof(header)+parts.total_size, CUDBG_API_VERSION_MAJOR, id};
    String8 request = str8_list_join(scratch.arena, &parts, &(StringJoin){.pre = str8_struct(&header)});
    B32 good = lnx_dmn_cuda_pipe_transfer(lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Request], POLLOUT, request, endt_us);
    
    //- jj: stage the reply; drain error payloads & return addresses past the caller's buffer
    int fd = lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Response];
    U64 size = 0, capacity = 0;
    good = (good && lnx_dmn_cuda_pipe_transfer(fd, POLLIN, str8_struct(&size), endt_us) && size >= sizeof(size)+sizeof(result) &&
            lnx_dmn_cuda_pipe_transfer(fd, POLLIN, str8_struct(&result), endt_us));
    U64 payload = good ? size-sizeof(size)-sizeof(result) : 0;
    for EachIndex(idx, out_count) { capacity += out[idx].size; }
    U64 keep = result == CUDBG_SUCCESS ? Min(payload, capacity) : 0;
    String8 reply = str8(push_array_no_zero(scratch.arena, U8, keep), keep);
    good = (good && lnx_dmn_cuda_pipe_transfer(fd, POLLIN, reply, endt_us) &&
            lnx_dmn_cuda_pipe_transfer(fd, POLLIN, str8(0, payload-keep), endt_us));
    
    //- jj: check the whole reply before publishing any output
    if(good && result == CUDBG_SUCCESS)
    {
      U64 expected = capacity;
      U32 count = 0;
      str8_deserial_read_struct(reply, 0, &count);
      if(id == CUDBGAPIREQ_getDeviceInfo)                 { expected = sizeof(count)+(U64)count; good = (expected <= capacity); }
      if(id == CUDBGAPIREQ_readAllVirtualReturnAddresses) { expected = 2*sizeof(count)+sizeof(U64)*count; }
      good &= (payload == expected);
      for(U64 idx = 0, off = 0; good && idx < out_count; idx += 1)
      {
        off += str8_deserial_read(reply, off, out[idx].str, out[idx].size, 1);
      }
    }
    if(!good) { result = lnx_dmn_cuda_agent_lost(); }
    scratch_end(scratch);
  }
  return result;
}

////////////////////////////////
//~ jj: CUDA Debugger API

#define Warp U32 dev, U32 sm, U32 wp
#define Lane Warp, U32 ln
#define In(v) str8_struct(&(v))
#define InWarp In(dev), In(sm), In(wp)
#define InLane InWarp, In(ln)
#define Parts(...) {__VA_ARGS__}
#define X(name, params, inputs, outputs) internal CUDBGResult lnx_dmn_cudbg_##name params { String8 in[] = inputs, out[] = outputs; return lnx_dmn_cuda_rpc(CUDBGAPIREQ_##name, in, ArrayCount(in), out, ArrayCount(out)); }
LNX_DMN_CudaCall_XList
#undef X
#undef Parts
#undef InLane
#undef InWarp
#undef In
#undef Lane
#undef Warp

global struct CUDBGAPI_st lnx_dmn_cudbg =
{
#define X(name, params, inputs, outputs) .name = lnx_dmn_cudbg_##name,
  LNX_DMN_CudaCall_XList
#undef X
};

////////////////////////////////
//~ jj: Agent Lifetime

internal B32
lnx_dmn_cuda_agent_begin(LNX_DMN_Process *process, String8 driver_path, U64 driver_base_vaddr, B32 *is_attach_out)
{
  Temp scratch = scratch_begin(0, 0);
  Arena *arena = lnx_dmn_cuda_state->session_arena;
  U32 pid = get_process_info()->pid;
  lnx_dmn_cuda_state->session_id += 1;
  
  //- jj: locate & save the driver's debugger variables
#define X(name, value) Var_##name,
  enum { LNX_DMN_CudaDriverVar_XList Var_COUNT };
#undef X
#define X(name, value) {str8_lit("cudbg" #name), value},
  struct {String8 name; U32 value, saved; U64 addr;} vars[] = {LNX_DMN_CudaDriverVar_XList};
#undef X
  File file = file_open(AccessFlag_Read, driver_path);
  Rng1U64 range = r1u64(0, properties_from_file(file).size);
  FileMap map = file_map_open(AccessFlag_Read, file);
  String8 data = str8(file_map_view_open(map, AccessFlag_Read, range), range.max);
  if(data.str != 0)
  {
    ELF_Bin bin = elf_bin_from_data(scratch.arena, data);
    LNX_DMN_CudaSymbolArray syms = lnx_dmn_cuda_symbols_from_elf_bin(scratch.arena, data, &bin, ELF_ShType_Dynsym);
    for EachIndex(i, syms.count) for EachElement(j, vars)
    {
      if(syms.v[i].vaddr_range.min && str8_match(syms.v[i].name, vars[j].name, 0)) { vars[j].addr = driver_base_vaddr + syms.v[i].vaddr_range.min; }
    }
    file_map_view_close(map, data.str, range);
  }
  file_map_close(map);
  file_close(file);
  B32 good = 1;
  for EachElement(i, vars)
  {
    good = (vars[i].addr && lnx_dmn_read_struct(process->fd, vars[i].addr, &vars[i].saved) == sizeof(U32));
    if(!good) { log_infof("cuda: could not read driver variable %S\n", vars[i].name); break; }
  }
  int attach_fd = (int)vars[Var_InitiateDebuggerAttachProcedureFd].saved;
  
  //- jj: claim the session directory & open both incoming pipes before enabling the agent
  String8 tmp = {0}, prefix = str8_lit("TMPDIR=");
  for EachNode(n, String8Node, get_process_info()->environment.first)
  {
    if(str8_starts_with(n->string, prefix)) { tmp = str8_skip(n->string, prefix.size); break; }
  }
  String8 root = str8f(scratch.arena, "%S/cuda-dbg", tmp.size ? tmp : str8_lit("/tmp"));
  String8 pid_dir = str8f(arena, "%S/%u", root, pid);
  String8 session = str8f(arena, "%S/session%u", pid_dir, lnx_dmn_cuda_state->session_id);
  if(good)
  {
    good = mkdir((char *)root.str, 0777) == 0 ? chmod((char *)root.str, 0777) == 0 : errno == EEXIST;
    struct {String8 path; mode_t mode; String8 *owned;} dirs[] = {{pid_dir, 0771, &lnx_dmn_cuda_state->pid_dir}, {session, 0770, &lnx_dmn_cuda_state->session_dir}};
    for(U64 i = 0; good && i < ArrayCount(dirs); i += 1)
    {
      good = (mkdir((char *)dirs[i].path.str, dirs[i].mode) == 0);
      if(good) { *dirs[i].owned = dirs[i].path; good = (chmod((char *)dirs[i].path.str, dirs[i].mode) == 0); }
    }
    for(U64 i = 0; good && i < LNX_DMN_CudaPipe_COUNT; i += 1)
    {
      String8 path = str8f(arena, "%S/%S", session, lnx_dmn_cuda_pipe_names[i]);
      good = (i == LNX_DMN_CudaPipe_Request || mkfifo((char *)path.str, 0660) == 0);
      if(good) { lnx_dmn_cuda_state->pipe_paths[i] = path; }
      if(good && i != LNX_DMN_CudaPipe_Request)
      {
        good = ((lnx_dmn_cuda_state->pipe_fds[i] = open((char *)path.str, O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW)) >= 0 &&
                fchmod(lnx_dmn_cuda_state->pipe_fds[i], 0660) == 0);
      }
    }
    if(!good) { log_infof("cuda: could not create session %S (%s)\n", session, strerror(errno)); }
  }
  
  //- jj: publish the session; an initialized driver needs a byte on its attach pipe
  U64 first = attach_fd < 0 ? Var_IpcFlag : Var_ApiClientPid;
  if(attach_fd >= 0) { vars[Var_DebuggerCapabilities].value |= CUDBG_DEBUGGER_CAPABILITY_LAZY_FUNCTION_LOADING; }
  U64 written = first;
  for(;good && written < Var_COUNT; written += 1)
  {
    good = lnx_dmn_write_struct(process->fd, vars[written].addr, &vars[written].value);
    if(!good) { log_infof("cuda: could not set driver variable %S\n", vars[written].name); }
  }
  if(good && attach_fd >= 0)
  {
    String8 path = str8f(scratch.arena, "/proc/%d/fd/%d", process->pid, attach_fd);
    int fd = open((char *)path.str, O_WRONLY|O_CLOEXEC|O_NONBLOCK);
    good = (fd >= 0 && lnx_dmn_cuda_pipe_transfer(fd, POLLOUT, str8_lit("\0"), now_time_us()+Million(5)));
    if(fd >= 0) { close(fd); }
    if(!good) { log_infof("cuda: could not signal the attach pipe of process %d\n", process->pid); }
  }
  *is_attach_out = (good && attach_fd >= 0);
  if(good) { lnx_dmn_cuda_state->resume_flag_vaddr = vars[Var_ResumeForAttachDetach].addr; }
  else
  {
    log_user_errorf("The CUDA debug agent could not start a session; GPU code cannot be debugged.");
    for(U64 i = first; i < written; i += 1) { lnx_dmn_write_struct(process->fd, vars[i].addr, &vars[i].saved); }
    lnx_dmn_cuda_agent_end();
    arena_clear(arena);
  }
  scratch_end(scratch);
  return good;
}

internal B32
lnx_dmn_cuda_agent_poll(void)
{
  if(lnx_dmn_cuda_state->is_broken || !lnx_dmn_cuda_state->session_dir.size) { return 0; }
  B32 service = 0;
  if(!lnx_dmn_cuda_state->is_connected)
  {
    String8 path = lnx_dmn_cuda_state->pipe_paths[LNX_DMN_CudaPipe_Request];
    int fd = open((char *)path.str, O_WRONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW);
    if(fd >= 0)
    {
      lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Request] = fd;
      delete_file_at_path(path);
      lnx_dmn_cuda_state->is_connected = service = 1;
    }
    else if(errno != ENOENT && errno != ENXIO && errno != EINTR) { lnx_dmn_cuda_agent_lost(); return 1; }
  }
  struct pollfd pfd = {lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Callback], POLLIN};
  while(poll(&pfd, 1, 0) > 0)
  {
    CUDBGCBMSG_t msg = {0};
    if(LNX_RETRY_ON_EINTR(read(pfd.fd, &msg, sizeof(msg))) != sizeof(msg) || msg.terminate) { lnx_dmn_cuda_agent_lost(); return 1; }
    service = lnx_dmn_cuda_state->is_connected;
  }
  return service;
}

internal B32
lnx_dmn_cuda_agent_wait(int wake_fd, sigset_t *mask)
{
  struct pollfd fds[] = {{wake_fd, POLLIN}, {lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Callback], POLLIN}};
  ppoll(fds, ArrayCount(fds), lnx_dmn_cuda_state->is_connected ? 0 : &(struct timespec){.tv_nsec = Million(1)}, mask);
  return lnx_dmn_cuda_agent_poll();
}

internal void
lnx_dmn_cuda_agent_release(LNX_DMN_Process *process)
{
  U32 flag = 0;
  B32 good = (lnx_dmn_read_struct(process->fd, lnx_dmn_cuda_state->resume_flag_vaddr, &flag) == sizeof(flag) && lnx_dmn_cudbg.clearAttachState() == CUDBG_SUCCESS);
  if(good && flag != 0) { good = lnx_dmn_cuda_state->detach_pending = (lnx_dmn_cudbg.requestCleanupOnDetach(flag) == CUDBG_SUCCESS); }
  if(!good) { log_user_errorf("The CUDA driver could not start debugger cleanup; the process may not resume normally."); }
}

internal void
lnx_dmn_cuda_agent_end(void)
{
  //- jj: once the host threads are running, acknowledge completion before finalizing
  U64 endt_us = now_time_us()+Million(5);
  while(lnx_dmn_cuda_state->detach_pending && !lnx_dmn_cuda_state->is_broken)
  {
    CUDBGCBMSG_t msg = {0};
    B32 received = lnx_dmn_cuda_pipe_transfer(lnx_dmn_cuda_state->pipe_fds[LNX_DMN_CudaPipe_Callback], POLLIN, str8_struct(&msg), endt_us);
    if(!received) { log_user_errorf("The CUDA driver did not complete debugger cleanup; the process may not resume normally."); break; }
    if(msg.terminate) { lnx_dmn_cuda_agent_lost(); break; }
    CUDBGEvent event = {0};
    while(lnx_dmn_cudbg.getNextEvent(CUDBG_EVENT_QUEUE_TYPE_SYNC, &event) == CUDBG_SUCCESS)
    {
      if(event.kind == CUDBG_EVENT_DETACH_COMPLETE) { lnx_dmn_cuda_state->detach_pending = 0; }
    }
    lnx_dmn_cudbg.acknowledgeSyncEvents();
  }
  lnx_dmn_cuda_state->detach_pending = 0;
  if(lnx_dmn_cuda_state->is_connected && !lnx_dmn_cuda_state->is_broken) { lnx_dmn_cudbg.finalize(); }
  for EachElement(i, lnx_dmn_cuda_state->pipe_fds)
  {
    if(lnx_dmn_cuda_state->pipe_fds[i] >= 0) { close(lnx_dmn_cuda_state->pipe_fds[i]); }
    if(lnx_dmn_cuda_state->pipe_paths[i].size) { delete_file_at_path(lnx_dmn_cuda_state->pipe_paths[i]); }
    lnx_dmn_cuda_state->pipe_fds[i] = -1;
    lnx_dmn_cuda_state->pipe_paths[i] = str8_zero();
  }
  if(lnx_dmn_cuda_state->session_dir.size) { rmdir((char *)lnx_dmn_cuda_state->session_dir.str); }
  if(lnx_dmn_cuda_state->pid_dir.size) { rmdir((char *)lnx_dmn_cuda_state->pid_dir.str); }
  lnx_dmn_cuda_state->session_dir = lnx_dmn_cuda_state->pid_dir = str8_zero();
  lnx_dmn_cuda_state->is_connected = 0;
}
