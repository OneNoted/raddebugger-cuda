#!/bin/bash
# Regression run for CUDA device debugging in the Linux demon.
#
# Builds the CUDA test debuggee (src/mule/mule_cuda.cu) and the headless demon
# harness (src/scratch/cuda_scratch.c), then drives each scenario through the
# harness: breakpoints in device code, single steps, steps of one warp to an
# address, a device exception, and attaching to a debuggee which is running
# already. After every stop the harness compares the demon's mirror of the
# device against the device itself.
#
# Needs an NVIDIA GPU, nvcc and a driver with debugging support. The memory
# cap uses the systemd user session where available. Instruction offsets
# depend on the target GPU and compiler (tested with CUDA 13.5 on RTX 5090).
#
#   src/scratch/cuda_regress.sh [--no-build]

set -u
cd "$(dirname "$0")/../.." || exit 1

nvcc="${NVCC:-$(command -v nvcc || echo /opt/cuda/bin/nvcc)}"
mem_max="${CUDA_REGRESS_MEMORY_MAX:-3G}"
harness=(build/cuda_scratch)
debuggee=build/mule_cuda
work=$(mktemp -d) || exit 1
trap 'rm -rf -- "$work"' EXIT

if [[ -z "${XDG_RUNTIME_DIR:-}" && -S "/run/user/$UID/bus" ]]; then
  export XDG_RUNTIME_DIR="/run/user/$UID"
fi
scope=(systemd-run --user --scope --quiet -p MemoryMax="$mem_max" -p MemorySwapMax=0)
if ! command -v systemd-run >/dev/null; then
  scope=(bash -c 'ulimit -v 4194304 && exec "$@"' bash)
elif ! "${scope[@]}" true; then
  echo "Could not start a systemd user scope for the CUDA memory cap."
  exit 1
fi

if [[ "${1:-}" != "--no-build" ]]; then
  ./build.sh cuda_scratch radbin || exit 1
  "$nvcc" -g -G -o "$debuggee" src/mule/mule_cuda.cu || { echo "FAILED to build mule_cuda"; exit 1; }
fi

run() {
  timeout 180 "${scope[@]}" "${harness[@]}" --quiet --verify --verify_every_step --info "$@" 2>&1 ||
    echo "harness failed with status $?"
}

failures=0
check() { # check <name> <output> <pattern which must appear> [<pattern which must not appear>]
  local name="$1" output="$2" want="$3" unwanted="${4:-}"
  local status="ok"
  grep -qE "$want" <<<"$output" || status="FAILED (missing: $want)"
  if grep -q "^harness failed" <<<"$output"; then status="FAILED (harness error or timeout)"; fi
  if [[ -n "$unwanted" ]] && grep -qE "$unwanted" <<<"$output"; then status="FAILED (found: $unwanted)"; fi
  # the mirror must agree with the device at every stop it was checked at
  if grep -qE "verify: .* [1-9][0-9]* mismatches" <<<"$output"; then status="FAILED (device mirror mismatch)"; fi
  if grep -qE "[1-9][0-9]* (out of order|bad location refs)" <<<"$output"; then status="FAILED (device state tables inconsistent)"; fi
  printf "%-44s %s\n" "$name" "$status"
  [[ "$status" == "ok" ]] || failures=$((failures+1))
}

#- breakpoint at kernel entry, single steps, a second hit
out=$(run --device_bp:saxpy --steps:3 --hits:1 --dump_elf:"$work/mule.cuda.elf" "$debuggee" saxpy)
check "saxpy: breakpoint + single steps" "$out" "breakpoint hit #1" "FAILED|Error "
check "saxpy: results" "$out" "^saxpy: err=0 y\[10\]=21.000000 y\[4095\]=8191.000000"
image=$(grep -oE "image [a-z0-9_]+\.[0-9a-f]{16}\.[0-9]+\.cuda\.elf" <<<"$out")
check "saxpy: image & its ptx stored" "$out" "${image:-no image}: ptx stored: [1-9][0-9]* lines, 0 NULs"
check "saxpy: image deleted with its module, ptx kept" "$out" "image unloaded: image deleted, ptx kept"
check "saxpy: thread table and partial reads" "$out" "verify: thread table: 0 mismatches"

# Convert a real relocated image with one and several workers. Bytecode layout can
# differ across worker counts, but the decoded symbols and line tables must agree.
for workers in 1 4; do
  build/radbin --rdi --deterministic --thread_count:"$workers" --out:"$work/mule-$workers.rdi" "$work/mule.cuda.elf" || exit 1
  build/radbin --dump --deterministic "$work/mule-$workers.rdi" >"$work/dump-$workers" || exit 1
done
check "saxpy: device locals" "$(<"$work/dump-1")" "'saxpy::i'"
check "saxpy: PTX line table" "$(<"$work/dump-1")" "language: PTX"
cmp "$work/dump-1" "$work/dump-4" || { echo "FAILED: CUDA debug data differs across worker counts"; exit 1; }
image=${image%.*.cuda.elf}
out=$(harness=(env --block-signal=URG "${harness[@]}"); run --device_bp:saxpy --hits:1 "$debuggee" saxpy)
check "blocked SIGURG: breakpoint" "$out" "breakpoint hit #1" "FAILED|Error "
check "blocked SIGURG: normal exit" "$out" "^ok$"
check "saxpy: next run stores the image under the same name, but for its debugger's" "$out" "${image:-no image}\.[0-9]+\.cuda\.elf: ptx stored"

#- three calls deep: the stack; device memory through a pointer parameter; every kind of state written, read back & restored
out=$(run --device_bp:leaf_dot --device_bp_off:0x2c0 --hits:1 --param_ptr_off:0x380 --verify_writes "$debuggee" calls)
check "calls: breakpoint three calls deep" "$out" "depth=3" "FAILED|Error "
check "calls: stack memory" "$out" "stack @R1=0x[0-9a-f]+: direct=CUDBG_SUCCESS 00000000 3f800000 40000000"
check "calls: device memory" "$out" "device memory @0x[0-9a-f]+: 16 bytes: 00000000 3f800000 40000000 3f800000"
for kind in register predicate stack parameter shared device; do
  check "calls: write $kind" "$out" "write $kind @0x[0-9a-f]+: ([0-9a-f]{8}) -> [0-9a-f]{8} -> \\1 good=1"
done
check "calls: results" "$out" "^calls: err=0 e\[0\]=2.500000 e\[3\]=28.000000"

out=$(run --device_bp:square_2d --steps:2 --hits:1 "$debuggee" multi)
check "multi: 2D blocks" "$out" "block=\(0,0,0\)/\(4,6,1\) thread=\(0,0,0\)/\(16,8,1\)" "FAILED|Error "
check "multi: results" "$out" "^multi: err=0 d\[5\]=25 d\[100\]=10000"

#- stepping one warp: to a barrier, across it (which other warps must reach too), to the next
out=$(run --device_bp:block_sum --hits:1 --step_to:0x540,0x550,0xbe0 "$debuggee" shared)
check "shared: step across a block-wide barrier" "$out" "step to \+0xbe0 arrived" "halt while stepping|FAILED|Error "
out2=$(run --device_bp:block_sum --device_bp_off:0xbe0 --hits:1 "$debuggee" shared)
check "shared: shared memory" "$out2" "shared read of 0x1000: 4096 bytes in [0-9]+ us; first nonzero word at 0x[0-9a-f]+: [0-9]+ [0-9]+ [0-9]+ [0-9]+" "first nonzero word at 0x[0-9a-f]+: 0 0 0 0"
check "shared: results" "$out" "^shared: err=0 out\[0\]=8128"

#- a device saturated with threads: stepping to a call, over it, around a loop
out=$(run --device_bp:stress --device_bp_off:0x300 --hits:2 --steps:2 "$debuggee" stress 4)
check "stress: 261,120 live threads, two hits" "$out" "breakpoint hit #2" "FAILED|Error "
check "stress: tables" "$out" "threads=2[0-9]{5} capacity"
check "stress: results" "$out" "^stress: err=0 threads=16777216"
out=$(run --device_bp:stress --device_bp_off:0x300 --hits:1 --step_to:0x480 --step_extra:0x360 "$debuggee" stress 4)
near_trap=unresolved
[[ "$out" =~ device\ trap\ at\ (0x[0-9a-f]+)\ \(stress\+0x300\) ]] &&
  printf -v near_trap '0x%x' "$((BASH_REMATCH[1] - 0x300 + 0x360))"
check "stress: warp step stops at nearer trap" "$out" "step to \+0x480 arrived at $near_trap " "halt while stepping|FAILED"

#- device exception
out=$(run "$debuggee" fault)
check "fault: exception reported" "$out" "Exception .* code=32355[0-9]{5}"
check "fault: thread of the faulting warp" "$out" "block=\(4,0,0\)/\(16,1,1\).*exc=30"

#- a debuggee which is running already: attach, break where only some warps of a block get to before
#  a barrier, detach; attach again, break & step in a kernel which the device first runs after that,
#  detach; then the debuggee has to finish by itself
attach_log=$work/attach.log
timeout 60 "${scope[@]}" "$debuggee" spin 10 >"$attach_log" 2>&1 &
for _ in $(seq 100); do grep -q "^spin: launching" "$attach_log" && break; sleep 0.1; done
attach_pid=$(pgrep -P $!)
out=$(run --device_bp:block_sum --device_bp_off:0xbe0 --attach:"$attach_pid")
check "attach: breakpoint, hit by the next launch" "$out" "breakpoint hit #1 \(run took [0-9]{1,6} us\)" "FAILED|Error "
check "attach: shared memory" "$out" "shared read of 0x1000: 4096 bytes in [0-9]+ us; first nonzero word at 0x[0-9a-f]+: [0-9]+ [0-9]+ [0-9]+ [0-9]+" "first nonzero word at 0x[0-9a-f]+: 0 0 0 0"
check "attach: detach" "$out" "detach: 1"
out=$(run --device_bp:fill_ramp --steps:2 --attach:"$attach_pid")
check "attach: again, kernel loaded since" "$out" "single step done \([0-9]+ us\), 0 left" "FAILED|Error "
check "attach: detach again" "$out" "detach: 1"
wait $!
out="$(echo "exit code $?"; cat "$attach_log")"
check "attach: debuggee finishes by itself" "$out" "^exit code 0" "FAILED"
check "attach: results" "$out" "^spin: err=0 out\[0\]=7680 out\[15\]=7680 ramp\[100\]=100"

#- everything, undisturbed
out=$(run "$debuggee" all)
check "all scenarios, no breakpoints" "$out" "^ok$" "FAILED"

echo
if [[ $failures -eq 0 ]]; then echo "all checks passed"; else echo "$failures check(s) FAILED"; fi
exit $((failures != 0))
