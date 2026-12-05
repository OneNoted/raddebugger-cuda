// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

////////////////////////////////
//~ CUDA Debuggee Test Program
//
// A set of small CUDA scenarios which exercise device (GPU) debugging. Build
// with device debug info, e.g.:
//
//   nvcc -g -G -o build/mule_cuda src/mule/mule_cuda.cu
//
// Usage:
//
//   mule_cuda [scenario] [scale]
//
//   saxpy     a tiny kernel; parameters, locals, a device function call
//   stress    a long-running kernel with millions of threads, which keeps
//             every multiprocessor of the device busy
//   shared    block-wide shared memory & barriers
//   calls     nested device function calls, recursion-free call stacks
//   fault     a kernel which writes out of bounds (device exception)
//   multi     several different kernels, launched back to back
//   spin      two small kernels launched ten times a second, for about a
//             minute (divided by scale); something to attach a debugger to
//   all       everything above, except for `fault` & `spin` (default)
//
// With no arguments, the scenario & scale are taken from the environment
// variables MULE_CUDA_SCENARIO & MULE_CUDA_SCALE, if set.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <cuda_runtime.h>

////////////////////////////////
//~ Helpers

#define CheckCuda(call) do { cudaError_t check_err_ = (call); if(check_err_ != cudaSuccess) { printf("%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(check_err_)); } } while(0)

struct Particle
{
  float x, y, z;
  int id;
};

////////////////////////////////
//~ Scenario: saxpy

__device__ float scale_value(float a, float v)
{
  float scaled = a * v;
  return scaled;
}

__global__ void saxpy(int n, float a, const float *x, float *y, Particle *p)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n)
  {
    float xi = x[i];
    float yi = y[i];
    float r = scale_value(a, xi) + yi;
    y[i] = r;
    p[i].x = r;
    p[i].id = i;
  }
}

static int run_saxpy(void)
{
  int n = 4096;
  float *hx = (float *)malloc(n * sizeof(float));
  float *hy = (float *)malloc(n * sizeof(float));
  for(int i = 0; i < n; i += 1) { hx[i] = (float)i; hy[i] = 1.f; }
  float *dx = 0, *dy = 0; Particle *dp = 0;
  CheckCuda(cudaMalloc(&dx, n * sizeof(float)));
  CheckCuda(cudaMalloc(&dy, n * sizeof(float)));
  CheckCuda(cudaMalloc(&dp, n * sizeof(Particle)));
  CheckCuda(cudaMemcpy(dx, hx, n * sizeof(float), cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(dy, hy, n * sizeof(float), cudaMemcpyHostToDevice));
  saxpy<<<(n + 255) / 256, 256>>>(n, 2.f, dx, dy, dp);
  cudaError_t err = cudaDeviceSynchronize();
  CheckCuda(cudaMemcpy(hy, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  printf("saxpy: err=%d y[10]=%f y[4095]=%f\n", (int)err, hy[10], hy[4095]);
  int good = (err == cudaSuccess && hy[10] == 21.f && hy[4095] == 8191.f);
  cudaFree(dx); cudaFree(dy); cudaFree(dp);
  free(hx); free(hy);
  return good;
}

////////////////////////////////
//~ Scenario: stress
//
// Millions of threads, each of which spends a while in one of two device
// functions (depending on its index), so that a stopped device shows many
// warps spread over a handful of source locations.

__device__ unsigned int mix_even(unsigned int v, unsigned int round)
{
  unsigned int h = v * 2654435761u + round;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return h;
}

__device__ unsigned int mix_odd(unsigned int v, unsigned int round)
{
  unsigned int h = (v ^ 0x9e3779b9u) + round * 40503u;
  h ^= h << 7;
  h ^= h >> 9;
  return h;
}

__global__ void stress(unsigned int rounds, unsigned int *out, unsigned int out_count)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int acc = i;
  for(unsigned int round = 0; round < rounds; round += 1)
  {
    if((i & 1) == 0)
    {
      acc = mix_even(acc, round);
    }
    else
    {
      acc = mix_odd(acc, round);
    }
  }
  if(i < out_count)
  {
    out[i] = acc;
  }
}

static int run_stress(int scale)
{
  unsigned int block_count = 16384u * (unsigned int)(scale > 0 ? scale : 1);
  unsigned int threads_per_block = 256;
  unsigned int rounds = 2000;
  unsigned int out_count = 1u << 20;
  unsigned int *dout = 0;
  CheckCuda(cudaMalloc(&dout, out_count * sizeof(unsigned int)));
  CheckCuda(cudaMemset(dout, 0, out_count * sizeof(unsigned int)));
  stress<<<block_count, threads_per_block>>>(rounds, dout, out_count);
  cudaError_t err = cudaDeviceSynchronize();
  unsigned int first[4] = {0};
  CheckCuda(cudaMemcpy(first, dout, sizeof(first), cudaMemcpyDeviceToHost));
  printf("stress: err=%d threads=%u out[0..3]=%08x %08x %08x %08x\n", (int)err, block_count * threads_per_block, first[0], first[1], first[2], first[3]);
  cudaFree(dout);
  return (err == cudaSuccess);
}

////////////////////////////////
//~ Scenario: shared

__global__ void block_sum(const int *in, int *out, int n)
{
  __shared__ int partial[128];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  partial[tid] = (i < n) ? in[i] : 0;
  __syncthreads();
  for(int stride = blockDim.x / 2; stride > 0; stride /= 2)
  {
    if(tid < stride)
    {
      partial[tid] += partial[tid + stride];
    }
    __syncthreads();
  }
  if(tid == 0)
  {
    out[blockIdx.x] = partial[0];
  }
}

static int run_shared(void)
{
  int n = 128 * 16;
  int blocks = n / 128;
  int *hin = (int *)malloc(n * sizeof(int));
  int *hout = (int *)malloc(blocks * sizeof(int));
  for(int i = 0; i < n; i += 1) { hin[i] = i; }
  int *din = 0, *dout = 0;
  CheckCuda(cudaMalloc(&din, n * sizeof(int)));
  CheckCuda(cudaMalloc(&dout, blocks * sizeof(int)));
  CheckCuda(cudaMemcpy(din, hin, n * sizeof(int), cudaMemcpyHostToDevice));
  block_sum<<<blocks, 128>>>(din, dout, n);
  cudaError_t err = cudaDeviceSynchronize();
  CheckCuda(cudaMemcpy(hout, dout, blocks * sizeof(int), cudaMemcpyDeviceToHost));
  int expected0 = 127 * 128 / 2;
  printf("shared: err=%d out[0]=%d (expected %d) out[15]=%d\n", (int)err, hout[0], expected0, hout[15]);
  int good = (err == cudaSuccess && hout[0] == expected0);
  cudaFree(din); cudaFree(dout);
  free(hin); free(hout);
  return good;
}

////////////////////////////////
//~ Scenario: calls

struct Vec3
{
  float x, y, z;
};

__device__ __noinline__ float leaf_dot(Vec3 a, Vec3 b)
{
  float d = a.x * b.x + a.y * b.y + a.z * b.z;
  return d;
}

__device__ __noinline__ float mid_length_sq(Vec3 v, int depth_tag)
{
  int tag = depth_tag + 1;
  float len_sq = leaf_dot(v, v);
  return len_sq + (float)(tag - tag);
}

__device__ __noinline__ float outer_energy(Vec3 v, float mass)
{
  float half_mass = 0.5f * mass;
  float len_sq = mid_length_sq(v, 7);
  float energy = half_mass * len_sq;
  return energy;
}

__global__ void calls(const Vec3 *velocities, float *energies, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n)
  {
    Vec3 v = velocities[i];
    float mass = 1.f + (float)(i % 4);
    energies[i] = outer_energy(v, mass);
  }
}

static int run_calls(void)
{
  int n = 1024;
  Vec3 *hv = (Vec3 *)malloc(n * sizeof(Vec3));
  float *he = (float *)malloc(n * sizeof(float));
  for(int i = 0; i < n; i += 1) { hv[i].x = (float)i; hv[i].y = 1.f; hv[i].z = 2.f; }
  Vec3 *dv = 0; float *de = 0;
  CheckCuda(cudaMalloc(&dv, n * sizeof(Vec3)));
  CheckCuda(cudaMalloc(&de, n * sizeof(float)));
  CheckCuda(cudaMemcpy(dv, hv, n * sizeof(Vec3), cudaMemcpyHostToDevice));
  calls<<<n / 64, 64>>>(dv, de, n);
  cudaError_t err = cudaDeviceSynchronize();
  CheckCuda(cudaMemcpy(he, de, n * sizeof(float), cudaMemcpyDeviceToHost));
  printf("calls: err=%d e[0]=%f e[3]=%f\n", (int)err, he[0], he[3]);
  int good = (err == cudaSuccess && he[0] == 2.5f && he[3] == 28.f);
  cudaFree(dv); cudaFree(de);
  free(hv); free(he);
  return good;
}

////////////////////////////////
//~ Scenario: fault

__global__ void fault(int *data, int n, int bad_index)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n)
  {
    int *target = data + i;
    if(i == bad_index)
    {
      target = (int *)(size_t)0x10; // not mapped on the device
    }
    *target = i;
  }
}

static int run_fault(void)
{
  int n = 1024;
  int *dd = 0;
  CheckCuda(cudaMalloc(&dd, n * sizeof(int)));
  fault<<<n / 64, 64>>>(dd, n, 293);
  cudaError_t err = cudaDeviceSynchronize();
  printf("fault: err=%d (%s)\n", (int)err, cudaGetErrorString(err));
  cudaFree(dd);
  return 1;
}

////////////////////////////////
//~ Scenario: multi

__global__ void fill_ramp(int *data, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n) { data[i] = i; }
}

__global__ void square_2d(int *data, int width, int height)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if(x < width && y < height)
  {
    int idx = y * width + x;
    data[idx] = data[idx] * data[idx];
  }
}

static int run_multi(void)
{
  int width = 64, height = 48;
  int n = width * height;
  int *dd = 0;
  int *hd = (int *)malloc(n * sizeof(int));
  CheckCuda(cudaMalloc(&dd, n * sizeof(int)));
  fill_ramp<<<(n + 127) / 128, 128>>>(dd, n);
  dim3 block(16, 8);
  dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
  square_2d<<<grid, block>>>(dd, width, height);
  cudaError_t err = cudaDeviceSynchronize();
  CheckCuda(cudaMemcpy(hd, dd, n * sizeof(int), cudaMemcpyDeviceToHost));
  printf("multi: err=%d d[5]=%d d[100]=%d\n", (int)err, hd[5], hd[100]);
  int good = (err == cudaSuccess && hd[5] == 25 && hd[100] == 10000);
  cudaFree(dd);
  free(hd);
  return good;
}

////////////////////////////////
//~ Scenario: spin
//
// Something to attach a debugger to: kernels which are launched over & over
// (one of them with block-wide barriers), and a final one which the device has
// not run before. Any process may attach, also where the system restricts that.

__global__ void spin(int *counts, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < n)
  {
    int count = counts[i];
    counts[i] = count + 1;
  }
}

static int run_spin(int scale)
{
  int n = 128 * 16;
  int blocks = n / 128;
  int launches = 600 / (scale > 0 ? scale : 1);
  int *hout = (int *)malloc(blocks * sizeof(int));
  int *dc = 0, *dout = 0;
  int ramp = 0;
  prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
  CheckCuda(cudaMalloc(&dc, n * sizeof(int)));
  CheckCuda(cudaMalloc(&dout, blocks * sizeof(int)));
  CheckCuda(cudaMemset(dc, 0, n * sizeof(int)));
  printf("spin: launching\n");
  fflush(stdout);
  for(int launch = 0; launch < launches; launch += 1)
  {
    spin<<<blocks, 128>>>(dc, n);
    block_sum<<<blocks, 128>>>(dc, dout, n);
    CheckCuda(cudaDeviceSynchronize());
    usleep(100000);
  }
  fill_ramp<<<blocks, 128>>>(dc, n);
  cudaError_t err = cudaDeviceSynchronize();
  CheckCuda(cudaMemcpy(hout, dout, blocks * sizeof(int), cudaMemcpyDeviceToHost));
  CheckCuda(cudaMemcpy(&ramp, dc + 100, sizeof(int), cudaMemcpyDeviceToHost));
  int expected = 128 * launches;
  printf("spin: err=%d out[0]=%d out[15]=%d ramp[100]=%d (expected %d, %d, 100)\n", (int)err, hout[0], hout[15], ramp, expected, expected);
  int good = (err == cudaSuccess && hout[0] == expected && hout[15] == expected && ramp == 100);
  cudaFree(dc); cudaFree(dout);
  free(hout);
  return good;
}

////////////////////////////////
//~ Entry Point

int main(int argc, char **argv)
{
  const char *scenario = (argc > 1) ? argv[1] : "all";
  int scale = (argc > 2) ? atoi(argv[2]) : 1;
  if(argc <= 1 && getenv("MULE_CUDA_SCENARIO") != 0)
  {
    scenario = getenv("MULE_CUDA_SCENARIO");
    scale = getenv("MULE_CUDA_SCALE") ? atoi(getenv("MULE_CUDA_SCALE")) : 1;
  }
  int all = (strcmp(scenario, "all") == 0);
  int good = 1;
  int ran = 0;
  if(all || strcmp(scenario, "saxpy") == 0)  { good = run_saxpy() && good; ran = 1; }
  if(all || strcmp(scenario, "calls") == 0)  { good = run_calls() && good; ran = 1; }
  if(all || strcmp(scenario, "shared") == 0) { good = run_shared() && good; ran = 1; }
  if(all || strcmp(scenario, "multi") == 0)  { good = run_multi() && good; ran = 1; }
  if(all || strcmp(scenario, "stress") == 0) { good = run_stress(scale) && good; ran = 1; }
  if(strcmp(scenario, "fault") == 0)         { good = run_fault() && good; ran = 1; }
  if(strcmp(scenario, "spin") == 0)          { good = run_spin(scale) && good; ran = 1; }
  if(!ran)
  {
    printf("unknown scenario '%s'\n", scenario);
    return 2;
  }
  printf("%s\n", good ? "ok" : "FAILED");
  return good ? 0 : 1;
}
