// Copyright (c) Epic Games Tools
// Licensed under the MIT license (https://opensource.org/license/mit/)

//- GENERATED CODE

#ifndef CUDA_META_H
#define CUDA_META_H

typedef enum CUDA_RegCode
{
CUDA_RegCode_nil,
CUDA_RegCode_pc,
CUDA_RegCode_sp,
CUDA_RegCode_param_base,
CUDA_RegCode_local_base,
CUDA_RegCode_shared_base,
CUDA_RegCode_grid_id,
CUDA_RegCode_call_depth,
CUDA_RegCode_cc,
CUDA_RegCode_dev,
CUDA_RegCode_sm,
CUDA_RegCode_wp,
CUDA_RegCode_ln,
CUDA_RegCode_threadIdx,
CUDA_RegCode_blockIdx,
CUDA_RegCode_blockDim,
CUDA_RegCode_gridDim,
CUDA_RegCode_exception,
CUDA_RegCode_valid,
CUDA_RegCode_p0,
CUDA_RegCode_p1,
CUDA_RegCode_p2,
CUDA_RegCode_p3,
CUDA_RegCode_p4,
CUDA_RegCode_p5,
CUDA_RegCode_p6,
CUDA_RegCode_ra,
CUDA_RegCode_r0,
CUDA_RegCode_r1,
CUDA_RegCode_r2,
CUDA_RegCode_r3,
CUDA_RegCode_r4,
CUDA_RegCode_r5,
CUDA_RegCode_r6,
CUDA_RegCode_r7,
CUDA_RegCode_r8,
CUDA_RegCode_r9,
CUDA_RegCode_r10,
CUDA_RegCode_r11,
CUDA_RegCode_r12,
CUDA_RegCode_r13,
CUDA_RegCode_r14,
CUDA_RegCode_r15,
CUDA_RegCode_r16,
CUDA_RegCode_r17,
CUDA_RegCode_r18,
CUDA_RegCode_r19,
CUDA_RegCode_r20,
CUDA_RegCode_r21,
CUDA_RegCode_r22,
CUDA_RegCode_r23,
CUDA_RegCode_r24,
CUDA_RegCode_r25,
CUDA_RegCode_r26,
CUDA_RegCode_r27,
CUDA_RegCode_r28,
CUDA_RegCode_r29,
CUDA_RegCode_r30,
CUDA_RegCode_r31,
CUDA_RegCode_r32,
CUDA_RegCode_r33,
CUDA_RegCode_r34,
CUDA_RegCode_r35,
CUDA_RegCode_r36,
CUDA_RegCode_r37,
CUDA_RegCode_r38,
CUDA_RegCode_r39,
CUDA_RegCode_r40,
CUDA_RegCode_r41,
CUDA_RegCode_r42,
CUDA_RegCode_r43,
CUDA_RegCode_r44,
CUDA_RegCode_r45,
CUDA_RegCode_r46,
CUDA_RegCode_r47,
CUDA_RegCode_r48,
CUDA_RegCode_r49,
CUDA_RegCode_r50,
CUDA_RegCode_r51,
CUDA_RegCode_r52,
CUDA_RegCode_r53,
CUDA_RegCode_r54,
CUDA_RegCode_r55,
CUDA_RegCode_r56,
CUDA_RegCode_r57,
CUDA_RegCode_r58,
CUDA_RegCode_r59,
CUDA_RegCode_r60,
CUDA_RegCode_r61,
CUDA_RegCode_r62,
CUDA_RegCode_r63,
CUDA_RegCode_r64,
CUDA_RegCode_r65,
CUDA_RegCode_r66,
CUDA_RegCode_r67,
CUDA_RegCode_r68,
CUDA_RegCode_r69,
CUDA_RegCode_r70,
CUDA_RegCode_r71,
CUDA_RegCode_r72,
CUDA_RegCode_r73,
CUDA_RegCode_r74,
CUDA_RegCode_r75,
CUDA_RegCode_r76,
CUDA_RegCode_r77,
CUDA_RegCode_r78,
CUDA_RegCode_r79,
CUDA_RegCode_r80,
CUDA_RegCode_r81,
CUDA_RegCode_r82,
CUDA_RegCode_r83,
CUDA_RegCode_r84,
CUDA_RegCode_r85,
CUDA_RegCode_r86,
CUDA_RegCode_r87,
CUDA_RegCode_r88,
CUDA_RegCode_r89,
CUDA_RegCode_r90,
CUDA_RegCode_r91,
CUDA_RegCode_r92,
CUDA_RegCode_r93,
CUDA_RegCode_r94,
CUDA_RegCode_r95,
CUDA_RegCode_r96,
CUDA_RegCode_r97,
CUDA_RegCode_r98,
CUDA_RegCode_r99,
CUDA_RegCode_r100,
CUDA_RegCode_r101,
CUDA_RegCode_r102,
CUDA_RegCode_r103,
CUDA_RegCode_r104,
CUDA_RegCode_r105,
CUDA_RegCode_r106,
CUDA_RegCode_r107,
CUDA_RegCode_r108,
CUDA_RegCode_r109,
CUDA_RegCode_r110,
CUDA_RegCode_r111,
CUDA_RegCode_r112,
CUDA_RegCode_r113,
CUDA_RegCode_r114,
CUDA_RegCode_r115,
CUDA_RegCode_r116,
CUDA_RegCode_r117,
CUDA_RegCode_r118,
CUDA_RegCode_r119,
CUDA_RegCode_r120,
CUDA_RegCode_r121,
CUDA_RegCode_r122,
CUDA_RegCode_r123,
CUDA_RegCode_r124,
CUDA_RegCode_r125,
CUDA_RegCode_r126,
CUDA_RegCode_r127,
CUDA_RegCode_rblk0,
CUDA_RegCode_rblk1,
CUDA_RegCode_rblk2,
CUDA_RegCode_rblk3,
CUDA_RegCode_COUNT,
} CUDA_RegCode;

typedef struct CUDA_RegBlock CUDA_RegBlock;
struct CUDA_RegBlock
{
U64 pc;
U64 sp;
U64 param_base;
U64 local_base;
U64 shared_base;
U64 grid_id;
U32 call_depth;
U32 cc;
U32 dev;
U32 sm;
U32 wp;
U32 ln;
CUDA_Dim3 threadIdx;
CUDA_Dim3 blockIdx;
CUDA_Dim3 blockDim;
CUDA_Dim3 gridDim;
U32 exception;
U32 valid;
U32 p[CUDA_PRED_COUNT];
U64 ra[CUDA_MAX_CALL_DEPTH];
U32 r[CUDA_REG_COUNT];
};

C_LINKAGE_BEGIN
extern B8 cuda_reg_code_is_vector_table[159];
extern String8 cuda_reg_code_name_table[159];
extern U8 cuda_reg_code_base_table[159];
extern Rng1U16 cuda_reg_code_rng_table[159];
extern U32 cuda_exception_number_table[29];
extern String8 cuda_exception_display_string_table[29];

C_LINKAGE_END

#endif // CUDA_META_H
