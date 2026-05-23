/*
 * Alofen - AI Framework with Virtual Accelerator
 * Copyright (c) 2026 Alofen Project
 *
 * v0.2.0 - INT8 Quantization + Real-Time Scheduler
 * Target: ultra-low-latency inference on edge AI chips
 */

#ifndef ALOFEN_H
#define ALOFEN_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

/* ============================================================
 *  1. VIRTUAL CHIP - Device Emulator
 *
 *  Emulates an AI accelerator with:
 *    - Multiple compute cores
 *    - Dedicated device memory
 *    - Custom instruction set (ISA)
 *    - Real-time deadline-aware scheduler
 * ============================================================ */

#define ALO_MAX_CORES       8
#define ALO_DEVICE_MEM_MB   256
#define ALO_DEVICE_MEM      (ALO_DEVICE_MEM_MB * 1024 * 1024)
#define ALO_CACHE_LINE      64

/* Instruction Set Architecture (ISA) */
typedef enum {
    ALO_OP_NOP = 0x00,
    /* Arithmetic */
    ALO_OP_ADD = 0x01,
    ALO_OP_SUB = 0x02,
    ALO_OP_MUL = 0x03,
    ALO_OP_DIV = 0x04,
    /* Matrix */
    ALO_OP_MATMUL    = 0x10,
    ALO_OP_TRANSPOSE = 0x11,
    /* Activation */
    ALO_OP_RELU    = 0x20,
    ALO_OP_SIGMOID = 0x21,
    ALO_OP_TANH    = 0x22,
    ALO_OP_SOFTMAX = 0x23,
    /* Reduction */
    ALO_OP_SUM  = 0x30,
    ALO_OP_MEAN = 0x31,
    ALO_OP_MAX  = 0x32,
    /* Memory */
    ALO_OP_LOAD  = 0x40,
    ALO_OP_STORE = 0x41,
    /* Neural Network */
    ALO_OP_CONV2D = 0x50,
    ALO_OP_POOL   = 0x51,
    /* INT8 Quantized ops */
    ALO_OP_QADD    = 0x60,
    ALO_OP_QMUL    = 0x61,
    ALO_OP_QMATMUL = 0x62,
    ALO_OP_QRELU   = 0x63,
} AloOpCode;

/* Single instruction */
typedef struct {
    AloOpCode opcode;
    int       dst;      /* destination register/buffer id */
    int       src1;     /* source 1 */
    int       src2;     /* source 2 */
    float     param;    /* extra parameter */
} AloInstruction;

/* Compute core */
typedef struct {
    int    core_id;
    int    busy;            /* 0 = idle, 1 = busy */
    long   ops_executed;
    double utilization;     /* fraction [0,1] */
} AloCore;

/* Profiler stats */
typedef struct {
    long   total_ops;
    long   total_mem_bytes;
    double total_time_ms;
    long   cache_hits;
    long   cache_misses;
    /* Real-time stats */
    double worst_latency_us;
    double avg_latency_us;
    long   deadlines_met;
    long   deadlines_missed;
} AloProfileStats;

/* ============================================================
 *  Real-Time Scheduler
 *
 *  For hard-real-time inference (e.g. missile guidance at 1km/s
 *  needs <100us decision cycles). Each inference task has a
 *  deadline; the scheduler tracks WCET and deadline compliance.
 * ============================================================ */

typedef enum {
    ALO_SCHED_FIFO = 0,         /* first-in first-out */
    ALO_SCHED_EDF  = 1,         /* earliest deadline first */
    ALO_SCHED_FIXED_PRIORITY = 2,
} AloSchedPolicy;

typedef enum {
    ALO_TASK_PENDING  = 0,
    ALO_TASK_RUNNING  = 1,
    ALO_TASK_DONE     = 2,
    ALO_TASK_MISSED   = 3,      /* deadline missed */
} AloTaskStatus;

#define ALO_MAX_TASKS 64

typedef struct {
    int           task_id;
    AloTaskStatus status;
    int           priority;          /* lower = higher priority */
    double        deadline_us;       /* hard deadline in microseconds */
    double        submitted_us;      /* submission timestamp */
    double        started_us;        /* execution start */
    double        finished_us;       /* execution end */
    double        latency_us;        /* finished - submitted */
    AloInstruction* program;
    int           num_instructions;
} AloTask;

typedef struct {
    AloSchedPolicy policy;
    AloTask        queue[ALO_MAX_TASKS];
    int            queue_size;
    int            next_task_id;
    double         clock_us;         /* virtual clock in microseconds */
} AloScheduler;

/* Virtual Device */
typedef struct {
    char           name[64];
    int            num_cores;
    AloCore        cores[ALO_MAX_CORES];
    char*          device_memory;
    size_t         mem_size;
    size_t         mem_used;
    int            initialized;
    AloProfileStats stats;
    AloScheduler   scheduler;
} AloDevice;


/* ============================================================
 *  2. TENSOR
 * ============================================================ */

#define ALO_MAX_DIMS 8

typedef enum {
    ALO_FLOAT32 = 0,
    ALO_FLOAT16 = 1,
    ALO_INT32   = 2,
    ALO_INT8    = 3,
} AloDtype;

typedef enum {
    ALO_CPU    = 0,
    ALO_DEVICE = 1,
} AloBackend;

/* Autograd node */
typedef struct AloTensor AloTensor;

typedef struct {
    AloOpCode   op;
    AloTensor*  inputs[4];
    int         num_inputs;
} AloGradNode;

/* Quantization parameters (for INT8) */
typedef struct {
    float scale;       /* float_val = (int8_val - zero_point) * scale */
    int   zero_point;
    float min_val;     /* calibration range */
    float max_val;
} AloQuantParams;

struct AloTensor {
    float*        data;       /* float32 storage */
    int8_t*       data_int8;  /* INT8 quantized storage */
    float*        grad;
    int           shape[ALO_MAX_DIMS];
    int           strides[ALO_MAX_DIMS];
    int           ndim;
    size_t        size;       /* total number of elements */
    AloDtype      dtype;
    AloBackend    backend;
    int           requires_grad;
    AloGradNode*  grad_node;
    int           ref_count;
    AloQuantParams qparams;   /* quantization parameters */
};


/* ============================================================
 *  3. API FUNCTIONS
 * ============================================================ */

/* --- Device --- */
AloDevice*  alo_device_create(const char* name, int num_cores);
void        alo_device_destroy(AloDevice* dev);
void        alo_device_reset_stats(AloDevice* dev);
void        alo_device_print_info(AloDevice* dev);
int         alo_device_execute(AloDevice* dev, AloInstruction* prog, int num_instr);

/* --- Real-Time Scheduler --- */
void        alo_sched_init(AloDevice* dev, AloSchedPolicy policy);
int         alo_sched_submit(AloDevice* dev, AloInstruction* prog, int num_instr,
                             double deadline_us, int priority);
int         alo_sched_run(AloDevice* dev);
void        alo_sched_print_report(AloDevice* dev);

/* --- Tensor creation --- */
AloTensor*  alo_tensor_create(int* shape, int ndim, AloDtype dtype);
AloTensor*  alo_tensor_zeros(int* shape, int ndim);
AloTensor*  alo_tensor_ones(int* shape, int ndim);
AloTensor*  alo_tensor_rand(int* shape, int ndim);
AloTensor*  alo_tensor_from_data(float* data, int* shape, int ndim);
void        alo_tensor_free(AloTensor* t);
AloTensor*  alo_tensor_clone(AloTensor* t);

/* --- Tensor info --- */
void        alo_tensor_print(AloTensor* t, const char* name);
size_t      alo_tensor_nbytes(AloTensor* t);

/* --- Arithmetic ops (element-wise) --- */
AloTensor*  alo_add(AloTensor* a, AloTensor* b);
AloTensor*  alo_sub(AloTensor* a, AloTensor* b);
AloTensor*  alo_mul(AloTensor* a, AloTensor* b);
AloTensor*  alo_div_tensor(AloTensor* a, AloTensor* b);
AloTensor*  alo_scalar_mul(AloTensor* a, float scalar);

/* --- Matrix ops --- */
AloTensor*  alo_matmul(AloTensor* a, AloTensor* b);
AloTensor*  alo_transpose(AloTensor* a);

/* --- Activation functions --- */
AloTensor*  alo_relu(AloTensor* a);
AloTensor*  alo_sigmoid(AloTensor* a);
AloTensor*  alo_tanh_act(AloTensor* a);
AloTensor*  alo_softmax(AloTensor* a, int axis);

/* --- Reduction --- */
float       alo_sum(AloTensor* a);
float       alo_mean(AloTensor* a);
float       alo_max_val(AloTensor* a);

/* --- Loss functions --- */
AloTensor*  alo_mse_loss(AloTensor* pred, AloTensor* target);
AloTensor*  alo_cross_entropy_loss(AloTensor* pred, AloTensor* target);

/* --- Autograd --- */
void        alo_backward(AloTensor* loss);
void        alo_zero_grad(AloTensor* t);

/* --- Neural Network layers (functional) --- */
AloTensor*  alo_linear(AloTensor* input, AloTensor* weight, AloTensor* bias);

/* --- Optimizer --- */
typedef struct {
    AloTensor** params;
    int         num_params;
    float       lr;
    float       momentum;
    float**     velocity;
} AloSGD;

AloSGD*     alo_sgd_create(AloTensor** params, int num_params, float lr, float momentum);
void        alo_sgd_step(AloSGD* opt);
void        alo_sgd_free(AloSGD* opt);

/* --- INT8 Quantization --- */
AloQuantParams alo_calibrate(AloTensor* t);
AloTensor*     alo_quantize(AloTensor* t, AloQuantParams* qp);
AloTensor*     alo_dequantize(AloTensor* t);
AloTensor*     alo_matmul_int8(AloTensor* a, AloTensor* b);
AloTensor*     alo_relu_int8(AloTensor* a);
AloTensor*     alo_linear_int8(AloTensor* input, AloTensor* weight, AloTensor* bias);
float          alo_quantize_error(AloTensor* original, AloTensor* quantized);

/* --- Profiler --- */
AloProfileStats alo_get_profile(AloDevice* dev);
void            alo_print_profile(AloDevice* dev);

#endif /* ALOFEN_H */
