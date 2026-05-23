/*
 * Alofen - AI Framework with Virtual Accelerator
 * Copyright (c) 2026 Alofen Project
 *
 * v0.4.1 - MISRA-C 2012 hardened, safety layer, error codes, playground
 * Target: run real CNN models on Viettel edge AI chips (32nm, 2027)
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
 * ============================================================ */

#define ALO_MAX_CORES       8
#define ALO_DEVICE_MEM_MB   256
#define ALO_DEVICE_MEM      (ALO_DEVICE_MEM_MB * 1024 * 1024)
#define ALO_CACHE_LINE      64

typedef enum {
    ALO_OP_NOP = 0x00,
    ALO_OP_ADD = 0x01, ALO_OP_SUB = 0x02,
    ALO_OP_MUL = 0x03, ALO_OP_DIV = 0x04,
    ALO_OP_MATMUL = 0x10, ALO_OP_TRANSPOSE = 0x11,
    ALO_OP_RELU = 0x20, ALO_OP_SIGMOID = 0x21,
    ALO_OP_TANH = 0x22, ALO_OP_SOFTMAX = 0x23,
    ALO_OP_SUM = 0x30, ALO_OP_MEAN = 0x31, ALO_OP_MAX = 0x32,
    ALO_OP_LOAD = 0x40, ALO_OP_STORE = 0x41,
    ALO_OP_CONV2D = 0x50, ALO_OP_POOL = 0x51,
    ALO_OP_QADD = 0x60, ALO_OP_QMUL = 0x61,
    ALO_OP_QMATMUL = 0x62, ALO_OP_QRELU = 0x63,
    /* v0.3 new ops */
    ALO_OP_BATCHNORM = 0x70,
    ALO_OP_CONCAT = 0x71,
    ALO_OP_RESHAPE = 0x72,
    ALO_OP_GLOBAL_AVGPOOL = 0x73,
} AloOpCode;

typedef struct {
    AloOpCode opcode;
    int dst, src1, src2;
    float param;
} AloInstruction;

typedef struct {
    int core_id, busy;
    long ops_executed;
    double utilization;
} AloCore;

typedef struct {
    long   total_ops, total_mem_bytes;
    double total_time_ms;
    long   cache_hits, cache_misses;
    double worst_latency_us, avg_latency_us;
    long   deadlines_met, deadlines_missed;
} AloProfileStats;

typedef enum {
    ALO_SCHED_FIFO = 0, ALO_SCHED_EDF = 1, ALO_SCHED_FIXED_PRIORITY = 2,
} AloSchedPolicy;

typedef enum {
    ALO_TASK_PENDING = 0, ALO_TASK_RUNNING = 1,
    ALO_TASK_DONE = 2, ALO_TASK_MISSED = 3,
} AloTaskStatus;

#define ALO_MAX_TASKS 64

typedef struct {
    int task_id;
    AloTaskStatus status;
    int priority;
    double deadline_us, submitted_us, started_us, finished_us, latency_us;
    AloInstruction* program;
    int num_instructions;
} AloTask;

typedef struct {
    AloSchedPolicy policy;
    AloTask queue[ALO_MAX_TASKS];
    int queue_size, next_task_id;
    double clock_us;
} AloScheduler;

typedef struct {
    char name[64];
    int num_cores;
    AloCore cores[ALO_MAX_CORES];
    char* device_memory;
    size_t mem_size, mem_used;
    int initialized;
    AloProfileStats stats;
    AloScheduler scheduler;
} AloDevice;

/* ============================================================
 *  2. TENSOR
 * ============================================================ */

#define ALO_MAX_DIMS 8

typedef enum { ALO_FLOAT32=0, ALO_FLOAT16=1, ALO_INT32=2, ALO_INT8=3 } AloDtype;
typedef enum { ALO_CPU=0, ALO_DEVICE=1 } AloBackend;

typedef struct AloTensor AloTensor;

typedef struct {
    AloOpCode op;
    AloTensor* inputs[4];
    int num_inputs;
} AloGradNode;

typedef struct {
    float scale;
    int zero_point;
    float min_val, max_val;
} AloQuantParams;

struct AloTensor {
    float*        data;
    int8_t*       data_int8;
    float*        grad;
    int           shape[ALO_MAX_DIMS];
    int           strides[ALO_MAX_DIMS];
    int           ndim;
    size_t        size;
    AloDtype      dtype;
    AloBackend    backend;
    int           requires_grad;
    AloGradNode*  grad_node;
    int           ref_count;
    AloQuantParams qparams;
};

/* ============================================================
 *  3. MEMORY POOL (zero-alloc inference)
 *
 *  Pre-allocate a large buffer at init time.
 *  During inference, tensors are carved from the pool
 *  with zero malloc calls — critical for real-time.
 * ============================================================ */

#define ALO_POOL_DEFAULT_MB 64

typedef struct {
    char*   buffer;
    size_t  capacity;
    size_t  offset;     /* next free byte */
    size_t  peak_usage;
} AloMemPool;

AloMemPool* alo_pool_create(size_t capacity_bytes);
void        alo_pool_destroy(AloMemPool* pool);
void*       alo_pool_alloc(AloMemPool* pool, size_t bytes);
void        alo_pool_reset(AloMemPool* pool); /* reset for next inference */
void        alo_pool_print(AloMemPool* pool);

/* ============================================================
 *  4. COMPUTATION GRAPH (for ONNX model execution)
 *
 *  A model is a graph of nodes. Each node is an operation
 *  with input/output tensor references.
 * ============================================================ */

#define ALO_MAX_GRAPH_NODES 256
#define ALO_MAX_NODE_IO     8
#define ALO_MAX_TENSORS     512

typedef enum {
    ALO_NODE_CONV2D = 0,
    ALO_NODE_RELU,
    ALO_NODE_MAXPOOL,
    ALO_NODE_AVGPOOL,
    ALO_NODE_GLOBAL_AVGPOOL,
    ALO_NODE_BATCHNORM,
    ALO_NODE_LINEAR,       /* Gemm */
    ALO_NODE_ADD,
    ALO_NODE_MATMUL,
    ALO_NODE_RESHAPE,
    ALO_NODE_FLATTEN,
    ALO_NODE_CONCAT,
    ALO_NODE_SOFTMAX,
    ALO_NODE_SIGMOID,
    ALO_NODE_TANH,
    ALO_NODE_TRANSPOSE,
    ALO_NODE_CLIP,         /* min/max clamp, used for Relu6 */
    ALO_NODE_MUL,
    ALO_NODE_DIV,
    ALO_NODE_PAD,
    ALO_NODE_UPSAMPLE,
    ALO_NODE_UNKNOWN,
} AloNodeType;

typedef struct {
    AloNodeType type;
    char name[64];
    int input_ids[ALO_MAX_NODE_IO];
    int output_ids[ALO_MAX_NODE_IO];
    int num_inputs, num_outputs;

    /* Conv2D / Pool attributes */
    int kernel_h, kernel_w;
    int stride_h, stride_w;
    int pad_h, pad_w;
    int groups;            /* for depthwise conv: groups = in_channels */
    int out_channels;

    /* BatchNorm epsilon */
    float epsilon;

    /* Concat axis */
    int axis;

    /* Reshape target shape */
    int target_shape[ALO_MAX_DIMS];
    int target_ndim;

    /* Clip min/max */
    float clip_min, clip_max;

    /* Fused post-op (set by optimizer) */
    int fused_relu;    /* 1 = fuse ReLU after this op */
    int fused_clip;    /* 1 = fuse Clip after this op */
    float fused_clip_min, fused_clip_max;

    /* Gemm transB */
    int transB;

    /* Marked dead by optimizer */
    int dead;
} AloGraphNode;

typedef struct {
    /* Nodes */
    AloGraphNode nodes[ALO_MAX_GRAPH_NODES];
    int          num_nodes;

    /* Tensor storage (weights + intermediate activations) */
    AloTensor*   tensors[ALO_MAX_TENSORS];
    char         tensor_names[ALO_MAX_TENSORS][64];
    int          num_tensors;

    /* I/O mapping */
    int          input_ids[8];
    int          output_ids[8];
    int          num_inputs, num_outputs;

    /* Memory pool for activations */
    AloMemPool*  pool;

    /* Optimization stats */
    int          opt_nodes_fused;
    int          opt_nodes_eliminated;
} AloGraph;

AloGraph*   alo_graph_create(void);
void        alo_graph_destroy(AloGraph* g);
int         alo_graph_add_tensor(AloGraph* g, const char* name, AloTensor* t);
int         alo_graph_find_tensor(AloGraph* g, const char* name);
int         alo_graph_add_node(AloGraph* g, AloGraphNode* node);
AloTensor*  alo_graph_run(AloGraph* g, AloTensor* input);
void        alo_graph_print(AloGraph* g);

/* --- Graph optimizer --- */
int         alo_graph_optimize(AloGraph* g);  /* run all passes */
int         alo_opt_fuse_conv_bn(AloGraph* g);
int         alo_opt_fuse_activation(AloGraph* g);
int         alo_opt_constant_fold(AloGraph* g);
int         alo_opt_dead_node_elim(AloGraph* g);

/* ============================================================
 *  5. API FUNCTIONS
 * ============================================================ */

/* --- Device --- */
AloDevice*  alo_device_create(const char* name, int num_cores);
void        alo_device_destroy(AloDevice* dev);
void        alo_device_reset_stats(AloDevice* dev);
void        alo_device_print_info(AloDevice* dev);
int         alo_device_execute(AloDevice* dev, AloInstruction* prog, int num_instr);

/* --- Scheduler --- */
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
void        alo_tensor_print(AloTensor* t, const char* name);
size_t      alo_tensor_nbytes(AloTensor* t);

/* --- Element-wise --- */
AloTensor*  alo_add(AloTensor* a, AloTensor* b);
AloTensor*  alo_sub(AloTensor* a, AloTensor* b);
AloTensor*  alo_mul(AloTensor* a, AloTensor* b);
AloTensor*  alo_div_tensor(AloTensor* a, AloTensor* b);
AloTensor*  alo_scalar_mul(AloTensor* a, float scalar);

/* --- Matrix --- */
AloTensor*  alo_matmul(AloTensor* a, AloTensor* b);
AloTensor*  alo_transpose(AloTensor* a);

/* --- Activations --- */
AloTensor*  alo_relu(AloTensor* a);
AloTensor*  alo_sigmoid(AloTensor* a);
AloTensor*  alo_tanh_act(AloTensor* a);
AloTensor*  alo_softmax(AloTensor* a, int axis);
AloTensor*  alo_clip(AloTensor* a, float min_val, float max_val);

/* --- Reductions --- */
float       alo_sum(AloTensor* a);
float       alo_mean(AloTensor* a);
float       alo_max_val(AloTensor* a);

/* --- Loss --- */
AloTensor*  alo_mse_loss(AloTensor* pred, AloTensor* target);
AloTensor*  alo_cross_entropy_loss(AloTensor* pred, AloTensor* target);

/* --- Autograd --- */
void        alo_backward(AloTensor* loss);
void        alo_zero_grad(AloTensor* t);

/* --- NN layers (functional) --- */
AloTensor*  alo_linear(AloTensor* input, AloTensor* weight, AloTensor* bias);

/* Conv2D: input [N,C,H,W], weight [OC,IC,KH,KW], bias [OC] or NULL
   Returns output [N,OC,OH,OW] */
AloTensor*  alo_conv2d(AloTensor* input, AloTensor* weight, AloTensor* bias,
                       int stride_h, int stride_w, int pad_h, int pad_w, int groups);

/* Conv2D with fused post-ops (set by graph optimizer) */
AloTensor*  alo_conv2d_fused(AloTensor* input, AloTensor* weight, AloTensor* bias,
                             int stride_h, int stride_w, int pad_h, int pad_w,
                             int groups, int fuse_relu, int fuse_clip,
                             float clip_min, float clip_max);

/* MaxPool2D: input [N,C,H,W] -> output [N,C,OH,OW] */
AloTensor*  alo_maxpool2d(AloTensor* input, int kernel_h, int kernel_w,
                          int stride_h, int stride_w, int pad_h, int pad_w);

/* AvgPool2D */
AloTensor*  alo_avgpool2d(AloTensor* input, int kernel_h, int kernel_w,
                          int stride_h, int stride_w, int pad_h, int pad_w);

/* GlobalAvgPool: [N,C,H,W] -> [N,C,1,1] */
AloTensor*  alo_global_avgpool(AloTensor* input);

/* BatchNorm: input [N,C,H,W], gamma/beta/mean/var [C] */
AloTensor*  alo_batchnorm(AloTensor* input, AloTensor* gamma, AloTensor* beta,
                          AloTensor* running_mean, AloTensor* running_var, float epsilon);

/* Reshape / Flatten */
AloTensor*  alo_reshape(AloTensor* input, int* new_shape, int new_ndim);
AloTensor*  alo_flatten(AloTensor* input, int start_dim);

/* Concat along axis */
AloTensor*  alo_concat(AloTensor** inputs, int num_inputs, int axis);

/* --- Optimizer --- */
typedef struct {
    AloTensor** params;
    int num_params;
    float lr, momentum;
    float** velocity;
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

/* --- ONNX loader (reads .onnx protobuf files) --- */
AloGraph*   alo_load_onnx(const char* filepath);

/* --- Model Encryption (AES-128-CBC) --- */
uint8_t*    alo_encrypt_model(AloGraph* g, const uint8_t key[16],
                               const uint8_t iv[16], size_t* out_size);
int         alo_decrypt_model(AloGraph* g, const uint8_t* blob, size_t blob_size,
                               const uint8_t key[16]);
int         alo_save_encrypted(AloGraph* g, const char* filepath,
                                const uint8_t key[16], const uint8_t iv[16]);
int         alo_load_encrypted(AloGraph* g, const char* filepath,
                                const uint8_t key[16]);

/* --- Safety & Diagnostics (v0.4) --- */
size_t      alo_calc_size_safe(const int* shape, int ndim);
/* These return AloStatus (defined in alofen_safety.h) which is int-compatible */
int         alo_validate_tensor(const AloTensor* t);
int         alo_validate_same_shape(const AloTensor* a, const AloTensor* b);
int         alo_validate_4d(const AloTensor* t);
int         alo_validate_graph(const AloGraph* g);
int         alo_validate_pool(const AloMemPool* pool);
void        alo_print_diagnostics(void);

#endif /* ALOFEN_H */
