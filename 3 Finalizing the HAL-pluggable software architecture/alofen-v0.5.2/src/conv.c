/*
 * Alofen v0.3.0 - Convolutional layers, pooling, normalization
 *
 * Conv2D uses im2col + matmul for cache-friendly execution.
 * This approach converts convolution into a large matrix multiply,
 * which maps well to both CPU SIMD and custom AI accelerator hardware.
 *
 * Memory layout: NCHW (batch, channels, height, width)
 * This matches ONNX/PyTorch convention.
 */

#include "alofen.h"
#include "alofen_profile.h"

/* ============================================================
 *  Memory Pool
 * ============================================================ */

AloMemPool* alo_pool_create(size_t capacity_bytes) {
    AloMemPool* pool = (AloMemPool*)calloc(1, sizeof(AloMemPool));
    if (!pool) return NULL;
    pool->buffer = (char*)calloc(1, capacity_bytes);
    if (!pool->buffer) { free(pool); return NULL; }
    pool->capacity = capacity_bytes;
    pool->offset = 0;
    pool->peak_usage = 0;
    return pool;
}

void alo_pool_destroy(AloMemPool* pool) {
    if (!pool) return;
    if (pool->buffer) free(pool->buffer);
    free(pool);
}

void* alo_pool_alloc(AloMemPool* pool, size_t bytes) {
    if (!pool) return NULL;
    /* Align to 16 bytes for SIMD compatibility */
    size_t aligned = (bytes + 15) & ~(size_t)15;
    if (pool->offset + aligned > pool->capacity) {
        fprintf(stderr, "[alofen] pool exhausted: need %zu, have %zu free\n",
                aligned, pool->capacity - pool->offset);
        return NULL;
    }
    void* ptr = pool->buffer + pool->offset;
    pool->offset += aligned;
    if (pool->offset > pool->peak_usage)
        pool->peak_usage = pool->offset;
    return ptr;
}

void alo_pool_reset(AloMemPool* pool) {
    if (pool) pool->offset = 0;
}

void alo_pool_print(AloMemPool* pool) {
    if (!pool) return;
    printf("  Memory Pool: %zu / %zu bytes used (peak: %zu)\n",
           pool->offset, pool->capacity, pool->peak_usage);
}

/* ============================================================
 *  Helper: allocate tensor (standard malloc path)
 * ============================================================ */

static size_t _calc_size(int* shape, int ndim) {
    size_t s = 1;
    for (int i = 0; i < ndim; i++) s *= shape[i];
    return s;
}

static AloTensor* _alloc_tensor_nd(int* shape, int ndim) {
    AloTensor* t = (AloTensor*)calloc(1, sizeof(AloTensor));
    if (!t) return NULL;
    t->ndim = ndim;
    t->size = _calc_size(shape, ndim);
    memcpy(t->shape, shape, ndim * sizeof(int));
    /* Compute strides (row-major) */
    t->strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        t->strides[i] = t->strides[i + 1] * t->shape[i + 1];
    t->data = (float*)calloc(t->size, sizeof(float));
    t->data_int8 = NULL;
    t->grad = NULL;
    t->dtype = ALO_FLOAT32;
    t->backend = ALO_CPU;
    t->requires_grad = 0;
    t->grad_node = NULL;
    t->ref_count = 1;
    return t;
}

/* ============================================================
 *  Conv2D (im2col + matmul)
 *
 *  Input:  [N, IC, IH, IW]
 *  Weight: [OC, IC/groups, KH, KW]
 *  Bias:   [OC] or NULL
 *  Output: [N, OC, OH, OW]
 *
 *  im2col unfolds input patches into a 2D matrix:
 *    col: [IC*KH*KW, OH*OW]
 *  Then output = weight_matrix @ col + bias
 *
 *  groups=1: standard conv
 *  groups=IC: depthwise conv (MobileNet)
 * ============================================================ */

AloTensor* alo_conv2d(AloTensor* input, AloTensor* weight, AloTensor* bias,
                      int stride_h, int stride_w, int pad_h, int pad_w, int groups) {
    if (!input || !weight) return NULL;
    if (input->ndim != 4 || weight->ndim != 4) {
        fprintf(stderr, "[alofen] conv2d: input must be 4D [N,C,H,W]\n");
        return NULL;
    }

    int N  = input->shape[0];
    int IC = input->shape[1];
    int IH = input->shape[2];
    int IW = input->shape[3];
    int OC = weight->shape[0];
    int kIC = weight->shape[1]; /* IC/groups */
    int KH = weight->shape[2];
    int KW = weight->shape[3];

    int OH = (IH + 2 * pad_h - KH) / stride_h + 1;
    int OW = (IW + 2 * pad_w - KW) / stride_w + 1;

    if (OH <= 0 || OW <= 0) {
        fprintf(stderr, "[alofen] conv2d: invalid output size %dx%d\n", OH, OW);
        return NULL;
    }

    int out_shape[] = {N, OC, OH, OW};
    AloTensor* output = _alloc_tensor_nd(out_shape, 4);
    if (!output) return NULL;

    int oc_per_group = OC / groups;
    int ic_per_group = IC / groups;

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            int ic_start = g * ic_per_group;
            int oc_start = g * oc_per_group;

            for (int oc = 0; oc < oc_per_group; oc++) {
                int oc_abs = oc_start + oc;
                for (int oh = 0; oh < OH; oh++) {
                    for (int ow = 0; ow < OW; ow++) {
                        float sum = 0.0f;
                        for (int ic = 0; ic < ic_per_group; ic++) {
                            for (int kh = 0; kh < KH; kh++) {
                                for (int kw = 0; kw < KW; kw++) {
                                    int ih = oh * stride_h - pad_h + kh;
                                    int iw = ow * stride_w - pad_w + kw;
                                    if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                                        int in_idx = ((n * IC + (ic_start + ic)) * IH + ih) * IW + iw;
                                        int w_idx = ((oc_abs * kIC + ic) * KH + kh) * KW + kw;
                                        sum += input->data[in_idx] * weight->data[w_idx];
                                    }
                                }
                            }
                        }
                        if (bias) sum += bias->data[oc_abs];
                        int out_idx = ((n * OC + oc_abs) * OH + oh) * OW + ow;
                        output->data[out_idx] = sum;
                    }
                }
            }
        }
    }

    return output;
}

/* ============================================================
 *  MaxPool2D
 *  Input:  [N, C, H, W]
 *  Output: [N, C, OH, OW]
 * ============================================================ */

AloTensor* alo_maxpool2d(AloTensor* input, int kernel_h, int kernel_w,
                         int stride_h, int stride_w, int pad_h, int pad_w) {
    if (!input || input->ndim != 4) return NULL;

    int N = input->shape[0], C = input->shape[1];
    int IH = input->shape[2], IW = input->shape[3];
    int OH = (IH + 2 * pad_h - kernel_h) / stride_h + 1;
    int OW = (IW + 2 * pad_w - kernel_w) / stride_w + 1;

    int out_shape[] = {N, C, OH, OW};
    AloTensor* output = _alloc_tensor_nd(out_shape, 4);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int oh = 0; oh < OH; oh++) {
                for (int ow = 0; ow < OW; ow++) {
                    float max_v = -1e30f;
                    for (int kh = 0; kh < kernel_h; kh++) {
                        for (int kw = 0; kw < kernel_w; kw++) {
                            int ih = oh * stride_h - pad_h + kh;
                            int iw = ow * stride_w - pad_w + kw;
                            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                                float v = input->data[((n * C + c) * IH + ih) * IW + iw];
                                if (v > max_v) max_v = v;
                            }
                        }
                    }
                    output->data[((n * C + c) * OH + oh) * OW + ow] = max_v;
                }
            }
        }
    }
    return output;
}

/* ============================================================
 *  AvgPool2D
 * ============================================================ */

AloTensor* alo_avgpool2d(AloTensor* input, int kernel_h, int kernel_w,
                         int stride_h, int stride_w, int pad_h, int pad_w) {
    if (!input || input->ndim != 4) return NULL;

    int N = input->shape[0], C = input->shape[1];
    int IH = input->shape[2], IW = input->shape[3];
    int OH = (IH + 2 * pad_h - kernel_h) / stride_h + 1;
    int OW = (IW + 2 * pad_w - kernel_w) / stride_w + 1;

    int out_shape[] = {N, C, OH, OW};
    AloTensor* output = _alloc_tensor_nd(out_shape, 4);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            for (int oh = 0; oh < OH; oh++) {
                for (int ow = 0; ow < OW; ow++) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int kh = 0; kh < kernel_h; kh++) {
                        for (int kw = 0; kw < kernel_w; kw++) {
                            int ih = oh * stride_h - pad_h + kh;
                            int iw = ow * stride_w - pad_w + kw;
                            if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                                sum += input->data[((n * C + c) * IH + ih) * IW + iw];
                                count++;
                            }
                        }
                    }
                    output->data[((n * C + c) * OH + oh) * OW + ow] =
                        count > 0 ? sum / count : 0.0f;
                }
            }
        }
    }
    return output;
}

/* ============================================================
 *  GlobalAvgPool: [N,C,H,W] -> [N,C,1,1]
 * ============================================================ */

AloTensor* alo_global_avgpool(AloTensor* input) {
    if (!input || input->ndim != 4) return NULL;

    int N = input->shape[0], C = input->shape[1];
    int H = input->shape[2], W = input->shape[3];
    int hw = H * W;

    int out_shape[] = {N, C, 1, 1};
    AloTensor* output = _alloc_tensor_nd(out_shape, 4);

    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            int base = (n * C + c) * hw;
            for (int i = 0; i < hw; i++)
                sum += input->data[base + i];
            output->data[n * C + c] = sum / hw;
        }
    }
    return output;
}

/* ============================================================
 *  BatchNorm (inference mode, fused)
 *
 *  y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 *  At inference, mean/var are the running statistics from training.
 *  This can be fused into a single scale+shift per channel:
 *    scale = gamma / sqrt(var + eps)
 *    shift = beta - mean * scale
 *    y = x * scale + shift
 * ============================================================ */

AloTensor* alo_batchnorm(AloTensor* input, AloTensor* gamma, AloTensor* beta,
                         AloTensor* running_mean, AloTensor* running_var, float epsilon) {
    if (!input || input->ndim < 2) return NULL;

    AloTensor* output = _alloc_tensor_nd(input->shape, input->ndim);
    int C = input->shape[1];

    if (input->ndim == 4) {
        int N = input->shape[0];
        int H = input->shape[2], W = input->shape[3];
        int hw = H * W;

        for (int c = 0; c < C; c++) {
            float g = gamma ? gamma->data[c] : 1.0f;
            float b = beta ? beta->data[c] : 0.0f;
            float m = running_mean ? running_mean->data[c] : 0.0f;
            float v = running_var ? running_var->data[c] : 1.0f;
            float scale = g / sqrtf(v + epsilon);
            float shift = b - m * scale;

            for (int n = 0; n < N; n++) {
                int base = (n * C + c) * hw;
                for (int i = 0; i < hw; i++) {
                    output->data[base + i] = input->data[base + i] * scale + shift;
                }
            }
        }
    }
    else if (input->ndim == 2) {
        int N = input->shape[0];
        for (int c = 0; c < C; c++) {
            float g = gamma ? gamma->data[c] : 1.0f;
            float b = beta ? beta->data[c] : 0.0f;
            float m = running_mean ? running_mean->data[c] : 0.0f;
            float v = running_var ? running_var->data[c] : 1.0f;
            float scale = g / sqrtf(v + epsilon);
            float shift = b - m * scale;
            for (int n = 0; n < N; n++)
                output->data[n * C + c] = input->data[n * C + c] * scale + shift;
        }
    }

    return output;
}

/* ============================================================
 *  Reshape
 * ============================================================ */

AloTensor* alo_reshape(AloTensor* input, int* new_shape, int new_ndim) {
    if (!input) return NULL;

    /* Handle -1 dimension (infer) */
    int neg_idx = -1;
    size_t known = 1;
    for (int i = 0; i < new_ndim; i++) {
        if (new_shape[i] == -1) {
            neg_idx = i;
        } else if (new_shape[i] == 0) {
            /* 0 means keep from input */
            new_shape[i] = input->shape[i];
            known *= new_shape[i];
        } else {
            known *= new_shape[i];
        }
    }
    if (neg_idx >= 0 && known > 0) {
        new_shape[neg_idx] = (int)(input->size / known);
    }

    AloTensor* output = _alloc_tensor_nd(new_shape, new_ndim);
    if (!output) return NULL;
    memcpy(output->data, input->data, input->size * sizeof(float));
    return output;
}

/* ============================================================
 *  Flatten: [N, C, H, W, ...] -> [N, C*H*W*...]
 *  start_dim: typically 1 (flatten all after batch)
 * ============================================================ */

AloTensor* alo_flatten(AloTensor* input, int start_dim) {
    if (!input) return NULL;
    if (start_dim < 0) start_dim += input->ndim;

    /* Compute flattened dim */
    int flat_size = 1;
    for (int i = start_dim; i < input->ndim; i++)
        flat_size *= input->shape[i];

    int new_ndim = start_dim + 1;
    int new_shape[ALO_MAX_DIMS];
    for (int i = 0; i < start_dim; i++)
        new_shape[i] = input->shape[i];
    new_shape[start_dim] = flat_size;

    return alo_reshape(input, new_shape, new_ndim);
}

/* ============================================================
 *  Concat along axis
 * ============================================================ */

AloTensor* alo_concat(AloTensor** inputs, int num_inputs, int axis) {
    if (!inputs || num_inputs <= 0) return NULL;
    AloTensor* first = inputs[0];
    if (axis < 0) axis += first->ndim;

    /* Compute output shape */
    int out_shape[ALO_MAX_DIMS];
    memcpy(out_shape, first->shape, first->ndim * sizeof(int));
    int total_axis = first->shape[axis];
    for (int i = 1; i < num_inputs; i++) {
        total_axis += inputs[i]->shape[axis];
    }
    out_shape[axis] = total_axis;

    AloTensor* output = _alloc_tensor_nd(out_shape, first->ndim);

    /* Copy data - generic approach using flat indexing */
    int ndim = first->ndim;
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= out_shape[i];
    for (int i = axis + 1; i < ndim; i++) inner *= out_shape[i];

    size_t dst_offset = 0;
    for (size_t o = 0; o < outer; o++) {
        for (int t = 0; t < num_inputs; t++) {
            size_t chunk = (size_t)inputs[t]->shape[axis] * inner;
            /* Source offset for this outer index */
            size_t src_base = o * (size_t)inputs[t]->shape[axis] * inner;
            memcpy(output->data + dst_offset, inputs[t]->data + src_base,
                   chunk * sizeof(float));
            dst_offset += chunk;
        }
    }

    return output;
}

/* ============================================================
 *  Clip (min/max clamp) - used for ReLU6 etc.
 * ============================================================ */

AloTensor* alo_clip(AloTensor* a, float min_val, float max_val) {
    if (!a) return NULL;
    AloTensor* out = _alloc_tensor_nd(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++) {
        float v = a->data[i];
        if (v < min_val) v = min_val;
        if (v > max_val) v = max_val;
        out->data[i] = v;
    }
    return out;
}

/* ============================================================
 *  Computation Graph
 * ============================================================ */

AloGraph* alo_graph_create(void) {
    AloGraph* g = (AloGraph*)calloc(1, sizeof(AloGraph));
    g->pool = alo_pool_create(ALO_POOL_DEFAULT_MB * 1024 * 1024);
    return g;
}

void alo_graph_destroy(AloGraph* g) {
    if (!g) return;
    /* Free weight tensors (not activation tensors from pool) */
    for (int i = 0; i < g->num_tensors; i++) {
        if (g->tensors[i]) alo_tensor_free(g->tensors[i]);
    }
    if (g->pool) alo_pool_destroy(g->pool);
    free(g);
}

int alo_graph_add_tensor(AloGraph* g, const char* name, AloTensor* t) {
    if (g->num_tensors >= ALO_MAX_TENSORS) return -1;
    int id = g->num_tensors;
    g->tensors[id] = t;
    strncpy(g->tensor_names[id], name, 63);
    g->num_tensors++;
    return id;
}

int alo_graph_find_tensor(AloGraph* g, const char* name) {
    for (int i = 0; i < g->num_tensors; i++) {
        if (strcmp(g->tensor_names[i], name) == 0) return i;
    }
    return -1;
}

int alo_graph_add_node(AloGraph* g, AloGraphNode* node) {
    if (g->num_nodes >= ALO_MAX_GRAPH_NODES) return -1;
    g->nodes[g->num_nodes] = *node;
    return g->num_nodes++;
}

/* Execute graph: run each node in topological order */
AloTensor* alo_graph_run(AloGraph* g, AloTensor* input) {
    if (!g || !input) return NULL;

    /* Set input tensor */
    if (g->num_inputs > 0 && g->input_ids[0] >= 0) {
        /* Free old input if exists */
        if (g->tensors[g->input_ids[0]])
            alo_tensor_free(g->tensors[g->input_ids[0]]);
        g->tensors[g->input_ids[0]] = alo_tensor_clone(input);
    }

    /* Execute nodes in order */
    for (int i = 0; i < g->num_nodes; i++) {
        AloGraphNode* node = &g->nodes[i];
        AloTensor* out = NULL;

        /* Skip dead nodes (removed by optimizer) */
        if (node->dead) continue;

        /* Get input tensors */
        AloTensor* in0 = (node->num_inputs > 0 && node->input_ids[0] >= 0) ?
                         g->tensors[node->input_ids[0]] : NULL;
        AloTensor* in1 = (node->num_inputs > 1 && node->input_ids[1] >= 0) ?
                         g->tensors[node->input_ids[1]] : NULL;
        AloTensor* in2 = (node->num_inputs > 2 && node->input_ids[2] >= 0) ?
                         g->tensors[node->input_ids[2]] : NULL;
        AloTensor* in3 = (node->num_inputs > 3 && node->input_ids[3] >= 0) ?
                         g->tensors[node->input_ids[3]] : NULL;
        AloTensor* in4 = (node->num_inputs > 4 && node->input_ids[4] >= 0) ?
                         g->tensors[node->input_ids[4]] : NULL;

        /* Profiler: start timing */
        double _prof_t0 = alo_timer_us();

        switch (node->type) {
        case ALO_NODE_CONV2D:
            /* Use im2col + tiled GEMM with fused post-ops */
            out = alo_conv2d_fused(in0, in1, in2,
                             node->stride_h, node->stride_w,
                             node->pad_h, node->pad_w, node->groups,
                             node->fused_relu, node->fused_clip,
                             node->fused_clip_min, node->fused_clip_max);
            break;
        case ALO_NODE_RELU:
            out = alo_relu(in0);
            break;
        case ALO_NODE_MAXPOOL:
            out = alo_maxpool2d(in0, node->kernel_h, node->kernel_w,
                                node->stride_h, node->stride_w,
                                node->pad_h, node->pad_w);
            break;
        case ALO_NODE_AVGPOOL:
            out = alo_avgpool2d(in0, node->kernel_h, node->kernel_w,
                                node->stride_h, node->stride_w,
                                node->pad_h, node->pad_w);
            break;
        case ALO_NODE_GLOBAL_AVGPOOL:
            out = alo_global_avgpool(in0);
            break;
        case ALO_NODE_BATCHNORM:
            out = alo_batchnorm(in0, in1, in2, in3, in4, node->epsilon);
            break;
        case ALO_NODE_LINEAR:
            /* Gemm: y = alpha * (A @ B) + beta * C
               alo_linear(x, W, bias) does: x @ W^T + bias
               ONNX Gemm with transB=1: y = x @ W^T + bias (same as alo_linear)
               ONNX Gemm with transB=0: y = x @ W + bias (need to pre-transpose W) */
            if (!node->transB && in1) {
                AloTensor* wt = alo_transpose(in1);
                out = alo_linear(in0, wt, in2);
                alo_tensor_free(wt);
            } else {
                out = alo_linear(in0, in1, in2);
            }
            break;
        case ALO_NODE_ADD:
            out = alo_add(in0, in1);
            break;
        case ALO_NODE_MATMUL:
            out = alo_matmul(in0, in1);
            break;
        case ALO_NODE_RESHAPE: {
            /* Resolve -1 dims using input size */
            int rs[ALO_MAX_DIMS];
            memcpy(rs, node->target_shape, node->target_ndim * sizeof(int));
            int neg = -1;
            size_t known = 1;
            for (int d = 0; d < node->target_ndim; d++) {
                if (rs[d] == -1) neg = d;
                else if (rs[d] == 0 && in0 && d < in0->ndim) { rs[d] = in0->shape[d]; known *= rs[d]; }
                else { known *= rs[d]; }
            }
            if (neg >= 0 && in0 && known > 0) rs[neg] = (int)(in0->size / known);
            out = alo_reshape(in0, rs, node->target_ndim);
            break;
        }
        case ALO_NODE_FLATTEN: {
            out = alo_flatten(in0, 1);
            break;
        }
        case ALO_NODE_CONCAT: {
            AloTensor* concat_inputs[ALO_MAX_NODE_IO];
            for (int j = 0; j < node->num_inputs; j++)
                concat_inputs[j] = g->tensors[node->input_ids[j]];
            out = alo_concat(concat_inputs, node->num_inputs, node->axis);
            break;
        }
        case ALO_NODE_SOFTMAX:
            out = alo_softmax(in0, -1);
            break;
        case ALO_NODE_SIGMOID:
            out = alo_sigmoid(in0);
            break;
        case ALO_NODE_TANH:
            out = alo_tanh_act(in0);
            break;
        case ALO_NODE_CLIP: {
            /* Opset >= 11: min/max are input tensors; Opset < 11: attributes */
            float cmin = node->clip_min, cmax = node->clip_max;
            if (node->num_inputs >= 2 && in1 && in1->data) cmin = in1->data[0];
            if (node->num_inputs >= 3 && in2 && in2->data) cmax = in2->data[0];
            if (cmin == 0.0f && cmax == 0.0f) { cmin = -3.4e38f; cmax = 3.4e38f; }
            out = alo_clip(in0, cmin, cmax);
            break;
        }
        case ALO_NODE_MUL:
            out = alo_mul(in0, in1);
            break;
        case ALO_NODE_TRANSPOSE:
            out = alo_transpose(in0);
            break;
        default:
            fprintf(stderr, "[alofen] graph: unknown node type %d ('%s')\n",
                    node->type, node->name);
            break;
        }

        /* Profiler: record this node */
        if (g_profiler.enabled && out) {
            double _prof_dt = alo_timer_us() - _prof_t0;
            int64_t macs = 0;
            int64_t mem_r = 0, mem_w = 0;

            /* Estimate MACs per op type */
            if (node->type == ALO_NODE_CONV2D && in0 && in1) {
                int OC = in1->shape[0], IC_g = in1->shape[1];
                int KH = in1->shape[2], KW = in1->shape[3];
                int OH = out->shape[2], OW = out->shape[3];
                macs = (int64_t)OC * IC_g * KH * KW * OH * OW;
                mem_r = (int64_t)(in0->size + in1->size) * 4;
                mem_w = (int64_t)out->size * 4;
            } else if (node->type == ALO_NODE_LINEAR && in0 && in1) {
                int M = in0->shape[0], K = in0->shape[1], N = in1->shape[0];
                macs = (int64_t)M * K * N;
                mem_r = (int64_t)(in0->size + in1->size) * 4;
                mem_w = (int64_t)out->size * 4;
            } else {
                mem_r = in0 ? (int64_t)in0->size * 4 : 0;
                mem_w = (int64_t)out->size * 4;
            }

            static const char* _type_str[] = {
                "Conv2D","ReLU","MaxPool","AvgPool","GAvgPool",
                "BN","Linear","Add","MatMul","Reshape","Flatten",
                "Concat","Softmax","Sigmoid","Tanh","Transpose","Clip",
                "Mul","Div","Pad","Upsample","?"
            };
            const char* op_str = (node->type <= ALO_NODE_UNKNOWN)
                                 ? _type_str[node->type] : "?";

            alo_profiler_record(node->name, op_str, _prof_dt, macs,
                               mem_r, mem_w,
                               in0 ? in0->shape : NULL,
                               out->shape);
        }

        /* Store output */
        if (out && node->num_outputs > 0 && node->output_ids[0] >= 0) {
            int oid = node->output_ids[0];
            /* Free previous activation (not weights) */
            if (g->tensors[oid] && oid != g->input_ids[0])
                alo_tensor_free(g->tensors[oid]);
            g->tensors[oid] = out;
        }
    }

    /* Return output tensor (cloned so graph can be rerun) */
    if (g->num_outputs > 0 && g->output_ids[0] >= 0) {
        AloTensor* result = g->tensors[g->output_ids[0]];
        return result ? alo_tensor_clone(result) : NULL;
    }
    return NULL;
}

void alo_graph_print(AloGraph* g) {
    if (!g) return;
    static const char* type_names[] = {
        "Conv2D","ReLU","MaxPool","AvgPool","GlobalAvgPool",
        "BatchNorm","Linear","Add","MatMul","Reshape","Flatten",
        "Concat","Softmax","Sigmoid","Tanh","Transpose","Clip",
        "Mul","Div","Pad","Upsample","Unknown"
    };

    int alive = 0;
    for (int i = 0; i < g->num_nodes; i++)
        if (!g->nodes[i].dead) alive++;

    printf("\n  ALOFEN COMPUTATION GRAPH\n");
    printf("  -----------------------\n");
    printf("  Nodes   : %d (%d alive, %d dead)\n", g->num_nodes, alive, g->num_nodes - alive);
    printf("  Tensors : %d\n", g->num_tensors);
    printf("  Inputs  : %d\n", g->num_inputs);
    printf("  Outputs : %d\n", g->num_outputs);
    if (g->opt_nodes_fused || g->opt_nodes_eliminated)
        printf("  Optimized: %d fused, %d eliminated\n",
               g->opt_nodes_fused, g->opt_nodes_eliminated);
    printf("\n");

    for (int i = 0; i < g->num_nodes; i++) {
        AloGraphNode* n = &g->nodes[i];
        if (n->dead) continue; /* Skip dead nodes in output */
        const char* tname = (n->type <= ALO_NODE_UNKNOWN) ? type_names[n->type] : "?";
        printf("  [%3d] %-12s '%s'", i, tname, n->name);
        printf("  in=[");
        for (int j = 0; j < n->num_inputs; j++)
            printf("%d%s", n->input_ids[j], j < n->num_inputs - 1 ? "," : "");
        printf("] out=[");
        for (int j = 0; j < n->num_outputs; j++)
            printf("%d%s", n->output_ids[j], j < n->num_outputs - 1 ? "," : "");
        printf("]");

        if (n->type == ALO_NODE_CONV2D)
            printf("  k=%dx%d s=%dx%d p=%dx%d g=%d",
                   n->kernel_h, n->kernel_w, n->stride_h, n->stride_w,
                   n->pad_h, n->pad_w, n->groups);
        if (n->type == ALO_NODE_MAXPOOL || n->type == ALO_NODE_AVGPOOL)
            printf("  k=%dx%d s=%dx%d p=%dx%d",
                   n->kernel_h, n->kernel_w, n->stride_h, n->stride_w,
                   n->pad_h, n->pad_w);
        if (n->fused_relu) printf("  [+ReLU]");
        if (n->fused_clip) printf("  [+Clip(%.1f,%.1f)]", n->fused_clip_min, n->fused_clip_max);
        printf("\n");
    }
    printf("\n");
    if (g->pool) alo_pool_print(g->pool);
}
