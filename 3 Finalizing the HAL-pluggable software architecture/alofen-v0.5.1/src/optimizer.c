/*
 * Alofen - Graph Optimizer + im2col Conv2D
 *
 * Optimization passes (run in this order):
 *   1. Conv+BN Fusion: fold BatchNorm params into Conv weight/bias
 *   2. Activation Fusion: mark Conv/Linear nodes to apply ReLU/Clip inline
 *   3. Constant Folding: pre-compute nodes with only constant inputs
 *   4. Dead Node Elimination: remove unreferenced nodes
 *
 * Also contains im2col-based Conv2D with cache-tiled matmul.
 *
 * Why this matters:
 *   - Conv+BN fusion eliminates an entire node (no BN memory alloc/compute)
 *   - Activation fusion eliminates a read-write pass over the output tensor
 *   - im2col converts conv to matmul which is cache-friendly and SIMD-able
 *   - Together these give 2-5x speedup on real CNN models
 */

#include "alofen.h"
#include "alofen_simd.h"

/* ============================================================
 *  Helper: check if a tensor ID is used as input by any node
 *  after node_idx (to determine if an intermediate is dead)
 * ============================================================ */

static int _tensor_used_after(AloGraph* g, int tensor_id, int node_idx) {
    for (int i = node_idx + 1; i < g->num_nodes; i++) {
        if (g->nodes[i].dead) continue;
        for (int j = 0; j < g->nodes[i].num_inputs; j++) {
            if (g->nodes[i].input_ids[j] == tensor_id) return 1;
        }
    }
    /* Also check if it's a graph output */
    for (int i = 0; i < g->num_outputs; i++) {
        if (g->output_ids[i] == tensor_id) return 1;
    }
    return 0;
}

/* Helper: find the single consumer of a tensor (returns -1 if 0 or 2+) */
static int _single_consumer(AloGraph* g, int tensor_id) {
    int consumer = -1;
    int count = 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].dead) continue;
        for (int j = 0; j < g->nodes[i].num_inputs; j++) {
            if (g->nodes[i].input_ids[j] == tensor_id) {
                consumer = i;
                count++;
            }
        }
    }
    return (count == 1) ? consumer : -1;
}

/* ============================================================
 *  Pass 1: Conv + BatchNorm Fusion
 *
 *  Pattern: Conv(x, W, b) -> BN(y, gamma, beta, mean, var)
 *
 *  Math:
 *    BN(y) = gamma * (y - mean) / sqrt(var + eps) + beta
 *          = gamma/sqrt(var+eps) * y + (beta - gamma*mean/sqrt(var+eps))
 *          = scale * y + shift
 *
 *  Since y = Conv(x, W, b) = sum(W*x) + b:
 *    BN(Conv(x)) = scale * (sum(W*x) + b) + shift
 *                = sum(scale*W * x) + (scale*b + shift)
 *
 *  So we fold:
 *    W_new[oc] = scale[oc] * W_old[oc]
 *    b_new[oc] = scale[oc] * b_old[oc] + shift[oc]
 *
 *  Then delete the BN node entirely.
 * ============================================================ */

int alo_opt_fuse_conv_bn(AloGraph* g) {
    int fused = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        AloGraphNode* conv = &g->nodes[i];
        if (conv->dead) continue;
        if (conv->type != ALO_NODE_CONV2D && conv->type != ALO_NODE_LINEAR) continue;

        /* Find the output tensor of this conv */
        if (conv->num_outputs < 1 || conv->output_ids[0] < 0) continue;
        int conv_out_id = conv->output_ids[0];

        /* Check if the sole consumer is a BatchNorm */
        int bn_idx = _single_consumer(g, conv_out_id);
        if (bn_idx < 0) continue;
        AloGraphNode* bn = &g->nodes[bn_idx];
        if (bn->type != ALO_NODE_BATCHNORM) continue;

        /* Get conv weight and bias tensors */
        if (conv->num_inputs < 2 || conv->input_ids[1] < 0) continue;
        AloTensor* W = g->tensors[conv->input_ids[1]];
        if (!W) continue;

        int OC = W->shape[0];

        /* Get or create bias */
        AloTensor* bias = NULL;
        int bias_id = -1;
        if (conv->num_inputs >= 3 && conv->input_ids[2] >= 0) {
            bias = g->tensors[conv->input_ids[2]];
            bias_id = conv->input_ids[2];
        }
        if (!bias) {
            /* Create zero bias */
            int bshape[] = {OC};
            bias = alo_tensor_zeros(bshape, 1);
            bias_id = alo_graph_add_tensor(g, "_fused_bias", bias);
            conv->input_ids[2] = bias_id;
            if (conv->num_inputs < 3) conv->num_inputs = 3;
        }

        /* Get BN params: gamma(1), beta(2), mean(3), var(4) */
        AloTensor* gamma = (bn->num_inputs > 1 && bn->input_ids[1] >= 0) ?
                           g->tensors[bn->input_ids[1]] : NULL;
        AloTensor* beta  = (bn->num_inputs > 2 && bn->input_ids[2] >= 0) ?
                           g->tensors[bn->input_ids[2]] : NULL;
        AloTensor* mean  = (bn->num_inputs > 3 && bn->input_ids[3] >= 0) ?
                           g->tensors[bn->input_ids[3]] : NULL;
        AloTensor* var   = (bn->num_inputs > 4 && bn->input_ids[4] >= 0) ?
                           g->tensors[bn->input_ids[4]] : NULL;

        if (!gamma || !beta || !mean || !var) continue;
        float eps = bn->epsilon > 0 ? bn->epsilon : 1e-5f;

        /* Compute scale and shift per output channel */
        int w_per_oc = (int)(W->size / OC);
        for (int oc = 0; oc < OC; oc++) {
            float scale = gamma->data[oc] / sqrtf(var->data[oc] + eps);
            float shift = beta->data[oc] - mean->data[oc] * scale;

            /* Fuse into weight: W_new[oc, ...] = scale * W_old[oc, ...] */
            for (int j = 0; j < w_per_oc; j++) {
                W->data[oc * w_per_oc + j] *= scale;
            }

            /* Fuse into bias: b_new[oc] = scale * b_old[oc] + shift */
            bias->data[oc] = scale * bias->data[oc] + shift;
        }

        /* Rewire: conv output now goes where BN output went */
        conv->output_ids[0] = bn->output_ids[0];

        /* Kill the BN node */
        bn->dead = 1;
        fused++;
    }

    if (fused > 0)
        printf("[alofen-opt] Conv+BN fusion: %d nodes fused\n", fused);
    g->opt_nodes_fused += fused;
    return fused;
}

/* ============================================================
 *  Pass 2: Activation Fusion
 *
 *  Pattern: Conv/Linear -> ReLU  =>  Conv/Linear (fused_relu=1)
 *  Pattern: Conv/Linear -> Clip  =>  Conv/Linear (fused_clip=1)
 *
 *  Instead of allocating a new tensor and scanning all elements
 *  for ReLU, we apply it inline during the conv output write.
 *  Saves one full tensor read+write pass.
 * ============================================================ */

int alo_opt_fuse_activation(AloGraph* g) {
    int fused = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        AloGraphNode* producer = &g->nodes[i];
        if (producer->dead) continue;
        if (producer->type != ALO_NODE_CONV2D &&
            producer->type != ALO_NODE_LINEAR &&
            producer->type != ALO_NODE_ADD) continue;

        /* Already has a fused activation? Skip */
        if (producer->fused_relu || producer->fused_clip) continue;

        if (producer->num_outputs < 1 || producer->output_ids[0] < 0) continue;
        int out_id = producer->output_ids[0];

        int consumer_idx = _single_consumer(g, out_id);
        if (consumer_idx < 0) continue;
        AloGraphNode* consumer = &g->nodes[consumer_idx];

        if (consumer->type == ALO_NODE_RELU) {
            producer->fused_relu = 1;
            producer->output_ids[0] = consumer->output_ids[0];
            consumer->dead = 1;
            fused++;
        }
        else if (consumer->type == ALO_NODE_CLIP) {
            producer->fused_clip = 1;
            /* Read clip bounds: prefer input tensors (opset >= 11), fallback to attributes */
            float cmin = consumer->clip_min;
            float cmax = consumer->clip_max;
            if (consumer->num_inputs >= 2 && consumer->input_ids[1] >= 0) {
                AloTensor* tmin = g->tensors[consumer->input_ids[1]];
                if (tmin && tmin->data) cmin = tmin->data[0];
            }
            if (consumer->num_inputs >= 3 && consumer->input_ids[2] >= 0) {
                AloTensor* tmax = g->tensors[consumer->input_ids[2]];
                if (tmax && tmax->data) cmax = tmax->data[0];
            }
            producer->fused_clip_min = cmin;
            producer->fused_clip_max = cmax;
            producer->output_ids[0] = consumer->output_ids[0];
            consumer->dead = 1;
            fused++;
        }
    }

    if (fused > 0)
        printf("[alofen-opt] Activation fusion: %d nodes fused\n", fused);
    g->opt_nodes_fused += fused;
    return fused;
}

/* ============================================================
 *  Pass 3: Constant Folding
 *
 *  Nodes whose inputs are all constant tensors (weights/initializers)
 *  can be evaluated once at load time. The result replaces the node.
 *
 *  Common case: Reshape of a constant shape tensor.
 * ============================================================ */

static int _is_constant(AloGraph* g, int tensor_id) {
    if (tensor_id < 0) return 0;
    /* A tensor is constant if it has data and is not produced by any node */
    if (!g->tensors[tensor_id]) return 0;
    if (!g->tensors[tensor_id]->data) return 0;
    for (int i = 0; i < g->num_nodes; i++) {
        if (g->nodes[i].dead) continue;
        for (int j = 0; j < g->nodes[i].num_outputs; j++) {
            if (g->nodes[i].output_ids[j] == tensor_id) return 0;
        }
    }
    return 1;
}

int alo_opt_constant_fold(AloGraph* g) {
    int folded = 0;

    for (int i = 0; i < g->num_nodes; i++) {
        AloGraphNode* node = &g->nodes[i];
        if (node->dead) continue;

        /* Check if all inputs are constant */
        int all_const = 1;
        for (int j = 0; j < node->num_inputs; j++) {
            if (!_is_constant(g, node->input_ids[j])) {
                all_const = 0;
                break;
            }
        }
        if (!all_const) continue;

        /* Don't fold nodes with no outputs */
        if (node->num_outputs < 1 || node->output_ids[0] < 0) continue;

        /* Evaluate this node */
        AloTensor* in0 = (node->num_inputs > 0) ? g->tensors[node->input_ids[0]] : NULL;
        AloTensor* in1 = (node->num_inputs > 1) ? g->tensors[node->input_ids[1]] : NULL;
        AloTensor* result = NULL;

        switch (node->type) {
        case ALO_NODE_ADD:
            if (in0 && in1) result = alo_add(in0, in1);
            break;
        case ALO_NODE_MUL:
            if (in0 && in1) result = alo_mul(in0, in1);
            break;
        case ALO_NODE_RESHAPE:
            if (in0) result = alo_reshape(in0, node->target_shape, node->target_ndim);
            break;
        case ALO_NODE_FLATTEN:
            if (in0) result = alo_flatten(in0, 1);
            break;
        default:
            break; /* Can't fold this op type */
        }

        if (result) {
            int out_id = node->output_ids[0];
            if (g->tensors[out_id]) alo_tensor_free(g->tensors[out_id]);
            g->tensors[out_id] = result;
            node->dead = 1;
            folded++;
        }
    }

    if (folded > 0)
        printf("[alofen-opt] Constant folding: %d nodes folded\n", folded);
    g->opt_nodes_eliminated += folded;
    return folded;
}

/* ============================================================
 *  Pass 4: Dead Node Elimination
 *
 *  Remove nodes whose outputs are never read by any other node
 *  and are not graph outputs. Iterate until no more changes.
 * ============================================================ */

int alo_opt_dead_node_elim(AloGraph* g) {
    int eliminated = 0;
    int changed = 1;

    while (changed) {
        changed = 0;
        for (int i = 0; i < g->num_nodes; i++) {
            AloGraphNode* node = &g->nodes[i];
            if (node->dead) continue;

            /* Check if any output is used */
            int any_used = 0;
            for (int j = 0; j < node->num_outputs; j++) {
                int tid = node->output_ids[j];
                if (tid < 0) continue;
                /* Check if it's a graph output */
                for (int k = 0; k < g->num_outputs; k++) {
                    if (g->output_ids[k] == tid) { any_used = 1; break; }
                }
                if (any_used) break;
                /* Check if any later node uses it */
                if (_tensor_used_after(g, tid, i)) { any_used = 1; break; }
            }

            if (!any_used) {
                node->dead = 1;
                eliminated++;
                changed = 1;
            }
        }
    }

    if (eliminated > 0)
        printf("[alofen-opt] Dead node elimination: %d nodes removed\n", eliminated);
    g->opt_nodes_eliminated += eliminated;
    return eliminated;
}

/* ============================================================
 *  Master optimizer: run all passes in order
 * ============================================================ */

int alo_graph_optimize(AloGraph* g) {
    if (!g) return 0;

    printf("\n[alofen-opt] Running graph optimization passes...\n");
    int total = 0;

    total += alo_opt_fuse_conv_bn(g);
    total += alo_opt_fuse_activation(g);
    total += alo_opt_constant_fold(g);
    total += alo_opt_dead_node_elim(g);

    printf("[alofen-opt] Done: %d fused, %d eliminated\n\n",
           g->opt_nodes_fused, g->opt_nodes_eliminated);
    return total;
}

/* ============================================================
 *  im2col: unfold input patches into a column matrix
 *
 *  For a single image (one batch element, one group):
 *    Input:  [IC_g, IH, IW]  (IC_g = channels per group)
 *    Output: [IC_g * KH * KW, OH * OW]
 *
 *  Each column of the output is one flattened input patch
 *  that corresponds to one output spatial position.
 * ============================================================ */

static void _im2col(const float* data_im, int IC, int IH, int IW,
                    int KH, int KW, int stride_h, int stride_w,
                    int pad_h, int pad_w, int OH, int OW,
                    float* data_col) {
    int col_size = IC * KH * KW;
    (void)col_size;  /* used for documentation; actual indexing is inline */
    for (int c = 0; c < IC; c++) {
        for (int kh = 0; kh < KH; kh++) {
            for (int kw = 0; kw < KW; kw++) {
                int col_row = (c * KH + kh) * KW + kw;
                for (int oh = 0; oh < OH; oh++) {
                    for (int ow = 0; ow < OW; ow++) {
                        int ih = oh * stride_h - pad_h + kh;
                        int iw = ow * stride_w - pad_w + kw;
                        int col_idx = col_row * (OH * OW) + oh * OW + ow;
                        if (ih >= 0 && ih < IH && iw >= 0 && iw < IW) {
                            data_col[col_idx] = data_im[(c * IH + ih) * IW + iw];
                        } else {
                            data_col[col_idx] = 0.0f;
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================
 *  Cache-tiled matmul: C = A @ B
 *
 *  A: [M, K]  (weight matrix for one group)
 *  B: [K, N]  (im2col output)
 *  C: [M, N]  (output feature map)
 *
 *  Tile size chosen for L1 cache (~32KB):
 *    4x4 output tile, iterate over K.
 *  The key insight: by processing small tiles, both A and B
 *  entries stay in L1/L2 cache, avoiding main memory stalls.
 * ============================================================ */

#define TILE_M 4
#define TILE_N 4

/* Legacy tiled GEMM (kept for reference, replaced by alo_gemm SIMD dispatch in v0.5) */
static void _gemm_tiled(const float* A, const float* B, float* C,
                        int M, int K, int N) __attribute__((unused));
static void _gemm_tiled(const float* A, const float* B, float* C,
                        int M, int K, int N) {
    /* Zero C */
    memset(C, 0, M * N * sizeof(float));

    int m_end = (M / TILE_M) * TILE_M;
    int n_end = (N / TILE_N) * TILE_N;

    /* Tiled core */
    for (int m = 0; m < m_end; m += TILE_M) {
        for (int n = 0; n < n_end; n += TILE_N) {
            float acc[TILE_M][TILE_N];
            memset(acc, 0, sizeof(acc));

            for (int k = 0; k < K; k++) {
                float a0 = A[(m+0)*K + k];
                float a1 = A[(m+1)*K + k];
                float a2 = A[(m+2)*K + k];
                float a3 = A[(m+3)*K + k];
                float b0 = B[k*N + n+0];
                float b1 = B[k*N + n+1];
                float b2 = B[k*N + n+2];
                float b3 = B[k*N + n+3];
                acc[0][0] += a0*b0; acc[0][1] += a0*b1; acc[0][2] += a0*b2; acc[0][3] += a0*b3;
                acc[1][0] += a1*b0; acc[1][1] += a1*b1; acc[1][2] += a1*b2; acc[1][3] += a1*b3;
                acc[2][0] += a2*b0; acc[2][1] += a2*b1; acc[2][2] += a2*b2; acc[2][3] += a2*b3;
                acc[3][0] += a3*b0; acc[3][1] += a3*b1; acc[3][2] += a3*b2; acc[3][3] += a3*b3;
            }

            for (int mm = 0; mm < TILE_M; mm++)
                for (int nn = 0; nn < TILE_N; nn++)
                    C[(m+mm)*N + n+nn] = acc[mm][nn];
        }
    }

    /* Handle remainder columns (n >= n_end) */
    for (int m = 0; m < m_end; m += TILE_M) {
        for (int n = n_end; n < N; n++) {
            for (int mm = 0; mm < TILE_M; mm++) {
                float sum = 0.0f;
                for (int k = 0; k < K; k++)
                    sum += A[(m+mm)*K + k] * B[k*N + n];
                C[(m+mm)*N + n] = sum;
            }
        }
    }

    /* Handle remainder rows (m >= m_end) */
    for (int m = m_end; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[m*K + k] * B[k*N + n];
            C[m*N + n] = sum;
        }
    }
}

/* ============================================================
 *  Conv2D with im2col + tiled GEMM + fused post-ops
 *
 *  This is the production path used by the graph executor.
 *  For small kernels (1x1, 3x3) on small spatial dims,
 *  im2col overhead may exceed the benefit, but for typical
 *  CNN layers (32+ channels, 14x14+ spatial) it's 2-5x faster.
 * ============================================================ */

static AloTensor* _alloc_tensor_4d(int N, int C, int H, int W) {
    AloTensor* t = (AloTensor*)calloc(1, sizeof(AloTensor));
    if (!t) return NULL;
    t->ndim = 4;
    t->shape[0] = N; t->shape[1] = C; t->shape[2] = H; t->shape[3] = W;
    t->size = (size_t)N * C * H * W;
    t->strides[3] = 1; t->strides[2] = W; t->strides[1] = H*W; t->strides[0] = C*H*W;
    t->data = (float*)calloc(t->size, sizeof(float));
    t->dtype = ALO_FLOAT32;
    t->backend = ALO_CPU;
    t->ref_count = 1;
    return t;
}

AloTensor* alo_conv2d_fused(AloTensor* input, AloTensor* weight, AloTensor* bias,
                            int stride_h, int stride_w, int pad_h, int pad_w,
                            int groups, int fuse_relu, int fuse_clip,
                            float clip_min, float clip_max) {
    if (!input || !weight) return NULL;
    if (input->ndim != 4 || weight->ndim != 4) return NULL;

    int N  = input->shape[0];
    int IC = input->shape[1];
    int IH = input->shape[2];
    int IW = input->shape[3];
    int OC = weight->shape[0];
    int kIC = weight->shape[1];
    int KH = weight->shape[2];
    int KW = weight->shape[3];
    int OH = (IH + 2 * pad_h - KH) / stride_h + 1;
    int OW = (IW + 2 * pad_w - KW) / stride_w + 1;

    if (OH <= 0 || OW <= 0) return NULL;

    AloTensor* output = _alloc_tensor_4d(N, OC, OH, OW);
    if (!output) return NULL;

    int oc_per_group = OC / groups;
    int ic_per_group = IC / groups;
    int col_rows = ic_per_group * KH * KW;
    int col_cols = OH * OW;

    /* Allocate im2col buffer (reused per batch*group) */
    float* col_buf = (float*)calloc((size_t)col_rows * col_cols, sizeof(float));
    if (!col_buf) { alo_tensor_free(output); return NULL; }

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < groups; g++) {
            int ic_start = g * ic_per_group;

            /* im2col for this group */
            const float* im_ptr = input->data + (n * IC + ic_start) * IH * IW;
            _im2col(im_ptr, ic_per_group, IH, IW,
                    KH, KW, stride_h, stride_w, pad_h, pad_w, OH, OW,
                    col_buf);

            /* Weight matrix for this group: [oc_per_group, col_rows] */
            int oc_start = g * oc_per_group;
            const float* W_ptr = weight->data + oc_start * kIC * KH * KW;

            /* Output for this group: [oc_per_group, col_cols] */
            float* out_ptr = output->data + (n * OC + oc_start) * OH * OW;

            /* GEMM: out = W @ col  (SIMD-accelerated in v0.5) */
            alo_gemm(W_ptr, col_buf, out_ptr, oc_per_group, col_rows, col_cols);

            /* Add bias + fused activation (in one pass, no extra alloc) */
            for (int oc = 0; oc < oc_per_group; oc++) {
                int oc_abs = oc_start + oc;
                float b = bias ? bias->data[oc_abs] : 0.0f;
                float* row = out_ptr + oc * col_cols;

                for (int j = 0; j < col_cols; j++) {
                    float v = row[j] + b;

                    /* Fused ReLU */
                    if (fuse_relu && v < 0.0f) v = 0.0f;

                    /* Fused Clip (ReLU6 etc.) */
                    if (fuse_clip) {
                        if (v < clip_min) v = clip_min;
                        if (v > clip_max) v = clip_max;
                    }

                    row[j] = v;
                }
            }
        }
    }

    free(col_buf);
    return output;
}
