/*
 * Alofen Tensor Engine
 * Tensor creation, arithmetic, matrix ops, activations
 */

#include "alofen.h"

/* ====== Internal helpers ====== */

static size_t _calc_size(int* shape, int ndim) {
    size_t s = 1;
    for (int i = 0; i < ndim; i++) s *= shape[i];
    return s;
}

static void _calc_strides(AloTensor* t) {
    t->strides[t->ndim - 1] = 1;
    for (int i = t->ndim - 2; i >= 0; i--) {
        t->strides[i] = t->strides[i + 1] * t->shape[i + 1];
    }
}

static AloTensor* _alloc_tensor(int* shape, int ndim) {
    AloTensor* t = (AloTensor*)calloc(1, sizeof(AloTensor));
    if (!t) return NULL;

    t->ndim = ndim;
    t->size = _calc_size(shape, ndim);
    memcpy(t->shape, shape, ndim * sizeof(int));
    _calc_strides(t);

    t->data = (float*)calloc(t->size, sizeof(float));
    t->grad = NULL;
    t->dtype = ALO_FLOAT32;
    t->backend = ALO_CPU;
    t->requires_grad = 0;
    t->grad_node = NULL;
    t->ref_count = 1;

    return t;
}

/* ====== Tensor creation ====== */

AloTensor* alo_tensor_create(int* shape, int ndim, AloDtype dtype) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (t) t->dtype = dtype;
    return t;
}

AloTensor* alo_tensor_zeros(int* shape, int ndim) {
    return _alloc_tensor(shape, ndim);  /* calloc => already zero */
}

AloTensor* alo_tensor_ones(int* shape, int ndim) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (!t) return NULL;
    for (size_t i = 0; i < t->size; i++) t->data[i] = 1.0f;
    return t;
}

AloTensor* alo_tensor_rand(int* shape, int ndim) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (!t) return NULL;
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = (float)rand() / RAND_MAX;
    }
    return t;
}

AloTensor* alo_tensor_from_data(float* data, int* shape, int ndim) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (!t) return NULL;
    memcpy(t->data, data, t->size * sizeof(float));
    return t;
}

AloTensor* alo_tensor_clone(AloTensor* t) {
    if (!t) return NULL;
    AloTensor* c = _alloc_tensor(t->shape, t->ndim);
    if (!c) return NULL;
    memcpy(c->data, t->data, t->size * sizeof(float));
    c->requires_grad = t->requires_grad;
    return c;
}

void alo_tensor_free(AloTensor* t) {
    if (!t) return;
    if (t->data) free(t->data);
    if (t->grad) free(t->grad);
    if (t->grad_node) free(t->grad_node);
    free(t);
}

/* ====== Tensor info ====== */

size_t alo_tensor_nbytes(AloTensor* t) {
    return t->size * sizeof(float);
}

void alo_tensor_print(AloTensor* t, const char* name) {
    if (!t) { printf("(null tensor)\n"); return; }

    printf("alofen.Tensor('%s', shape=[", name ? name : "");
    for (int i = 0; i < t->ndim; i++) {
        printf("%d%s", t->shape[i], i < t->ndim - 1 ? ", " : "");
    }
    printf("], dtype=float32)\n");

    /* Print data (limit output for large tensors) */
    if (t->ndim == 1) {
        printf("[");
        int lim = t->shape[0] > 10 ? 5 : t->shape[0];
        for (int i = 0; i < lim; i++)
            printf("%.4f%s", t->data[i], i < lim - 1 ? ", " : "");
        if (t->shape[0] > 10) printf(", ...");
        printf("]\n");
    }
    else if (t->ndim == 2) {
        int rows = t->shape[0] > 6 ? 3 : t->shape[0];
        int cols = t->shape[1] > 8 ? 4 : t->shape[1];
        printf("[");
        for (int r = 0; r < rows; r++) {
            printf("[");
            for (int c = 0; c < cols; c++) {
                printf("%8.4f", t->data[r * t->shape[1] + c]);
                if (c < cols - 1) printf(", ");
            }
            if (t->shape[1] > 8) printf(", ...");
            printf("]%s", r < rows - 1 ? ",\n " : "");
        }
        if (t->shape[0] > 6) printf(",\n ...");
        printf("]\n");
    }
    else {
        printf("(tensor with %zu elements)\n", t->size);
    }
}

/* ====== Element-wise arithmetic ====== */

AloTensor* alo_add(AloTensor* a, AloTensor* b) {
    if (a->size != b->size) {
        fprintf(stderr, "[Alofen Error] Shape mismatch in add\n");
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = a->data[i] + b->data[i];

    /* Track computation graph for autograd */
    if (a->requires_grad || b->requires_grad) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        out->grad_node->op = ALO_OP_ADD;
        out->grad_node->inputs[0] = a;
        out->grad_node->inputs[1] = b;
        out->grad_node->num_inputs = 2;
    }
    return out;
}

AloTensor* alo_sub(AloTensor* a, AloTensor* b) {
    if (a->size != b->size) return NULL;
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = a->data[i] - b->data[i];

    if (a->requires_grad || b->requires_grad) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        out->grad_node->op = ALO_OP_SUB;
        out->grad_node->inputs[0] = a;
        out->grad_node->inputs[1] = b;
        out->grad_node->num_inputs = 2;
    }
    return out;
}

AloTensor* alo_mul(AloTensor* a, AloTensor* b) {
    if (a->size != b->size) return NULL;
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = a->data[i] * b->data[i];

    if (a->requires_grad || b->requires_grad) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        out->grad_node->op = ALO_OP_MUL;
        out->grad_node->inputs[0] = a;
        out->grad_node->inputs[1] = b;
        out->grad_node->num_inputs = 2;
    }
    return out;
}

AloTensor* alo_div_tensor(AloTensor* a, AloTensor* b) {
    if (a->size != b->size) return NULL;
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++) {
        if (b->data[i] == 0.0f) {
            fprintf(stderr, "[Alofen Warning] Division by zero at index %zu\n", i);
            out->data[i] = 0.0f;
        } else {
            out->data[i] = a->data[i] / b->data[i];
        }
    }
    return out;
}

AloTensor* alo_scalar_mul(AloTensor* a, float scalar) {
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = a->data[i] * scalar;
    return out;
}

/* ====== Matrix operations ====== */

AloTensor* alo_matmul(AloTensor* a, AloTensor* b) {
    if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0]) {
        fprintf(stderr, "[Alofen Error] Invalid shapes for matmul: [%d,%d] x [%d,%d]\n",
                a->shape[0], a->shape[1], b->shape[0], b->shape[1]);
        return NULL;
    }

    int M = a->shape[0], K = a->shape[1], N = b->shape[1];
    int shape[] = {M, N};
    AloTensor* out = alo_tensor_zeros(shape, 2);

    /* Naive matmul (optimize later with tiling, SIMD, etc.) */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a->data[i * K + k] * b->data[k * N + j];
            }
            out->data[i * N + j] = sum;
        }
    }

    if (a->requires_grad || b->requires_grad) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        out->grad_node->op = ALO_OP_MATMUL;
        out->grad_node->inputs[0] = a;
        out->grad_node->inputs[1] = b;
        out->grad_node->num_inputs = 2;
    }
    return out;
}

AloTensor* alo_transpose(AloTensor* a) {
    if (a->ndim != 2) {
        fprintf(stderr, "[Alofen Error] Transpose only supports 2D tensors\n");
        return NULL;
    }
    int shape[] = {a->shape[1], a->shape[0]};
    AloTensor* out = _alloc_tensor(shape, 2);

    for (int i = 0; i < a->shape[0]; i++)
        for (int j = 0; j < a->shape[1]; j++)
            out->data[j * a->shape[0] + i] = a->data[i * a->shape[1] + j];

    return out;
}

/* ====== Activation functions ====== */

AloTensor* alo_relu(AloTensor* a) {
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = a->data[i] > 0 ? a->data[i] : 0.0f;

    if (a->requires_grad) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        out->grad_node->op = ALO_OP_RELU;
        out->grad_node->inputs[0] = a;
        out->grad_node->num_inputs = 1;
    }
    return out;
}

AloTensor* alo_sigmoid(AloTensor* a) {
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = 1.0f / (1.0f + expf(-a->data[i]));
    return out;
}

AloTensor* alo_tanh_act(AloTensor* a) {
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    for (size_t i = 0; i < a->size; i++)
        out->data[i] = tanhf(a->data[i]);
    return out;
}

AloTensor* alo_softmax(AloTensor* a, int axis) {
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);

    if (a->ndim == 1) {
        float max_val = a->data[0];
        for (size_t i = 1; i < a->size; i++)
            if (a->data[i] > max_val) max_val = a->data[i];

        float sum = 0.0f;
        for (size_t i = 0; i < a->size; i++) {
            out->data[i] = expf(a->data[i] - max_val);
            sum += out->data[i];
        }
        for (size_t i = 0; i < a->size; i++)
            out->data[i] /= sum;
    }
    else if (a->ndim == 2) {
        /* Softmax along axis 1 (rows) */
        int rows = a->shape[0], cols = a->shape[1];
        for (int r = 0; r < rows; r++) {
            float max_val = a->data[r * cols];
            for (int c = 1; c < cols; c++)
                if (a->data[r * cols + c] > max_val)
                    max_val = a->data[r * cols + c];

            float sum = 0.0f;
            for (int c = 0; c < cols; c++) {
                out->data[r * cols + c] = expf(a->data[r * cols + c] - max_val);
                sum += out->data[r * cols + c];
            }
            for (int c = 0; c < cols; c++)
                out->data[r * cols + c] /= sum;
        }
    }
    return out;
}

/* ====== Reductions ====== */

float alo_sum(AloTensor* a) {
    float s = 0.0f;
    for (size_t i = 0; i < a->size; i++) s += a->data[i];
    return s;
}

float alo_mean(AloTensor* a) {
    return alo_sum(a) / a->size;
}

float alo_max_val(AloTensor* a) {
    float m = a->data[0];
    for (size_t i = 1; i < a->size; i++)
        if (a->data[i] > m) m = a->data[i];
    return m;
}

/* ====== Loss functions ====== */

AloTensor* alo_mse_loss(AloTensor* pred, AloTensor* target) {
    if (pred->size != target->size) return NULL;
    int shape[] = {1};
    AloTensor* loss = _alloc_tensor(shape, 1);

    float sum = 0.0f;
    for (size_t i = 0; i < pred->size; i++) {
        float diff = pred->data[i] - target->data[i];
        sum += diff * diff;
    }
    loss->data[0] = sum / pred->size;

    if (pred->requires_grad) {
        loss->requires_grad = 1;
        loss->grad_node = (AloGradNode*)calloc(1, sizeof(AloGradNode));
        loss->grad_node->op = ALO_OP_SUB;  /* MSE = mean((pred-target)^2) */
        loss->grad_node->inputs[0] = pred;
        loss->grad_node->inputs[1] = target;
        loss->grad_node->num_inputs = 2;
    }
    return loss;
}

AloTensor* alo_cross_entropy_loss(AloTensor* pred, AloTensor* target) {
    if (pred->size != target->size) return NULL;
    int shape[] = {1};
    AloTensor* loss = _alloc_tensor(shape, 1);

    float sum = 0.0f;
    for (size_t i = 0; i < pred->size; i++) {
        float p = pred->data[i];
        if (p < 1e-7f) p = 1e-7f;
        if (p > 1.0f - 1e-7f) p = 1.0f - 1e-7f;
        sum += -target->data[i] * logf(p);
    }
    loss->data[0] = sum / (pred->ndim == 2 ? pred->shape[0] : 1);
    return loss;
}

/* ====== Neural Network functional ====== */

AloTensor* alo_linear(AloTensor* input, AloTensor* weight, AloTensor* bias) {
    /* output = input @ weight^T + bias */
    AloTensor* wt = alo_transpose(weight);
    AloTensor* out = alo_matmul(input, wt);
    alo_tensor_free(wt);

    if (bias && out) {
        /* Add bias to each row */
        int rows = out->shape[0], cols = out->shape[1];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                out->data[r * cols + c] += bias->data[c];
    }

    if (input->requires_grad || weight->requires_grad) {
        out->requires_grad = 1;
    }
    return out;
}

/* ====== Autograd (simplified backprop) ====== */

void alo_zero_grad(AloTensor* t) {
    if (t->grad) {
        memset(t->grad, 0, t->size * sizeof(float));
    }
}

static void _ensure_grad(AloTensor* t) {
    if (!t->grad) {
        t->grad = (float*)calloc(t->size, sizeof(float));
    }
}

void alo_backward(AloTensor* loss) {
    if (!loss || !loss->requires_grad) return;

    /* Seed gradient = 1.0 */
    _ensure_grad(loss);
    for (size_t i = 0; i < loss->size; i++)
        loss->grad[i] = 1.0f;

    /* Simple backward pass through grad_node chain */
    if (!loss->grad_node) return;

    AloGradNode* node = loss->grad_node;

    switch (node->op) {
    case ALO_OP_ADD:
        /* d(a+b)/da = 1, d(a+b)/db = 1 */
        for (int k = 0; k < node->num_inputs; k++) {
            AloTensor* inp = node->inputs[k];
            _ensure_grad(inp);
            for (size_t i = 0; i < inp->size; i++)
                inp->grad[i] += loss->grad[i % loss->size];
        }
        break;

    case ALO_OP_SUB:
        /* For MSE loss: dL/dpred = 2*(pred - target)/N */
        if (node->num_inputs == 2) {
            AloTensor* pred = node->inputs[0];
            AloTensor* target = node->inputs[1];
            _ensure_grad(pred);
            float n = (float)pred->size;
            for (size_t i = 0; i < pred->size; i++) {
                pred->grad[i] += 2.0f * (pred->data[i] - target->data[i]) / n;
            }
        }
        break;

    case ALO_OP_MUL:
        /* d(a*b)/da = b, d(a*b)/db = a */
        if (node->num_inputs == 2) {
            AloTensor *a = node->inputs[0], *b = node->inputs[1];
            _ensure_grad(a); _ensure_grad(b);
            for (size_t i = 0; i < a->size; i++) {
                a->grad[i] += loss->grad[i % loss->size] * b->data[i];
                b->grad[i] += loss->grad[i % loss->size] * a->data[i];
            }
        }
        break;

    case ALO_OP_RELU:
        /* d(relu(x))/dx = 1 if x > 0 else 0 */
        if (node->num_inputs >= 1) {
            AloTensor* inp = node->inputs[0];
            _ensure_grad(inp);
            for (size_t i = 0; i < inp->size; i++) {
                inp->grad[i] += (inp->data[i] > 0 ? 1.0f : 0.0f) *
                                loss->grad[i % loss->size];
            }
        }
        break;

    case ALO_OP_MATMUL:
        /* d(A@B)/dA = grad @ B^T,  d(A@B)/dB = A^T @ grad */
        if (node->num_inputs == 2) {
            AloTensor *A = node->inputs[0], *B = node->inputs[1];
            _ensure_grad(A); _ensure_grad(B);

            int M = A->shape[0], K = A->shape[1], N = B->shape[1];

            /* dA = grad @ B^T */
            for (int i = 0; i < M; i++)
                for (int k = 0; k < K; k++) {
                    float s = 0;
                    for (int j = 0; j < N; j++)
                        s += loss->grad[i * N + j] * B->data[k * N + j];
                    A->grad[i * K + k] += s;
                }

            /* dB = A^T @ grad */
            for (int k = 0; k < K; k++)
                for (int j = 0; j < N; j++) {
                    float s = 0;
                    for (int i = 0; i < M; i++)
                        s += A->data[i * K + k] * loss->grad[i * N + j];
                    B->grad[k * N + j] += s;
                }
        }
        break;

    default:
        break;
    }
}

/* ====== Optimizer: SGD ====== */

AloSGD* alo_sgd_create(AloTensor** params, int num_params, float lr, float momentum) {
    AloSGD* opt = (AloSGD*)calloc(1, sizeof(AloSGD));
    opt->params = params;
    opt->num_params = num_params;
    opt->lr = lr;
    opt->momentum = momentum;

    if (momentum > 0) {
        opt->velocity = (float**)calloc(num_params, sizeof(float*));
        for (int i = 0; i < num_params; i++) {
            opt->velocity[i] = (float*)calloc(params[i]->size, sizeof(float));
        }
    }
    return opt;
}

void alo_sgd_step(AloSGD* opt) {
    for (int p = 0; p < opt->num_params; p++) {
        AloTensor* param = opt->params[p];
        if (!param->grad) continue;

        for (size_t i = 0; i < param->size; i++) {
            float g = param->grad[i];
            if (opt->momentum > 0 && opt->velocity) {
                opt->velocity[p][i] = opt->momentum * opt->velocity[p][i] + g;
                g = opt->velocity[p][i];
            }
            param->data[i] -= opt->lr * g;
        }
    }
}

void alo_sgd_free(AloSGD* opt) {
    if (!opt) return;
    if (opt->velocity) {
        for (int i = 0; i < opt->num_params; i++)
            if (opt->velocity[i]) free(opt->velocity[i]);
        free(opt->velocity);
    }
    free(opt);
}
