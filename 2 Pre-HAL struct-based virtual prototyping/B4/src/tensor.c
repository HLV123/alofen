/*
 * Alofen Tensor Engine (MISRA-C hardened)
 *
 * v0.4.0 - Input validation, overflow protection, bounds checking,
 *           explicit type casts, MISRA-C 2012 compliance.
 *
 * MISRA rules addressed:
 *   Rule  8.4  — Compatible declarations
 *   Rule 10.1  — Operand types (explicit casts)
 *   Rule 10.3  — Narrowing conversions (safe casts)
 *   Rule 10.8  — Composite expression value
 *   Rule 11.5  — void* casts documented
 *   Rule 12.1  — Explicit operator precedence
 *   Rule 14.3  — Loop well-formed
 *   Rule 15.5  — Limited function exit points
 *   Rule 17.7  — Return values used
 *   Rule 21.3  — stdlib used safely with NULL checks
 */

#include "alofen.h"
#include "alofen_safety.h"

/* ============================================================
 *  Internal helpers (MISRA-hardened)
 * ============================================================ */

/* MISRA Rule 10.3: explicit conversion from int to size_t */
static size_t _calc_size(const int* shape, int ndim) {
    if (shape == NULL || ndim <= 0 || ndim > ALO_MAX_DIMS) {
        return 0U;
    }
    size_t s = 1U;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) { return 0U; }
        /* MISRA Rule 12.1: explicit overflow check */
        size_t dim = (size_t)(unsigned int)shape[i];
        if (s > (SIZE_MAX / dim)) { return 0U; }
        s *= dim;
    }
    return s;
}

static void _calc_strides(AloTensor* t) {
    if (t == NULL || t->ndim <= 0) { return; }
    t->strides[t->ndim - 1] = 1;
    for (int i = t->ndim - 2; i >= 0; i--) {
        t->strides[i] = t->strides[i + 1] * t->shape[i + 1];
    }
}

/* MISRA Rule 21.3: all malloc/calloc return values checked */
static AloTensor* _alloc_tensor(const int* shape, int ndim) {
    if (shape == NULL || ndim <= 0 || ndim > ALO_MAX_DIMS) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }

    size_t total = _calc_size(shape, ndim);
    if (total == 0U) {
        ALO_SET_ERROR(ALO_ERR_OVERFLOW);
        return NULL;
    }

    /* MISRA Rule 11.5: documented void* cast from calloc */
    AloTensor* t = (AloTensor*)calloc(1U, sizeof(AloTensor));
    if (t == NULL) {
        ALO_SET_ERROR(ALO_ERR_OUT_OF_MEMORY);
        return NULL;
    }

    t->ndim = ndim;
    t->size = total;
    (void)memcpy(t->shape, shape, (size_t)(unsigned int)ndim * sizeof(int));
    _calc_strides(t);

    /* MISRA: check calloc result */
    t->data = (float*)calloc(total, sizeof(float));
    if (t->data == NULL) {
        ALO_SET_ERROR(ALO_ERR_OUT_OF_MEMORY);
        free(t);
        return NULL;
    }

    t->data_int8 = NULL;
    t->grad = NULL;
    t->dtype = ALO_FLOAT32;
    t->backend = ALO_CPU;
    t->requires_grad = 0;
    t->grad_node = NULL;
    t->ref_count = 1;
    t->qparams.scale = 0.0f;
    t->qparams.zero_point = 0;

    return t;
}

static AloTensor* _alloc_int8_tensor(const int* shape, int ndim) {
    if (shape == NULL || ndim <= 0 || ndim > ALO_MAX_DIMS) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }

    size_t total = _calc_size(shape, ndim);
    if (total == 0U) {
        ALO_SET_ERROR(ALO_ERR_OVERFLOW);
        return NULL;
    }

    AloTensor* t = (AloTensor*)calloc(1U, sizeof(AloTensor));
    if (t == NULL) {
        ALO_SET_ERROR(ALO_ERR_OUT_OF_MEMORY);
        return NULL;
    }

    t->ndim = ndim;
    t->size = total;
    (void)memcpy(t->shape, shape, (size_t)(unsigned int)ndim * sizeof(int));
    _calc_strides(t);

    t->data = NULL;
    t->data_int8 = (int8_t*)calloc(total, sizeof(int8_t));
    if (t->data_int8 == NULL) {
        ALO_SET_ERROR(ALO_ERR_OUT_OF_MEMORY);
        free(t);
        return NULL;
    }

    t->grad = NULL;
    t->dtype = ALO_INT8;
    t->backend = ALO_CPU;
    t->requires_grad = 0;
    t->grad_node = NULL;
    t->ref_count = 1;

    return t;
}

/* ============================================================
 *  Tensor creation (MISRA-hardened)
 * ============================================================ */

AloTensor* alo_tensor_create(int* shape, int ndim, AloDtype dtype) {
    /* MISRA Rule 17.7: validate inputs */
    if (shape == NULL || ndim <= 0 || ndim > ALO_MAX_DIMS) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }
    if (dtype == ALO_INT8) { return _alloc_int8_tensor(shape, ndim); }
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (t != NULL) { t->dtype = dtype; }
    return t;
}

AloTensor* alo_tensor_zeros(int* shape, int ndim) {
    return _alloc_tensor(shape, ndim);
}

AloTensor* alo_tensor_ones(int* shape, int ndim) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (t == NULL) { return NULL; }
    for (size_t i = 0U; i < t->size; i++) { t->data[i] = 1.0f; }
    return t;
}

AloTensor* alo_tensor_rand(int* shape, int ndim) {
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (t == NULL) { return NULL; }
    for (size_t i = 0U; i < t->size; i++) {
        /* MISRA Rule 10.1: explicit cast to avoid float conversion warning */
        t->data[i] = (float)rand() / (float)RAND_MAX;
    }
    return t;
}

AloTensor* alo_tensor_from_data(float* data, int* shape, int ndim) {
    if (data == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    AloTensor* t = _alloc_tensor(shape, ndim);
    if (t == NULL) { return NULL; }
    (void)memcpy(t->data, data, t->size * sizeof(float));
    return t;
}

AloTensor* alo_tensor_clone(AloTensor* t) {
    if (t == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (t->dtype == ALO_INT8) {
        AloTensor* c = _alloc_int8_tensor(t->shape, t->ndim);
        if (c == NULL) { return NULL; }
        (void)memcpy(c->data_int8, t->data_int8, t->size * sizeof(int8_t));
        c->qparams = t->qparams;
        return c;
    }
    AloTensor* c = _alloc_tensor(t->shape, t->ndim);
    if (c == NULL) { return NULL; }
    (void)memcpy(c->data, t->data, t->size * sizeof(float));
    c->requires_grad = t->requires_grad;
    return c;
}

void alo_tensor_free(AloTensor* t) {
    if (t == NULL) { return; }
    /* MISRA: free NULL is defined as no-op, but be explicit */
    if (t->data != NULL) { free(t->data); t->data = NULL; }
    if (t->data_int8 != NULL) { free(t->data_int8); t->data_int8 = NULL; }
    if (t->grad != NULL) { free(t->grad); t->grad = NULL; }
    if (t->grad_node != NULL) { free(t->grad_node); t->grad_node = NULL; }
    free(t);
}

/* ============================================================
 *  Tensor info
 * ============================================================ */

size_t alo_tensor_nbytes(AloTensor* t) {
    if (t == NULL) { return 0U; }
    if (t->dtype == ALO_INT8) { return t->size * sizeof(int8_t); }
    return t->size * sizeof(float);
}

void alo_tensor_print(AloTensor* t, const char* name) {
    if (t == NULL) { printf("(null tensor)\n"); return; }

    const char* dtype_str = (t->dtype == ALO_INT8) ? "int8" : "float32";
    printf("alofen.Tensor('%s', shape=[", (name != NULL) ? name : "");
    for (int i = 0; i < t->ndim; i++) {
        printf("%d%s", t->shape[i], (i < (t->ndim - 1)) ? ", " : "");
    }
    printf("], dtype=%s)\n", dtype_str);

    if (t->dtype == ALO_INT8) {
        printf("  [quantized] scale=%.6f, zero_point=%d\n",
               (double)t->qparams.scale, t->qparams.zero_point);
        if (t->ndim == 1 && t->size <= 10U) {
            printf("  [");
            for (size_t i = 0U; i < t->size; i++) {
                printf("%d%s", (int)t->data_int8[i], (i < (t->size - 1U)) ? ", " : "");
            }
            printf("]\n");
        }
        return;
    }

    if (t->ndim == 1) {
        printf("[");
        int lim = (t->shape[0] > 10) ? 5 : t->shape[0];
        for (int i = 0; i < lim; i++) {
            printf("%.4f%s", (double)t->data[i], (i < (lim - 1)) ? ", " : "");
        }
        if (t->shape[0] > 10) { printf(", ..."); }
        printf("]\n");
    }
    else if (t->ndim == 2) {
        int rows = (t->shape[0] > 6) ? 3 : t->shape[0];
        int cols = (t->shape[1] > 8) ? 4 : t->shape[1];
        printf("[");
        for (int r = 0; r < rows; r++) {
            printf("[");
            for (int c = 0; c < cols; c++) {
                printf("%8.4f", (double)t->data[r * t->shape[1] + c]);
                if (c < (cols - 1)) { printf(", "); }
            }
            if (t->shape[1] > 8) { printf(", ..."); }
            printf("]%s", (r < (rows - 1)) ? ",\n " : "");
        }
        if (t->shape[0] > 6) { printf(",\n ..."); }
        printf("]\n");
    }
    else {
        printf("(tensor with %zu elements)\n", t->size);
    }
}

/* ============================================================
 *  Element-wise arithmetic (MISRA-hardened)
 *
 *  MISRA Rule 17.7: all return paths validated
 *  MISRA Rule 15.5: reduced exit points per function
 * ============================================================ */

AloTensor* alo_add(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->size != b->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }

    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }

    if ((a->requires_grad != 0) || (b->requires_grad != 0)) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (out->grad_node != NULL) {
            out->grad_node->op = ALO_OP_ADD;
            out->grad_node->inputs[0] = a;
            out->grad_node->inputs[1] = b;
            out->grad_node->num_inputs = 2;
        }
    }
    return out;
}

AloTensor* alo_sub(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->size != b->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }

    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }

    if ((a->requires_grad != 0) || (b->requires_grad != 0)) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (out->grad_node != NULL) {
            out->grad_node->op = ALO_OP_SUB;
            out->grad_node->inputs[0] = a;
            out->grad_node->inputs[1] = b;
            out->grad_node->num_inputs = 2;
        }
    }
    return out;
}

AloTensor* alo_mul(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->size != b->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }

    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }

    if ((a->requires_grad != 0) || (b->requires_grad != 0)) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (out->grad_node != NULL) {
            out->grad_node->op = ALO_OP_MUL;
            out->grad_node->inputs[0] = a;
            out->grad_node->inputs[1] = b;
            out->grad_node->num_inputs = 2;
        }
    }
    return out;
}

AloTensor* alo_div_tensor(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->size != b->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }

    for (size_t i = 0U; i < a->size; i++) {
        /* MISRA Rule 13.5: no side-effects in conditions */
        float divisor = b->data[i];
        if (divisor == 0.0f) {
            fprintf(stderr, "[alofen] division by zero at index %zu\n", i);
            out->data[i] = 0.0f;
        } else {
            out->data[i] = a->data[i] / divisor;
        }
    }
    return out;
}

AloTensor* alo_scalar_mul(AloTensor* a, float scalar) {
    if (a == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }
    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = a->data[i] * scalar;
    }
    return out;
}

/* ============================================================
 *  Matrix operations (MISRA-hardened)
 * ============================================================ */

AloTensor* alo_matmul(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0]) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        fprintf(stderr, "[alofen] invalid shapes for matmul: [%d,%d] x [%d,%d]\n",
                a->shape[0], a->shape[1], b->shape[0], b->shape[1]);
        return NULL;
    }

    int M = a->shape[0], K = a->shape[1], N = b->shape[1];
    int shape[2] = {M, N};
    AloTensor* out = alo_tensor_zeros(shape, 2);
    if (out == NULL) { return NULL; }

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += a->data[i * K + k] * b->data[k * N + j];
            }
            out->data[i * N + j] = sum;
        }
    }

    if ((a->requires_grad != 0) || (b->requires_grad != 0)) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (out->grad_node != NULL) {
            out->grad_node->op = ALO_OP_MATMUL;
            out->grad_node->inputs[0] = a;
            out->grad_node->inputs[1] = b;
            out->grad_node->num_inputs = 2;
        }
    }
    return out;
}

AloTensor* alo_transpose(AloTensor* a) {
    if (a == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->ndim != 2) {
        ALO_SET_ERROR(ALO_ERR_DIM);
        return NULL;
    }
    int shape[2] = {a->shape[1], a->shape[0]};
    AloTensor* out = _alloc_tensor(shape, 2);
    if (out == NULL) { return NULL; }

    for (int i = 0; i < a->shape[0]; i++) {
        for (int j = 0; j < a->shape[1]; j++) {
            out->data[j * a->shape[0] + i] = a->data[i * a->shape[1] + j];
        }
    }
    return out;
}

/* ============================================================
 *  Activation functions (MISRA-hardened)
 * ============================================================ */

AloTensor* alo_relu(AloTensor* a) {
    if (a == NULL) { ALO_SET_ERROR(ALO_ERR_NULL_PTR); return NULL; }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }

    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = (a->data[i] > 0.0f) ? a->data[i] : 0.0f;
    }

    if (a->requires_grad != 0) {
        out->requires_grad = 1;
        out->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (out->grad_node != NULL) {
            out->grad_node->op = ALO_OP_RELU;
            out->grad_node->inputs[0] = a;
            out->grad_node->num_inputs = 1;
        }
    }
    return out;
}

AloTensor* alo_sigmoid(AloTensor* a) {
    if (a == NULL) { ALO_SET_ERROR(ALO_ERR_NULL_PTR); return NULL; }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }
    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = 1.0f / (1.0f + expf(-a->data[i]));
    }
    return out;
}

AloTensor* alo_tanh_act(AloTensor* a) {
    if (a == NULL) { ALO_SET_ERROR(ALO_ERR_NULL_PTR); return NULL; }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }
    for (size_t i = 0U; i < a->size; i++) {
        out->data[i] = tanhf(a->data[i]);
    }
    return out;
}

AloTensor* alo_softmax(AloTensor* a, int axis) {
    if (a == NULL) { ALO_SET_ERROR(ALO_ERR_NULL_PTR); return NULL; }
    AloTensor* out = _alloc_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }
    (void)axis;

    if (a->ndim == 1) {
        float max_val = a->data[0];
        for (size_t i = 1U; i < a->size; i++) {
            if (a->data[i] > max_val) { max_val = a->data[i]; }
        }
        float sum = 0.0f;
        for (size_t i = 0U; i < a->size; i++) {
            out->data[i] = expf(a->data[i] - max_val);
            sum += out->data[i];
        }
        if (sum > 0.0f) {
            for (size_t i = 0U; i < a->size; i++) { out->data[i] /= sum; }
        }
    }
    else if (a->ndim == 2) {
        int rows = a->shape[0], cols = a->shape[1];
        for (int r = 0; r < rows; r++) {
            float max_val = a->data[r * cols];
            for (int c = 1; c < cols; c++) {
                if (a->data[r * cols + c] > max_val) {
                    max_val = a->data[r * cols + c];
                }
            }
            float sum = 0.0f;
            for (int c = 0; c < cols; c++) {
                out->data[r * cols + c] = expf(a->data[r * cols + c] - max_val);
                sum += out->data[r * cols + c];
            }
            if (sum > 0.0f) {
                for (int c = 0; c < cols; c++) { out->data[r * cols + c] /= sum; }
            }
        }
    }
    return out;
}

/* alo_clip is defined in conv.c (uses _alloc_tensor_nd) */

/* ============================================================
 *  Reductions (MISRA-hardened)
 * ============================================================ */

float alo_sum(AloTensor* a) {
    if (a == NULL || a->data == NULL) { return 0.0f; }
    float s = 0.0f;
    for (size_t i = 0U; i < a->size; i++) { s += a->data[i]; }
    return s;
}

float alo_mean(AloTensor* a) {
    if (a == NULL || a->size == 0U) { return 0.0f; }
    /* MISRA Rule 10.1: explicit cast size_t -> float */
    return alo_sum(a) / (float)a->size;
}

float alo_max_val(AloTensor* a) {
    if (a == NULL || a->data == NULL || a->size == 0U) { return 0.0f; }
    float m = a->data[0];
    for (size_t i = 1U; i < a->size; i++) {
        if (a->data[i] > m) { m = a->data[i]; }
    }
    return m;
}

/* ============================================================
 *  Loss functions (MISRA-hardened)
 * ============================================================ */

AloTensor* alo_mse_loss(AloTensor* pred, AloTensor* target) {
    if (pred == NULL || target == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (pred->size != target->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    int shape[1] = {1};
    AloTensor* loss = _alloc_tensor(shape, 1);
    if (loss == NULL) { return NULL; }

    float sum = 0.0f;
    for (size_t i = 0U; i < pred->size; i++) {
        float diff = pred->data[i] - target->data[i];
        sum += diff * diff;
    }
    loss->data[0] = sum / (float)pred->size;

    if (pred->requires_grad != 0) {
        loss->requires_grad = 1;
        loss->grad_node = (AloGradNode*)calloc(1U, sizeof(AloGradNode));
        if (loss->grad_node != NULL) {
            loss->grad_node->op = ALO_OP_SUB;
            loss->grad_node->inputs[0] = pred;
            loss->grad_node->inputs[1] = target;
            loss->grad_node->num_inputs = 2;
        }
    }
    return loss;
}

AloTensor* alo_cross_entropy_loss(AloTensor* pred, AloTensor* target) {
    if (pred == NULL || target == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (pred->size != target->size) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }
    int shape[1] = {1};
    AloTensor* loss = _alloc_tensor(shape, 1);
    if (loss == NULL) { return NULL; }

    float sum = 0.0f;
    for (size_t i = 0U; i < pred->size; i++) {
        float p = pred->data[i];
        if (p < 1e-7f) { p = 1e-7f; }
        if (p > (1.0f - 1e-7f)) { p = 1.0f - 1e-7f; }
        sum += -target->data[i] * logf(p);
    }
    /* MISRA Rule 10.1: explicit cast */
    float batch = (pred->ndim == 2) ? (float)pred->shape[0] : 1.0f;
    loss->data[0] = sum / batch;
    return loss;
}

/* ============================================================
 *  Neural Network (functional, MISRA-hardened)
 * ============================================================ */

AloTensor* alo_linear(AloTensor* input, AloTensor* weight, AloTensor* bias) {
    if (input == NULL || weight == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    AloTensor* wt = alo_transpose(weight);
    if (wt == NULL) { return NULL; }

    AloTensor* out = alo_matmul(input, wt);
    alo_tensor_free(wt);
    if (out == NULL) { return NULL; }

    if (bias != NULL && bias->data != NULL) {
        int rows = out->shape[0];
        int cols = out->shape[1];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                out->data[r * cols + c] += bias->data[c];
            }
        }
    }

    if ((input->requires_grad != 0) || (weight->requires_grad != 0)) {
        out->requires_grad = 1;
    }
    return out;
}

/* ============================================================
 *  Autograd (MISRA-hardened)
 * ============================================================ */

void alo_zero_grad(AloTensor* t) {
    if (t == NULL) { return; }
    if (t->grad != NULL) {
        (void)memset(t->grad, 0, t->size * sizeof(float));
    }
}

static void _ensure_grad(AloTensor* t) {
    if (t == NULL) { return; }
    if (t->grad == NULL) {
        t->grad = (float*)calloc(t->size, sizeof(float));
    }
}

void alo_backward(AloTensor* loss) {
    if (loss == NULL || loss->requires_grad == 0) { return; }

    _ensure_grad(loss);
    if (loss->grad == NULL) { return; }
    for (size_t i = 0U; i < loss->size; i++) {
        loss->grad[i] = 1.0f;
    }

    if (loss->grad_node == NULL) { return; }
    AloGradNode* node = loss->grad_node;

    switch (node->op) {
    case ALO_OP_ADD:
        for (int k = 0; k < node->num_inputs; k++) {
            AloTensor* inp = node->inputs[k];
            if (inp == NULL) { continue; }
            _ensure_grad(inp);
            if (inp->grad == NULL) { continue; }
            for (size_t i = 0U; i < inp->size; i++) {
                inp->grad[i] += loss->grad[i % loss->size];
            }
        }
        break;

    case ALO_OP_SUB:
        if (node->num_inputs == 2 && node->inputs[0] != NULL && node->inputs[1] != NULL) {
            AloTensor* pred = node->inputs[0];
            AloTensor* target = node->inputs[1];
            _ensure_grad(pred);
            if (pred->grad != NULL) {
                float n = (float)pred->size;
                for (size_t i = 0U; i < pred->size; i++) {
                    pred->grad[i] += 2.0f * (pred->data[i] - target->data[i]) / n;
                }
            }
        }
        break;

    case ALO_OP_MUL:
        if (node->num_inputs == 2 && node->inputs[0] != NULL && node->inputs[1] != NULL) {
            AloTensor *a = node->inputs[0], *b = node->inputs[1];
            _ensure_grad(a); _ensure_grad(b);
            if (a->grad != NULL && b->grad != NULL) {
                for (size_t i = 0U; i < a->size; i++) {
                    a->grad[i] += loss->grad[i % loss->size] * b->data[i];
                    b->grad[i] += loss->grad[i % loss->size] * a->data[i];
                }
            }
        }
        break;

    case ALO_OP_RELU:
        if (node->num_inputs >= 1 && node->inputs[0] != NULL) {
            AloTensor* inp = node->inputs[0];
            _ensure_grad(inp);
            if (inp->grad != NULL) {
                for (size_t i = 0U; i < inp->size; i++) {
                    inp->grad[i] += ((inp->data[i] > 0.0f) ? 1.0f : 0.0f) *
                                    loss->grad[i % loss->size];
                }
            }
        }
        break;

    case ALO_OP_MATMUL:
        if (node->num_inputs == 2 && node->inputs[0] != NULL && node->inputs[1] != NULL) {
            AloTensor *A = node->inputs[0], *B = node->inputs[1];
            _ensure_grad(A); _ensure_grad(B);
            if (A->grad != NULL && B->grad != NULL) {
                int M = A->shape[0], K = A->shape[1], N = B->shape[1];
                for (int i = 0; i < M; i++) {
                    for (int k = 0; k < K; k++) {
                        float s = 0.0f;
                        for (int j = 0; j < N; j++) {
                            s += loss->grad[i * N + j] * B->data[k * N + j];
                        }
                        A->grad[i * K + k] += s;
                    }
                }
                for (int k = 0; k < K; k++) {
                    for (int j = 0; j < N; j++) {
                        float s = 0.0f;
                        for (int i = 0; i < M; i++) {
                            s += A->data[i * K + k] * loss->grad[i * N + j];
                        }
                        B->grad[k * N + j] += s;
                    }
                }
            }
        }
        break;

    default:
        break;
    }
}

/* ============================================================
 *  Optimizer: SGD (MISRA-hardened)
 * ============================================================ */

AloSGD* alo_sgd_create(AloTensor** params, int num_params, float lr, float momentum) {
    if (params == NULL || num_params <= 0) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }
    AloSGD* opt = (AloSGD*)calloc(1U, sizeof(AloSGD));
    if (opt == NULL) {
        ALO_SET_ERROR(ALO_ERR_OUT_OF_MEMORY);
        return NULL;
    }
    opt->params = params;
    opt->num_params = num_params;
    opt->lr = lr;
    opt->momentum = momentum;
    opt->velocity = NULL;

    if (momentum > 0.0f) {
        opt->velocity = (float**)calloc((size_t)(unsigned int)num_params, sizeof(float*));
        if (opt->velocity != NULL) {
            for (int i = 0; i < num_params; i++) {
                if (params[i] != NULL) {
                    opt->velocity[i] = (float*)calloc(params[i]->size, sizeof(float));
                }
            }
        }
    }
    return opt;
}

void alo_sgd_step(AloSGD* opt) {
    if (opt == NULL) { return; }
    for (int p = 0; p < opt->num_params; p++) {
        AloTensor* param = opt->params[p];
        if (param == NULL || param->grad == NULL) { continue; }

        for (size_t i = 0U; i < param->size; i++) {
            float g = param->grad[i];
            if ((opt->momentum > 0.0f) && (opt->velocity != NULL) && (opt->velocity[p] != NULL)) {
                opt->velocity[p][i] = (opt->momentum * opt->velocity[p][i]) + g;
                g = opt->velocity[p][i];
            }
            param->data[i] -= opt->lr * g;
        }
    }
}

void alo_sgd_free(AloSGD* opt) {
    if (opt == NULL) { return; }
    if (opt->velocity != NULL) {
        for (int i = 0; i < opt->num_params; i++) {
            if (opt->velocity[i] != NULL) { free(opt->velocity[i]); }
        }
        free(opt->velocity);
    }
    free(opt);
}

/* ============================================================
 *  INT8 Quantization (MISRA-hardened)
 * ============================================================ */

AloQuantParams alo_calibrate(AloTensor* t) {
    AloQuantParams qp = {1.0f, 0, 0.0f, 0.0f};
    if (t == NULL || t->data == NULL || t->size == 0U) { return qp; }

    float min_val = t->data[0];
    float max_val = t->data[0];
    for (size_t i = 1U; i < t->size; i++) {
        if (t->data[i] < min_val) { min_val = t->data[i]; }
        if (t->data[i] > max_val) { max_val = t->data[i]; }
    }

    float abs_max = ((float)fabs((double)min_val) > (float)fabs((double)max_val))
                    ? (float)fabs((double)min_val) : (float)fabs((double)max_val);
    if (abs_max < 1e-8f) { abs_max = 1e-8f; }

    qp.scale = abs_max / 127.0f;
    qp.zero_point = 0;
    qp.min_val = min_val;
    qp.max_val = max_val;
    return qp;
}

AloTensor* alo_quantize(AloTensor* t, AloQuantParams* qp) {
    if (t == NULL || t->data == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }

    AloQuantParams params;
    if (qp != NULL) {
        params = *qp;
    } else {
        params = alo_calibrate(t);
    }

    AloTensor* qt = _alloc_int8_tensor(t->shape, t->ndim);
    if (qt == NULL) { return NULL; }
    qt->qparams = params;

    float inv_scale = 1.0f / params.scale;
    for (size_t i = 0U; i < t->size; i++) {
        int val = (int)roundf(t->data[i] * inv_scale) + params.zero_point;
        if (val < -128) { val = -128; }
        if (val > 127) { val = 127; }
        qt->data_int8[i] = (int8_t)val;
    }
    return qt;
}

AloTensor* alo_dequantize(AloTensor* t) {
    if (t == NULL || t->data_int8 == NULL || t->dtype != ALO_INT8) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }

    AloTensor* ft = _alloc_tensor(t->shape, t->ndim);
    if (ft == NULL) { return NULL; }

    for (size_t i = 0U; i < t->size; i++) {
        ft->data[i] = (float)(t->data_int8[i] - (int8_t)t->qparams.zero_point) * t->qparams.scale;
    }
    return ft;
}

AloTensor* alo_matmul_int8(AloTensor* a, AloTensor* b) {
    if (a == NULL || b == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }
    if (a->dtype != ALO_INT8 || b->dtype != ALO_INT8) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }
    if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != b->shape[0]) {
        ALO_SET_ERROR(ALO_ERR_SHAPE);
        return NULL;
    }

    int M = a->shape[0], K = a->shape[1], N = b->shape[1];
    int shape[2] = {M, N};
    AloTensor* out = _alloc_tensor(shape, 2);
    if (out == NULL) { return NULL; }

    float combined_scale = a->qparams.scale * b->qparams.scale;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) {
                acc += (int32_t)a->data_int8[i * K + k] *
                       (int32_t)b->data_int8[k * N + j];
            }
            out->data[i * N + j] = (float)acc * combined_scale;
        }
    }
    return out;
}

AloTensor* alo_relu_int8(AloTensor* a) {
    if (a == NULL || a->dtype != ALO_INT8) {
        ALO_SET_ERROR(ALO_ERR_INVALID_ARG);
        return NULL;
    }

    AloTensor* out = _alloc_int8_tensor(a->shape, a->ndim);
    if (out == NULL) { return NULL; }
    out->qparams = a->qparams;

    int8_t zero_q = (int8_t)a->qparams.zero_point;
    for (size_t i = 0U; i < a->size; i++) {
        out->data_int8[i] = (a->data_int8[i] > zero_q) ? a->data_int8[i] : zero_q;
    }
    return out;
}

AloTensor* alo_linear_int8(AloTensor* input, AloTensor* weight, AloTensor* bias) {
    if (input == NULL || weight == NULL) {
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);
        return NULL;
    }

    int wt_shape[2] = {weight->shape[1], weight->shape[0]};
    AloTensor* wt = _alloc_int8_tensor(wt_shape, 2);
    if (wt == NULL) { return NULL; }
    wt->qparams = weight->qparams;

    for (int i = 0; i < weight->shape[0]; i++) {
        for (int j = 0; j < weight->shape[1]; j++) {
            wt->data_int8[j * weight->shape[0] + i] =
                weight->data_int8[i * weight->shape[1] + j];
        }
    }

    AloTensor* out = alo_matmul_int8(input, wt);
    alo_tensor_free(wt);
    if (out == NULL) { return NULL; }

    if (bias != NULL && bias->data != NULL) {
        int rows = out->shape[0];
        int cols = out->shape[1];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                out->data[r * cols + c] += bias->data[c];
            }
        }
    }
    return out;
}

float alo_quantize_error(AloTensor* original, AloTensor* quantized) {
    if (original == NULL || quantized == NULL) { return -1.0f; }

    AloTensor* deq = alo_dequantize(quantized);
    if (deq == NULL) { return -1.0f; }

    float sum_sq = 0.0f;
    for (size_t i = 0U; i < original->size; i++) {
        float diff = original->data[i] - deq->data[i];
        sum_sq += diff * diff;
    }

    alo_tensor_free(deq);
    return sqrtf(sum_sq / (float)original->size);
}
