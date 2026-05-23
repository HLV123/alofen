/*
 * Alofen Safety Module Implementation
 * MISRA-C 2012 compliance utilities
 *
 * Provides:
 *   - Global error state management
 *   - Configurable logging
 *   - Runtime diagnostics
 */

#include "alofen.h"
#include "alofen_safety.h"
#include <string.h>
#include <stdio.h>

/* ============================================================
 *  Global error state (single-threaded; for multi-threaded
 *  use __thread or pthread_key)
 * ============================================================ */

static AloErrorState g_error_state = {
    .last_error = ALO_OK,
    .last_func  = NULL,
    .last_file  = NULL,
    .last_line  = 0,
    .log_level  = ALO_DEFAULT_LOG_LEVEL,
};

AloErrorState* alo_get_error_state(void) {
    return &g_error_state;
}

void alo_set_log_level(AloLogLevel level) {
    g_error_state.log_level = level;
}

AloStatus alo_get_last_error(void) {
    return g_error_state.last_error;
}

const char* alo_get_last_error_str(void) {
    return alo_status_str(g_error_state.last_error);
}

/* ============================================================
 *  Safe size calculation with overflow detection
 * ============================================================ */

size_t alo_calc_size_safe(const int* shape, int ndim) {
    if (shape == NULL || ndim <= 0 || ndim > ALO_MAX_DIMS) {
        return 0U;
    }
    size_t total = 1U;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) return 0U;
        size_t dim = (size_t)shape[i];
        size_t next = alo_safe_mul(total, dim);
        if (next == 0U && total != 0U && dim != 0U) {
            /* overflow detected */
            return 0U;
        }
        total = next;
    }
    return total;
}

/* ============================================================
 *  Tensor validation
 * ============================================================ */

int alo_validate_tensor(const AloTensor* t) {
    if (t == NULL) return ALO_ERR_NULL_PTR;
    if (t->ndim <= 0 || t->ndim > ALO_MAX_DIMS) return ALO_ERR_DIM;
    if (t->size == 0U) return ALO_ERR_SHAPE;
    if (t->dtype == ALO_FLOAT32 && t->data == NULL) return ALO_ERR_NULL_PTR;
    if (t->dtype == ALO_INT8 && t->data_int8 == NULL) return ALO_ERR_NULL_PTR;

    /* Verify size matches shape product */
    size_t expected = alo_calc_size_safe(t->shape, t->ndim);
    if (expected != t->size) return ALO_ERR_SHAPE;

    return ALO_OK;
}

/* Validate two tensors have same shape */
int alo_validate_same_shape(const AloTensor* a, const AloTensor* b) {
    AloStatus s;
    s = alo_validate_tensor(a);
    if (s != ALO_OK) return s;
    s = alo_validate_tensor(b);
    if (s != ALO_OK) return s;
    if (a->ndim != b->ndim) return ALO_ERR_SHAPE;
    for (int i = 0; i < a->ndim; i++) {
        if (a->shape[i] != b->shape[i]) return ALO_ERR_SHAPE;
    }
    return ALO_OK;
}

/* Validate tensor is 4D [N,C,H,W] */
int alo_validate_4d(const AloTensor* t) {
    AloStatus s = alo_validate_tensor(t);
    if (s != ALO_OK) return s;
    if (t->ndim != 4) return ALO_ERR_DIM;
    return ALO_OK;
}

/* ============================================================
 *  Graph validation
 * ============================================================ */

int alo_validate_graph(const AloGraph* g) {
    if (g == NULL) return ALO_ERR_NULL_PTR;
    if (g->num_nodes < 0 || g->num_nodes > ALO_MAX_GRAPH_NODES) return ALO_ERR_GRAPH;
    if (g->num_tensors < 0 || g->num_tensors > ALO_MAX_TENSORS) return ALO_ERR_GRAPH;
    if (g->num_inputs <= 0) return ALO_ERR_GRAPH;
    if (g->num_outputs <= 0) return ALO_ERR_GRAPH;

    /* Validate tensor references */
    for (int i = 0; i < g->num_nodes; i++) {
        const AloGraphNode* n = &g->nodes[i];
        if (n->dead) continue;
        for (int j = 0; j < n->num_inputs; j++) {
            if (n->input_ids[j] < 0 || n->input_ids[j] >= g->num_tensors) {
                return ALO_ERR_BOUNDS;
            }
        }
        for (int j = 0; j < n->num_outputs; j++) {
            if (n->output_ids[j] < 0 || n->output_ids[j] >= g->num_tensors) {
                return ALO_ERR_BOUNDS;
            }
        }
    }
    return ALO_OK;
}

/* ============================================================
 *  Memory pool validation
 * ============================================================ */

int alo_validate_pool(const AloMemPool* pool) {
    if (pool == NULL) return ALO_ERR_NULL_PTR;
    if (pool->buffer == NULL) return ALO_ERR_NULL_PTR;
    if (pool->offset > pool->capacity) return ALO_ERR_POOL_FULL;
    return ALO_OK;
}

/* ============================================================
 *  Runtime diagnostics
 * ============================================================ */

void alo_print_diagnostics(void) {
    printf("\n  ALOFEN RUNTIME DIAGNOSTICS\n");
    printf("  ==========================\n");
    printf("  sizeof(AloTensor)    : %zu bytes\n", sizeof(AloTensor));
    printf("  sizeof(AloGraphNode) : %zu bytes\n", sizeof(AloGraphNode));
    printf("  sizeof(AloGraph)     : %zu bytes\n", sizeof(AloGraph));
    printf("  sizeof(float)        : %zu bytes\n", sizeof(float));
    printf("  sizeof(int)          : %zu bytes\n", sizeof(int));
    printf("  sizeof(size_t)       : %zu bytes\n", sizeof(size_t));
    printf("  sizeof(void*)        : %zu bytes\n", sizeof(void*));
    printf("  ALO_MAX_DIMS         : %d\n", ALO_MAX_DIMS);
    printf("  ALO_MAX_GRAPH_NODES  : %d\n", ALO_MAX_GRAPH_NODES);
    printf("  ALO_MAX_TENSORS      : %d\n", ALO_MAX_TENSORS);
    printf("  Last error           : %s\n", alo_status_str(g_error_state.last_error));
    printf("  Log level            : %d\n", (int)g_error_state.log_level);
    printf("\n");
}
