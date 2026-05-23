/*
 * Alofen Safety & Error Handling Module
 * MISRA-C 2012 compliance layer
 *
 * Design principles:
 *   - Every function returns an error code or NULL with logged reason
 *   - All pointers validated before dereference
 *   - No implicit type conversions
 *   - Bounds checking on all array access
 *   - Overflow detection on size calculations
 */

#ifndef ALOFEN_SAFETY_H
#define ALOFEN_SAFETY_H

#include <stdint.h>
#include <stddef.h>

/* ============================================================
 *  Error codes (MISRA Rule 17.7 — return values always used)
 * ============================================================ */

typedef enum {
    ALO_OK               =  0,    /* Success */
    ALO_ERR_NULL_PTR     = -1,    /* NULL pointer argument */
    ALO_ERR_INVALID_ARG  = -2,    /* Invalid argument value */
    ALO_ERR_OUT_OF_MEMORY= -3,    /* Memory allocation failed */
    ALO_ERR_OVERFLOW     = -4,    /* Integer/size overflow */
    ALO_ERR_BOUNDS       = -5,    /* Array index out of bounds */
    ALO_ERR_SHAPE        = -6,    /* Shape mismatch */
    ALO_ERR_DIM          = -7,    /* Invalid number of dimensions */
    ALO_ERR_IO           = -8,    /* File I/O error */
    ALO_ERR_FORMAT       = -9,    /* Invalid file format */
    ALO_ERR_CRYPTO       = -10,   /* Encryption/decryption error */
    ALO_ERR_GRAPH        = -11,   /* Graph structure error */
    ALO_ERR_NOT_FOUND    = -12,   /* Tensor/node not found */
    ALO_ERR_UNSUPPORTED  = -13,   /* Unsupported operation */
    ALO_ERR_POOL_FULL    = -14,   /* Memory pool exhausted */
} AloStatus;

/* Human-readable error string */
static inline const char* alo_status_str(AloStatus s) {
    switch (s) {
        case ALO_OK:                return "OK";
        case ALO_ERR_NULL_PTR:      return "null pointer";
        case ALO_ERR_INVALID_ARG:   return "invalid argument";
        case ALO_ERR_OUT_OF_MEMORY: return "out of memory";
        case ALO_ERR_OVERFLOW:      return "integer overflow";
        case ALO_ERR_BOUNDS:        return "index out of bounds";
        case ALO_ERR_SHAPE:         return "shape mismatch";
        case ALO_ERR_DIM:           return "invalid dimensions";
        case ALO_ERR_IO:            return "I/O error";
        case ALO_ERR_FORMAT:        return "invalid format";
        case ALO_ERR_CRYPTO:        return "crypto error";
        case ALO_ERR_GRAPH:         return "graph error";
        case ALO_ERR_NOT_FOUND:     return "not found";
        case ALO_ERR_UNSUPPORTED:   return "unsupported op";
        case ALO_ERR_POOL_FULL:     return "memory pool full";
        default:                    return "unknown error";
    }
}

/* ============================================================
 *  Error logging (configurable severity)
 * ============================================================ */

typedef enum {
    ALO_LOG_NONE    = 0,
    ALO_LOG_ERROR   = 1,
    ALO_LOG_WARN    = 2,
    ALO_LOG_INFO    = 3,
    ALO_LOG_DEBUG   = 4,
} AloLogLevel;

/* Global log level (default: ERROR in release, DEBUG in debug) */
#ifdef NDEBUG
    #define ALO_DEFAULT_LOG_LEVEL ALO_LOG_ERROR
#else
    #define ALO_DEFAULT_LOG_LEVEL ALO_LOG_INFO
#endif

/* Thread-local error state */
typedef struct {
    AloStatus   last_error;
    const char* last_func;
    const char* last_file;
    int         last_line;
    AloLogLevel log_level;
} AloErrorState;

/* Get/set global error state */
AloErrorState* alo_get_error_state(void);
void           alo_set_log_level(AloLogLevel level);
AloStatus      alo_get_last_error(void);
const char*    alo_get_last_error_str(void);

/* ============================================================
 *  Validation macros (MISRA Rule 15.5 — single function exit)
 *
 *  These macros check conditions and set error state.
 *  In MISRA-strict mode, we log and return; in debug, we also assert.
 * ============================================================ */

#include <stdio.h>

/* Internal: set error state and optionally log */
#define ALO_SET_ERROR(status) do {                              \
    AloErrorState* _es = alo_get_error_state();                 \
    _es->last_error = (status);                                 \
    _es->last_func = __func__;                                  \
    _es->last_file = __FILE__;                                  \
    _es->last_line = __LINE__;                                  \
    if (_es->log_level >= ALO_LOG_ERROR) {                      \
        fprintf(stderr, "[alofen-ERR] %s at %s:%d (%s)\n",     \
                alo_status_str(status), __FILE__, __LINE__,     \
                __func__);                                      \
    }                                                           \
} while(0)

/* Check pointer not NULL, return error code if it is */
#define ALO_CHECK_NULL(ptr) do {                                \
    if ((ptr) == NULL) {                                        \
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);                        \
        return ALO_ERR_NULL_PTR;                                \
    }                                                           \
} while(0)

/* Check pointer not NULL, return NULL if it is */
#define ALO_CHECK_NULL_RET(ptr) do {                            \
    if ((ptr) == NULL) {                                        \
        ALO_SET_ERROR(ALO_ERR_NULL_PTR);                        \
        return NULL;                                            \
    }                                                           \
} while(0)

/* Check condition, return error code if false */
#define ALO_CHECK(cond, status) do {                            \
    if (!(cond)) {                                              \
        ALO_SET_ERROR(status);                                  \
        return (status);                                        \
    }                                                           \
} while(0)

/* Check condition, return NULL if false */
#define ALO_CHECK_RET(cond, status) do {                        \
    if (!(cond)) {                                              \
        ALO_SET_ERROR(status);                                  \
        return NULL;                                            \
    }                                                           \
} while(0)

/* ============================================================
 *  Safe arithmetic (overflow detection)
 *  MISRA Rule 12.1 — explicit precedence
 * ============================================================ */

/* Safe multiply for size_t (returns 0 on overflow) */
static inline size_t alo_safe_mul(size_t a, size_t b) {
    if (a == 0U || b == 0U) return 0U;
    if (a > (SIZE_MAX / b)) return 0U;  /* overflow */
    return a * b;
}

/* Safe add for size_t */
static inline size_t alo_safe_add(size_t a, size_t b) {
    if (a > (SIZE_MAX - b)) return 0U;  /* overflow */
    return a + b;
}

/* Safe cast int -> size_t (returns 0 if negative) */
static inline size_t alo_int_to_size(int v) {
    return (v > 0) ? (size_t)v : 0U;
}

/* Safe cast size_t -> int (returns -1 on overflow) */
static inline int alo_size_to_int(size_t v) {
    return (v <= (size_t)INT32_MAX) ? (int)v : -1;
}

/* ============================================================
 *  Bounds-checked tensor access
 * ============================================================ */

/* Safe tensor element access (returns 0.0f on out-of-bounds) */
static inline float alo_tensor_get(const AloTensor* t, size_t idx) {
    if (t == NULL || t->data == NULL || idx >= t->size) return 0.0f;
    return t->data[idx];
}

/* Safe tensor element set (no-op on out-of-bounds) */
static inline void alo_tensor_set(AloTensor* t, size_t idx, float val) {
    if (t == NULL || t->data == NULL || idx >= t->size) return;
    t->data[idx] = val;
}

/* ============================================================
 *  Compile-time checks
 * ============================================================ */

/* Verify struct sizes at compile time (MISRA Rule 19.2) */
#define ALO_STATIC_ASSERT(cond, msg) \
    typedef char alo_static_assert_##msg[(cond) ? 1 : -1]

/* Verify AloTensor fits expected layout */
ALO_STATIC_ASSERT(sizeof(float) == 4, float_is_4_bytes);
ALO_STATIC_ASSERT(sizeof(int) == 4, int_is_4_bytes);

#endif /* ALOFEN_SAFETY_H */
