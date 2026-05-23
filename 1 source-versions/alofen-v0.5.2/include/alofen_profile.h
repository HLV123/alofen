/*
 * Alofen Per-Layer Profiler
 * v0.5.1 — Measure time, MACs, memory per layer
 *
 * Usage:
 *   alo_profiler_reset();
 *   // ... run inference ...
 *   alo_profiler_report();
 */

#ifndef ALOFEN_PROFILE_H
#define ALOFEN_PROFILE_H

#include <stdint.h>
#include <stddef.h>

#define ALO_PROF_MAX_ENTRIES 256

typedef struct {
    const char* name;          /* layer name (e.g. "Conv2D node_Conv_810") */
    const char* op_type;       /* "Conv2D", "ReLU", "MaxPool", etc. */
    double      time_us;       /* wall-clock microseconds */
    int64_t     macs;          /* multiply-accumulate operations */
    int64_t     mem_read;      /* bytes read */
    int64_t     mem_write;     /* bytes written */
    int         input_shape[4];
    int         output_shape[4];
} AloProfEntry;

typedef struct {
    AloProfEntry entries[ALO_PROF_MAX_ENTRIES];
    int          num_entries;
    double       total_time_us;
    int64_t      total_macs;
    int64_t      total_mem_read;
    int64_t      total_mem_write;
    int          enabled;
} AloProfiler;

/* Global profiler instance */
extern AloProfiler g_profiler;

/* Control */
void alo_profiler_enable(void);
void alo_profiler_disable(void);
void alo_profiler_reset(void);

/* Record a layer (called by engine internals) */
void alo_profiler_record(const char* name, const char* op_type,
                         double time_us, int64_t macs,
                         int64_t mem_read, int64_t mem_write,
                         const int* in_shape, const int* out_shape);

/* Print report to stdout */
void alo_profiler_report(void);

/* High-resolution timer (platform-independent) */
double alo_timer_us(void);

#endif /* ALOFEN_PROFILE_H */
