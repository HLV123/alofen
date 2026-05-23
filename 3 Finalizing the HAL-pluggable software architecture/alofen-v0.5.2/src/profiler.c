/*
 * Alofen Per-Layer Profiler Implementation
 * v0.5.1
 */

#include "alofen_profile.h"
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
double alo_timer_us(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart * 1e6;
}
#else
#include <time.h>
double alo_timer_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
#endif

/* Global profiler */
AloProfiler g_profiler = {
    .num_entries = 0,
    .total_time_us = 0.0,
    .total_macs = 0,
    .total_mem_read = 0,
    .total_mem_write = 0,
    .enabled = 0,
};

void alo_profiler_enable(void) { g_profiler.enabled = 1; }
void alo_profiler_disable(void) { g_profiler.enabled = 0; }

void alo_profiler_reset(void) {
    g_profiler.num_entries = 0;
    g_profiler.total_time_us = 0.0;
    g_profiler.total_macs = 0;
    g_profiler.total_mem_read = 0;
    g_profiler.total_mem_write = 0;
}

void alo_profiler_record(const char* name, const char* op_type,
                         double time_us, int64_t macs,
                         int64_t mem_read, int64_t mem_write,
                         const int* in_shape, const int* out_shape) {
    if (!g_profiler.enabled) return;
    if (g_profiler.num_entries >= ALO_PROF_MAX_ENTRIES) return;

    AloProfEntry* e = &g_profiler.entries[g_profiler.num_entries++];
    e->name = name;
    e->op_type = op_type;
    e->time_us = time_us;
    e->macs = macs;
    e->mem_read = mem_read;
    e->mem_write = mem_write;

    if (in_shape) { memcpy(e->input_shape, in_shape, 4 * sizeof(int)); }
    else { memset(e->input_shape, 0, 4 * sizeof(int)); }
    if (out_shape) { memcpy(e->output_shape, out_shape, 4 * sizeof(int)); }
    else { memset(e->output_shape, 0, 4 * sizeof(int)); }

    g_profiler.total_time_us += time_us;
    g_profiler.total_macs += macs;
    g_profiler.total_mem_read += mem_read;
    g_profiler.total_mem_write += mem_write;
}

void alo_profiler_report(void) {
    printf("\n  ALOFEN LAYER PROFILER\n");
    printf("  =====================\n\n");

    if (g_profiler.num_entries == 0) {
        printf("  (no entries recorded)\n\n");
        return;
    }

    printf("  %-4s %-12s %-28s %10s %8s %12s %10s\n",
           "#", "Type", "Name", "Time(us)", "Time%", "MACs", "MAC/us");
    printf("  %-4s %-12s %-28s %10s %8s %12s %10s\n",
           "----", "------------", "----------------------------",
           "----------", "--------", "------------", "----------");

    /* Find top bottleneck */
    int top_idx = 0;
    double top_time = 0;
    for (int i = 0; i < g_profiler.num_entries; i++) {
        if (g_profiler.entries[i].time_us > top_time) {
            top_time = g_profiler.entries[i].time_us;
            top_idx = i;
        }
    }

    for (int i = 0; i < g_profiler.num_entries; i++) {
        AloProfEntry* e = &g_profiler.entries[i];
        double pct = (g_profiler.total_time_us > 0)
                     ? (e->time_us / g_profiler.total_time_us * 100.0) : 0.0;
        double mac_per_us = (e->time_us > 0) ? (double)e->macs / e->time_us : 0;

        char name_buf[29];
        strncpy(name_buf, e->name ? e->name : "?", 28);
        name_buf[28] = '\0';

        char marker = (i == top_idx) ? '*' : ' ';

        printf(" %c%-3d %-12s %-28s %10.0f %7.1f%% %12lld %10.0f\n",
               marker, i, e->op_type, name_buf,
               e->time_us, pct, (long long)e->macs, mac_per_us);
    }

    printf("\n  --- Summary ---\n");
    printf("  Total time       : %.0f us (%.2f ms)\n",
           g_profiler.total_time_us, g_profiler.total_time_us / 1000.0);
    printf("  Total MACs       : %lld (%.2f M)\n",
           (long long)g_profiler.total_macs,
           (double)g_profiler.total_macs / 1e6);
    printf("  Throughput       : %.1f MAC/us (%.2f GFLOPS)\n",
           (g_profiler.total_time_us > 0)
               ? (double)g_profiler.total_macs / g_profiler.total_time_us : 0,
           (g_profiler.total_time_us > 0)
               ? (double)g_profiler.total_macs * 2.0 / g_profiler.total_time_us / 1e3 : 0);
    printf("  Memory read      : %.2f MB\n", (double)g_profiler.total_mem_read / 1e6);
    printf("  Memory write     : %.2f MB\n", (double)g_profiler.total_mem_write / 1e6);
    printf("  Bottleneck       : #%d %s (%.1f%% of total)\n",
           top_idx,
           g_profiler.entries[top_idx].name ? g_profiler.entries[top_idx].name : "?",
           top_time / g_profiler.total_time_us * 100.0);
    printf("\n");
}
