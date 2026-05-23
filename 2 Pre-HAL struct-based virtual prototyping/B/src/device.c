/*
 * Alofen Virtual Device Emulator
 * Mo phong hanh vi cua mot AI accelerator
 */

#include "alofen.h"

/* === Device lifecycle === */

AloDevice* alo_device_create(const char* name, int num_cores) {
    if (num_cores > ALO_MAX_CORES) num_cores = ALO_MAX_CORES;

    AloDevice* dev = (AloDevice*)calloc(1, sizeof(AloDevice));
    if (!dev) return NULL;

    strncpy(dev->name, name, 63);
    dev->num_cores = num_cores;
    dev->mem_size = ALO_DEVICE_MEM;
    dev->mem_used = 0;

    /* Allocate emulated device memory */
    dev->device_memory = (char*)calloc(1, ALO_DEVICE_MEM);
    if (!dev->device_memory) {
        free(dev);
        return NULL;
    }

    /* Init cores */
    for (int i = 0; i < num_cores; i++) {
        dev->cores[i].core_id = i;
        dev->cores[i].busy = 0;
        dev->cores[i].ops_executed = 0;
        dev->cores[i].utilization = 0.0;
    }

    /* Init profiler */
    memset(&dev->stats, 0, sizeof(AloProfileStats));

    dev->initialized = 1;

    printf("[Alofen] Device '%s' created: %d cores, %d MB memory\n",
           dev->name, dev->num_cores, ALO_DEVICE_MEM_MB);

    return dev;
}

void alo_device_destroy(AloDevice* dev) {
    if (!dev) return;
    if (dev->device_memory) free(dev->device_memory);
    printf("[Alofen] Device '%s' destroyed. Total ops: %ld\n",
           dev->name, dev->stats.total_ops);
    free(dev);
}

void alo_device_reset_stats(AloDevice* dev) {
    if (!dev) return;
    memset(&dev->stats, 0, sizeof(AloProfileStats));
    for (int i = 0; i < dev->num_cores; i++) {
        dev->cores[i].ops_executed = 0;
        dev->cores[i].utilization = 0.0;
    }
}

void alo_device_print_info(AloDevice* dev) {
    if (!dev) return;
    printf("╔══════════════════════════════════════════╗\n");
    printf("║     ALOFEN VIRTUAL ACCELERATOR           ║\n");
    printf("╠══════════════════════════════════════════╣\n");
    printf("║ Device    : %-28s ║\n", dev->name);
    printf("║ Cores     : %-28d ║\n", dev->num_cores);
    printf("║ Memory    : %-24d MB  ║\n", ALO_DEVICE_MEM_MB);
    printf("║ Mem Used  : %-24zu B   ║\n", dev->mem_used);
    printf("║ Status    : %-28s ║\n", dev->initialized ? "READY" : "OFFLINE");
    printf("╠══════════════════════════════════════════╣\n");
    printf("║ Core Status:                             ║\n");
    for (int i = 0; i < dev->num_cores; i++) {
        printf("║   Core %d : ops=%-8ld  util=%.1f%%  %s ║\n",
               i, dev->cores[i].ops_executed,
               dev->cores[i].utilization * 100.0,
               dev->cores[i].busy ? "BUSY" : "IDLE");
    }
    printf("╚══════════════════════════════════════════╝\n");
}

/* === Instruction execution (emulated) === */

static int _find_idle_core(AloDevice* dev) {
    for (int i = 0; i < dev->num_cores; i++) {
        if (!dev->cores[i].busy) return i;
    }
    /* All busy, round-robin to least used */
    int min_idx = 0;
    long min_ops = dev->cores[0].ops_executed;
    for (int i = 1; i < dev->num_cores; i++) {
        if (dev->cores[i].ops_executed < min_ops) {
            min_ops = dev->cores[i].ops_executed;
            min_idx = i;
        }
    }
    return min_idx;
}

int alo_device_execute(AloDevice* dev, AloInstruction* prog, int num_instr) {
    if (!dev || !dev->initialized) return -1;

    clock_t start = clock();

    for (int i = 0; i < num_instr; i++) {
        int core = _find_idle_core(dev);
        dev->cores[core].busy = 1;
        dev->cores[core].ops_executed++;
        dev->stats.total_ops++;

        /* Emulate instruction execution */
        switch (prog[i].opcode) {
            case ALO_OP_ADD:
            case ALO_OP_SUB:
            case ALO_OP_MUL:
            case ALO_OP_DIV:
            case ALO_OP_RELU:
            case ALO_OP_SIGMOID:
            case ALO_OP_TANH:
                /* Single-cycle ops (emulated) */
                break;
            case ALO_OP_MATMUL:
                /* Multi-cycle op */
                dev->cores[core].ops_executed += 10;
                dev->stats.total_ops += 10;
                break;
            case ALO_OP_CONV2D:
                dev->cores[core].ops_executed += 50;
                dev->stats.total_ops += 50;
                break;
            default:
                break;
        }

        dev->cores[core].busy = 0;
    }

    clock_t end = clock();
    dev->stats.total_time_ms += (double)(end - start) / CLOCKS_PER_SEC * 1000.0;

    /* Update utilization */
    for (int i = 0; i < dev->num_cores; i++) {
        if (dev->stats.total_ops > 0) {
            dev->cores[i].utilization =
                (double)dev->cores[i].ops_executed / dev->stats.total_ops;
        }
    }

    return 0;
}

/* === Profiler === */

AloProfileStats alo_get_profile(AloDevice* dev) {
    return dev->stats;
}

void alo_print_profile(AloDevice* dev) {
    if (!dev) return;
    AloProfileStats s = dev->stats;
    printf("╔══════════════════════════════════════════╗\n");
    printf("║          ALOFEN PROFILER                 ║\n");
    printf("╠══════════════════════════════════════════╣\n");
    printf("║ Total Ops      : %-22ld ║\n", s.total_ops);
    printf("║ Total Memory   : %-18ld B   ║\n", s.total_mem_bytes);
    printf("║ Time           : %-20.3f ms ║\n", s.total_time_ms);
    if (s.total_time_ms > 0) {
        printf("║ Throughput     : %-17.1f ops/ms ║\n",
               s.total_ops / s.total_time_ms);
    }
    printf("║ Cache Hits     : %-22ld ║\n", s.cache_hits);
    printf("║ Cache Misses   : %-22ld ║\n", s.cache_misses);
    printf("╚══════════════════════════════════════════╝\n");
}
