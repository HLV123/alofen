/*
 * Alofen Virtual Device Emulator
 * Emulates an AI accelerator with multi-core execution,
 * real-time scheduler, and performance profiling.
 *
 * v0.2.0 - Added EDF/FIFO/Priority scheduler with deadline tracking
 */

#include "alofen.h"

#ifdef _WIN32
#include <windows.h>
static double _get_time_us(void) {
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / freq.QuadPart * 1e6;
}
#else
#include <sys/time.h>
static double _get_time_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e6 + tv.tv_usec;
}
#endif

/* ============================================================
 *  Device Lifecycle
 * ============================================================ */

AloDevice* alo_device_create(const char* name, int num_cores) {
    if (num_cores > ALO_MAX_CORES) num_cores = ALO_MAX_CORES;

    AloDevice* dev = (AloDevice*)calloc(1, sizeof(AloDevice));
    if (!dev) return NULL;

    strncpy(dev->name, name, 63);
    dev->num_cores = num_cores;
    dev->mem_size = ALO_DEVICE_MEM;
    dev->mem_used = 0;

    dev->device_memory = (char*)calloc(1, ALO_DEVICE_MEM);
    if (!dev->device_memory) {
        free(dev);
        return NULL;
    }

    for (int i = 0; i < num_cores; i++) {
        dev->cores[i].core_id = i;
        dev->cores[i].busy = 0;
        dev->cores[i].ops_executed = 0;
        dev->cores[i].utilization = 0.0;
    }

    memset(&dev->stats, 0, sizeof(AloProfileStats));
    dev->initialized = 1;

    /* Initialize scheduler (default FIFO) */
    dev->scheduler.policy = ALO_SCHED_FIFO;
    dev->scheduler.queue_size = 0;
    dev->scheduler.next_task_id = 0;
    dev->scheduler.clock_us = 0.0;

    printf("[alofen] device '%s' created: %d cores, %d MB memory\n",
           dev->name, dev->num_cores, ALO_DEVICE_MEM_MB);

    return dev;
}

void alo_device_destroy(AloDevice* dev) {
    if (!dev) return;
    if (dev->device_memory) free(dev->device_memory);
    printf("[alofen] device '%s' destroyed (total ops: %ld)\n",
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
    printf("\n");
    printf("  ALOFEN VIRTUAL ACCELERATOR\n");
    printf("  --------------------------\n");
    printf("  Device    : %s\n", dev->name);
    printf("  Cores     : %d\n", dev->num_cores);
    printf("  Memory    : %d MB\n", ALO_DEVICE_MEM_MB);
    printf("  Mem Used  : %zu B\n", dev->mem_used);
    printf("  Status    : %s\n", dev->initialized ? "READY" : "OFFLINE");
    printf("  Scheduler : %s\n",
           dev->scheduler.policy == ALO_SCHED_EDF ? "EDF (Earliest Deadline First)" :
           dev->scheduler.policy == ALO_SCHED_FIXED_PRIORITY ? "Fixed Priority" : "FIFO");
    printf("\n");
    printf("  Core Status:\n");
    for (int i = 0; i < dev->num_cores; i++) {
        printf("    core %d : ops=%-8ld  util=%.1f%%  %s\n",
               i, dev->cores[i].ops_executed,
               dev->cores[i].utilization * 100.0,
               dev->cores[i].busy ? "BUSY" : "IDLE");
    }
    printf("\n");
}

/* ============================================================
 *  Instruction Execution
 * ============================================================ */

static int _find_idle_core(AloDevice* dev) {
    for (int i = 0; i < dev->num_cores; i++) {
        if (!dev->cores[i].busy) return i;
    }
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

/* Estimated cycle cost per opcode (for profiling) */
static int _op_cycle_cost(AloOpCode op) {
    switch (op) {
        case ALO_OP_ADD: case ALO_OP_SUB:
        case ALO_OP_RELU: case ALO_OP_QRELU:
            return 1;
        case ALO_OP_MUL: case ALO_OP_DIV:
        case ALO_OP_SIGMOID: case ALO_OP_TANH:
        case ALO_OP_QADD: case ALO_OP_QMUL:
            return 2;
        case ALO_OP_MATMUL:
            return 10;
        case ALO_OP_QMATMUL:
            return 3;   /* INT8 matmul is ~3x faster than FP32 */
        case ALO_OP_CONV2D:
            return 50;
        case ALO_OP_SOFTMAX:
            return 5;
        default:
            return 1;
    }
}

int alo_device_execute(AloDevice* dev, AloInstruction* prog, int num_instr) {
    if (!dev || !dev->initialized) return -1;

    double start = _get_time_us();

    for (int i = 0; i < num_instr; i++) {
        int core = _find_idle_core(dev);
        int cost = _op_cycle_cost(prog[i].opcode);

        dev->cores[core].busy = 1;
        dev->cores[core].ops_executed += cost;
        dev->stats.total_ops += cost;
        dev->cores[core].busy = 0;
    }

    double end = _get_time_us();
    double elapsed = end - start;
    dev->stats.total_time_ms += elapsed / 1000.0;

    /* Track worst-case latency */
    if (elapsed > dev->stats.worst_latency_us)
        dev->stats.worst_latency_us = elapsed;

    /* Running average */
    long n = dev->stats.deadlines_met + dev->stats.deadlines_missed + 1;
    dev->stats.avg_latency_us =
        dev->stats.avg_latency_us * ((n - 1.0) / n) + elapsed / n;

    /* Update utilization */
    for (int i = 0; i < dev->num_cores; i++) {
        if (dev->stats.total_ops > 0) {
            dev->cores[i].utilization =
                (double)dev->cores[i].ops_executed / dev->stats.total_ops;
        }
    }

    return 0;
}

/* ============================================================
 *  Real-Time Scheduler
 *
 *  Supports FIFO, EDF (Earliest Deadline First), and
 *  Fixed Priority scheduling. Tracks deadline compliance.
 * ============================================================ */

void alo_sched_init(AloDevice* dev, AloSchedPolicy policy) {
    if (!dev) return;
    dev->scheduler.policy = policy;
    dev->scheduler.queue_size = 0;
    dev->scheduler.next_task_id = 0;
    dev->scheduler.clock_us = _get_time_us();
}

int alo_sched_submit(AloDevice* dev, AloInstruction* prog, int num_instr,
                     double deadline_us, int priority) {
    if (!dev || dev->scheduler.queue_size >= ALO_MAX_TASKS) return -1;

    int idx = dev->scheduler.queue_size;
    AloTask* task = &dev->scheduler.queue[idx];

    task->task_id = dev->scheduler.next_task_id++;
    task->status = ALO_TASK_PENDING;
    task->priority = priority;
    task->deadline_us = deadline_us;
    task->submitted_us = _get_time_us();
    task->started_us = 0;
    task->finished_us = 0;
    task->latency_us = 0;
    task->program = prog;
    task->num_instructions = num_instr;

    dev->scheduler.queue_size++;
    return task->task_id;
}

/* Sort helper: pick next task index based on policy */
static int _pick_next_task(AloScheduler* sched) {
    int best = -1;

    for (int i = 0; i < sched->queue_size; i++) {
        if (sched->queue[i].status != ALO_TASK_PENDING) continue;

        if (best < 0) { best = i; continue; }

        switch (sched->policy) {
        case ALO_SCHED_EDF:
            /* Pick earliest deadline */
            if (sched->queue[i].deadline_us < sched->queue[best].deadline_us)
                best = i;
            break;
        case ALO_SCHED_FIXED_PRIORITY:
            /* Lower priority number = higher priority */
            if (sched->queue[i].priority < sched->queue[best].priority)
                best = i;
            break;
        case ALO_SCHED_FIFO:
        default:
            /* Already in order, first pending wins */
            break;
        }
    }
    return best;
}

int alo_sched_run(AloDevice* dev) {
    if (!dev) return -1;

    int tasks_run = 0;

    while (1) {
        int idx = _pick_next_task(&dev->scheduler);
        if (idx < 0) break;

        AloTask* task = &dev->scheduler.queue[idx];
        task->status = ALO_TASK_RUNNING;
        task->started_us = _get_time_us();

        /* Execute the task */
        alo_device_execute(dev, task->program, task->num_instructions);

        task->finished_us = _get_time_us();
        task->latency_us = task->finished_us - task->submitted_us;

        /* Check deadline */
        if (task->latency_us <= task->deadline_us) {
            task->status = ALO_TASK_DONE;
            dev->stats.deadlines_met++;
        } else {
            task->status = ALO_TASK_MISSED;
            dev->stats.deadlines_missed++;
        }

        /* Update worst/avg latency in stats */
        if (task->latency_us > dev->stats.worst_latency_us)
            dev->stats.worst_latency_us = task->latency_us;

        long n = dev->stats.deadlines_met + dev->stats.deadlines_missed;
        dev->stats.avg_latency_us =
            dev->stats.avg_latency_us * ((n - 1.0) / n) + task->latency_us / n;

        tasks_run++;
    }

    return tasks_run;
}

void alo_sched_print_report(AloDevice* dev) {
    if (!dev) return;
    AloScheduler* sched = &dev->scheduler;

    printf("\n");
    printf("  REAL-TIME SCHEDULER REPORT\n");
    printf("  --------------------------\n");
    printf("  Policy     : %s\n",
           sched->policy == ALO_SCHED_EDF ? "EDF" :
           sched->policy == ALO_SCHED_FIXED_PRIORITY ? "Fixed Priority" : "FIFO");
    printf("  Tasks      : %d submitted\n", sched->queue_size);
    printf("  Met        : %ld\n", dev->stats.deadlines_met);
    printf("  Missed     : %ld\n", dev->stats.deadlines_missed);
    if (dev->stats.deadlines_met + dev->stats.deadlines_missed > 0) {
        double rate = 100.0 * dev->stats.deadlines_met /
                      (dev->stats.deadlines_met + dev->stats.deadlines_missed);
        printf("  Hit Rate   : %.1f%%\n", rate);
    }
    printf("  Worst (us) : %.1f\n", dev->stats.worst_latency_us);
    printf("  Avg (us)   : %.1f\n", dev->stats.avg_latency_us);
    printf("\n");

    printf("  Task Details:\n");
    printf("  %-4s  %-8s  %-12s  %-12s  %-10s  %s\n",
           "ID", "Status", "Deadline(us)", "Latency(us)", "Priority", "Result");
    printf("  %-4s  %-8s  %-12s  %-12s  %-10s  %s\n",
           "----", "--------", "------------", "------------", "----------", "------");

    for (int i = 0; i < sched->queue_size; i++) {
        AloTask* t = &sched->queue[i];
        const char* status_str;
        const char* result_str;

        switch (t->status) {
            case ALO_TASK_DONE:    status_str = "DONE";    result_str = "OK";     break;
            case ALO_TASK_MISSED:  status_str = "MISSED";  result_str = "FAIL";   break;
            case ALO_TASK_RUNNING: status_str = "RUNNING"; result_str = "...";    break;
            default:               status_str = "PENDING"; result_str = "---";    break;
        }

        printf("  %-4d  %-8s  %-12.1f  %-12.1f  %-10d  %s\n",
               t->task_id, status_str, t->deadline_us,
               t->latency_us, t->priority, result_str);
    }
    printf("\n");
}

/* ============================================================
 *  Profiler
 * ============================================================ */

AloProfileStats alo_get_profile(AloDevice* dev) {
    return dev->stats;
}

void alo_print_profile(AloDevice* dev) {
    if (!dev) return;
    AloProfileStats s = dev->stats;

    printf("\n");
    printf("  ALOFEN PROFILER\n");
    printf("  ---------------\n");
    printf("  Total Ops      : %ld\n", s.total_ops);
    printf("  Total Memory   : %ld B\n", s.total_mem_bytes);
    printf("  Time           : %.3f ms\n", s.total_time_ms);
    if (s.total_time_ms > 0) {
        printf("  Throughput     : %.1f ops/ms\n",
               s.total_ops / s.total_time_ms);
    }
    printf("  Cache Hits     : %ld\n", s.cache_hits);
    printf("  Cache Misses   : %ld\n", s.cache_misses);
    printf("  Worst Latency  : %.1f us\n", s.worst_latency_us);
    printf("  Avg Latency    : %.1f us\n", s.avg_latency_us);
    printf("  Deadlines Met  : %ld\n", s.deadlines_met);
    printf("  Deadlines Miss : %ld\n", s.deadlines_missed);
    printf("\n");
}
