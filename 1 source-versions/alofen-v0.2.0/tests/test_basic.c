/*
 * Alofen v0.2.0 - Tests
 * Covers: tensor ops, activations, matmul, INT8 quantization, scheduler
 */

#include "alofen.h"
#include <stdint.h>

static int test_count = 0;
static int pass_count = 0;

#define CHECK(cond, msg) do { \
    test_count++; \
    if (cond) { pass_count++; printf("  [PASS] %s\n", msg); } \
    else { printf("  [FAIL] %s\n", msg); } \
} while(0)

int main() {
    printf("\n  ALOFEN v0.2.0 TEST SUITE\n");
    printf("  ========================\n\n");

    /* ---- 1. Device ---- */
    printf("--- Device ---\n");
    AloDevice* dev = alo_device_create("TestChip", 4);
    CHECK(dev != NULL, "device creation");
    alo_device_print_info(dev);

    /* ---- 2. Tensor basics ---- */
    printf("--- Tensor creation ---\n");
    int sh2d[] = {3, 4};
    AloTensor* a = alo_tensor_rand(sh2d, 2);
    CHECK(a != NULL && a->size == 12, "rand tensor [3,4]");

    AloTensor* b = alo_tensor_ones(sh2d, 2);
    CHECK(b != NULL && b->data[0] == 1.0f, "ones tensor [3,4]");

    /* ---- 3. Arithmetic ---- */
    printf("--- Arithmetic ---\n");
    AloTensor* c = alo_add(a, b);
    CHECK(c != NULL, "add");

    AloTensor* d = alo_scalar_mul(b, 3.0f);
    CHECK(d != NULL && d->data[0] == 3.0f, "scalar_mul * 3");

    /* ---- 4. MatMul ---- */
    printf("--- MatMul ---\n");
    int sh_a[] = {2, 3};
    int sh_b[] = {3, 2};
    float data_a[] = {1, 2, 3, 4, 5, 6};
    float data_b[] = {7, 8, 9, 10, 11, 12};
    AloTensor* ma = alo_tensor_from_data(data_a, sh_a, 2);
    AloTensor* mb = alo_tensor_from_data(data_b, sh_b, 2);
    AloTensor* mc = alo_matmul(ma, mb);
    /* [1,2,3]@[7,8; 9,10; 11,12] = [58,64; 139,154] */
    CHECK(mc != NULL, "matmul result exists");
    CHECK((int)mc->data[0] == 58 && (int)mc->data[1] == 64 &&
          (int)mc->data[2] == 139 && (int)mc->data[3] == 154,
          "matmul values [58,64,139,154]");
    alo_tensor_print(mc, "A @ B");

    /* ---- 5. Activations ---- */
    printf("--- Activations ---\n");
    float neg_data[] = {-2, -1, 0, 1, 2, 3};
    int sh1d[] = {6};
    AloTensor* neg = alo_tensor_from_data(neg_data, sh1d, 1);
    AloTensor* rel = alo_relu(neg);
    CHECK(rel->data[0] == 0.0f && rel->data[3] == 1.0f, "relu");

    float logits[] = {2.0f, 1.0f, 0.1f};
    int sh3[] = {3};
    AloTensor* lt = alo_tensor_from_data(logits, sh3, 1);
    AloTensor* sm = alo_softmax(lt, 0);
    float sm_sum = alo_sum(sm);
    CHECK(sm_sum > 0.999f && sm_sum < 1.001f, "softmax sum = 1.0");

    /* ---- 6. INT8 Quantization ---- */
    printf("--- INT8 Quantization ---\n");
    float qdata[] = {-1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f};
    int sh6[] = {6};
    AloTensor* orig = alo_tensor_from_data(qdata, sh6, 1);

    AloQuantParams qp = alo_calibrate(orig);
    CHECK(qp.scale > 0, "calibrate: scale > 0");
    printf("  calibrated: scale=%.6f, range=[%.2f, %.2f]\n",
           qp.scale, qp.min_val, qp.max_val);

    AloTensor* qt = alo_quantize(orig, &qp);
    CHECK(qt != NULL && qt->dtype == ALO_INT8, "quantize to INT8");
    CHECK(qt->data_int8 != NULL, "INT8 data allocated");
    alo_tensor_print(qt, "quantized");

    AloTensor* deq = alo_dequantize(qt);
    CHECK(deq != NULL && deq->dtype == ALO_FLOAT32, "dequantize to float32");

    float rmse = alo_quantize_error(orig, qt);
    CHECK(rmse >= 0.0f && rmse < 0.1f, "quantization RMSE < 0.1");
    printf("  quantization RMSE: %.6f\n", rmse);

    /* ---- 7. INT8 MatMul ---- */
    printf("--- INT8 MatMul ---\n");
    float fa[] = {1, 2, 3, 4, 5, 6};
    float fb[] = {7, 8, 9, 10, 11, 12};
    AloTensor* fa_t = alo_tensor_from_data(fa, sh_a, 2);
    AloTensor* fb_t = alo_tensor_from_data(fb, sh_b, 2);

    AloTensor* qa = alo_quantize(fa_t, NULL);
    AloTensor* qb = alo_quantize(fb_t, NULL);
    AloTensor* qc = alo_matmul_int8(qa, qb);
    CHECK(qc != NULL, "INT8 matmul result");
    CHECK(qc->dtype == ALO_FLOAT32, "INT8 matmul output is float32");

    /* Check approximate values (quantization introduces small error) */
    float err0 = fabsf(qc->data[0] - 58.0f);
    float err3 = fabsf(qc->data[3] - 154.0f);
    printf("  INT8 matmul: [%.1f, %.1f, %.1f, %.1f] (expected ~[58,64,139,154])\n",
           qc->data[0], qc->data[1], qc->data[2], qc->data[3]);
    CHECK(err0 < 5.0f && err3 < 10.0f, "INT8 matmul approx correct (<5%% error)");

    /* ---- 8. Profiler ---- */
    printf("--- Profiler ---\n");
    AloInstruction prog[] = {
        {ALO_OP_ADD, 0, 1, 2, 0},
        {ALO_OP_MUL, 0, 1, 2, 0},
        {ALO_OP_MATMUL, 0, 1, 2, 0},
        {ALO_OP_QMATMUL, 0, 1, 2, 0},
        {ALO_OP_RELU, 0, 1, 0, 0},
    };
    alo_device_execute(dev, prog, 5);
    alo_print_profile(dev);
    CHECK(dev->stats.total_ops > 0, "profiler tracked ops");

    /* ---- 9. Real-Time Scheduler ---- */
    printf("--- Real-Time Scheduler ---\n");
    alo_sched_init(dev, ALO_SCHED_EDF);

    /* Submit tasks with different deadlines */
    AloInstruction task1[] = { {ALO_OP_ADD, 0,0,0,0}, {ALO_OP_MUL, 0,0,0,0} };
    AloInstruction task2[] = { {ALO_OP_QMATMUL, 0,0,0,0} };
    AloInstruction task3[] = { {ALO_OP_MATMUL, 0,0,0,0}, {ALO_OP_RELU, 0,0,0,0} };

    int t1 = alo_sched_submit(dev, task1, 2, 1000.0, 2);   /* 1000 us deadline */
    int t2 = alo_sched_submit(dev, task2, 1, 500.0, 1);     /* 500 us deadline (urgent) */
    int t3 = alo_sched_submit(dev, task3, 2, 2000.0, 3);    /* 2000 us deadline */

    CHECK(t1 >= 0 && t2 >= 0 && t3 >= 0, "scheduler: 3 tasks submitted");

    int ran = alo_sched_run(dev);
    CHECK(ran == 3, "scheduler: 3 tasks executed");

    alo_sched_print_report(dev);

    long met = dev->stats.deadlines_met;
    CHECK(met > 0, "scheduler: at least 1 deadline met");

    /* ---- Cleanup ---- */
    alo_tensor_free(a);
    alo_tensor_free(b);
    alo_tensor_free(c);
    alo_tensor_free(d);
    alo_tensor_free(ma);
    alo_tensor_free(mb);
    alo_tensor_free(mc);
    alo_tensor_free(neg);
    alo_tensor_free(rel);
    alo_tensor_free(lt);
    alo_tensor_free(sm);
    alo_tensor_free(orig);
    alo_tensor_free(qt);
    alo_tensor_free(deq);
    alo_tensor_free(fa_t);
    alo_tensor_free(fb_t);
    alo_tensor_free(qa);
    alo_tensor_free(qb);
    alo_tensor_free(qc);
    alo_device_destroy(dev);

    printf("\n  RESULTS: %d / %d passed\n", pass_count, test_count);
    if (pass_count == test_count)
        printf("  ALL TESTS PASSED\n\n");
    else
        printf("  SOME TESTS FAILED\n\n");

    return (pass_count == test_count) ? 0 : 1;
}
