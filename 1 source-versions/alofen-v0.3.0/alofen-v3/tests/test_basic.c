/*
 * Alofen v0.3.0 - Tests
 * Covers: v0.2 tests + Conv2D, MaxPool, BatchNorm, Flatten,
 *         Concat, GlobalAvgPool, MemPool, Graph
 */

#include "alofen.h"
#include <stdint.h>

static int test_count = 0, pass_count = 0;

#define CHECK(cond, msg) do { \
    test_count++; \
    if (cond) { pass_count++; printf("  [PASS] %s\n", msg); } \
    else { printf("  [FAIL] %s\n", msg); } \
} while(0)

int main() {
    printf("\n  ALOFEN v0.3.0 TEST SUITE\n");
    printf("  ========================\n\n");

    /* ---- 1. Device ---- */
    printf("--- Device ---\n");
    AloDevice* dev = alo_device_create("TestChip", 4);
    CHECK(dev != NULL, "device creation");

    /* ---- 2. Tensor basics ---- */
    printf("--- Tensor ---\n");
    int sh2d[] = {3, 4};
    AloTensor* a = alo_tensor_rand(sh2d, 2);
    CHECK(a && a->size == 12, "rand [3,4]");

    /* ---- 3. MatMul ---- */
    printf("--- MatMul ---\n");
    int sha[] = {2,3}, shb[] = {3,2};
    float da[] = {1,2,3,4,5,6}, db[] = {7,8,9,10,11,12};
    AloTensor* ma = alo_tensor_from_data(da, sha, 2);
    AloTensor* mb = alo_tensor_from_data(db, shb, 2);
    AloTensor* mc = alo_matmul(ma, mb);
    CHECK(mc && (int)mc->data[0]==58 && (int)mc->data[3]==154, "matmul [58,64,139,154]");

    /* ---- 4. INT8 Quantization ---- */
    printf("--- INT8 ---\n");
    float qd[] = {-1.5f, -0.5f, 0, 0.5f, 1.0f, 1.5f};
    int sh6[] = {6};
    AloTensor* orig = alo_tensor_from_data(qd, sh6, 1);
    AloTensor* qt = alo_quantize(orig, NULL);
    CHECK(qt && qt->dtype == ALO_INT8, "quantize");
    float rmse = alo_quantize_error(orig, qt);
    CHECK(rmse < 0.1f, "quant RMSE < 0.1");

    /* ---- 5. Scheduler ---- */
    printf("--- Scheduler ---\n");
    alo_sched_init(dev, ALO_SCHED_EDF);
    AloInstruction t1[] = {{ALO_OP_ADD,0,0,0,0}};
    AloInstruction t2[] = {{ALO_OP_MUL,0,0,0,0}};
    alo_sched_submit(dev, t1, 1, 10000.0, 1);
    alo_sched_submit(dev, t2, 1, 10000.0, 2);
    int ran = alo_sched_run(dev);
    CHECK(ran == 2, "scheduler ran 2 tasks");

    /* ============================================
     *  v0.3 NEW TESTS
     * ============================================ */

    /* ---- 6. Conv2D ---- */
    printf("\n--- Conv2D ---\n");
    /* Input: [1, 1, 4, 4] - single channel 4x4 image */
    int sh_in[] = {1, 1, 4, 4};
    float img[] = {
        1,2,3,4,  5,6,7,8,  9,10,11,12,  13,14,15,16
    };
    AloTensor* input = alo_tensor_from_data(img, sh_in, 4);
    CHECK(input && input->size == 16, "conv input [1,1,4,4]");

    /* Weight: [1, 1, 3, 3] - single 3x3 filter */
    int sh_w[] = {1, 1, 3, 3};
    float kern[] = {1,0,0, 0,1,0, 0,0,1};  /* identity-ish diagonal */
    AloTensor* weight = alo_tensor_from_data(kern, sh_w, 4);

    /* Conv2D: stride=1, pad=0, groups=1 -> output [1,1,2,2] */
    AloTensor* conv_out = alo_conv2d(input, weight, NULL, 1, 1, 0, 0, 1);
    CHECK(conv_out != NULL, "conv2d output exists");
    CHECK(conv_out->shape[2] == 2 && conv_out->shape[3] == 2, "conv2d output [1,1,2,2]");
    /* Manual: top-left = 1*1+2*0+3*0+5*0+6*1+7*0+9*0+10*0+11*1 = 1+6+11 = 18 */
    CHECK(fabsf(conv_out->data[0] - 18.0f) < 0.01f, "conv2d value [0,0]=18");
    printf("  conv2d output: [%.0f, %.0f, %.0f, %.0f]\n",
           conv_out->data[0], conv_out->data[1], conv_out->data[2], conv_out->data[3]);

    /* ---- 7. Conv2D with padding ---- */
    printf("--- Conv2D (padded) ---\n");
    AloTensor* conv_pad = alo_conv2d(input, weight, NULL, 1, 1, 1, 1, 1);
    CHECK(conv_pad && conv_pad->shape[2] == 4 && conv_pad->shape[3] == 4,
          "conv2d pad=1 output [1,1,4,4]");

    /* ---- 8. MaxPool2D ---- */
    printf("--- MaxPool2D ---\n");
    AloTensor* pooled = alo_maxpool2d(input, 2, 2, 2, 2, 0, 0);
    CHECK(pooled && pooled->shape[2] == 2 && pooled->shape[3] == 2,
          "maxpool [1,1,2,2]");
    /* max of [1,2,5,6]=6, [3,4,7,8]=8, [9,10,13,14]=14, [11,12,15,16]=16 */
    CHECK(fabsf(pooled->data[0] - 6.0f) < 0.01f &&
          fabsf(pooled->data[3] - 16.0f) < 0.01f,
          "maxpool values [6,8,14,16]");
    printf("  maxpool: [%.0f, %.0f, %.0f, %.0f]\n",
           pooled->data[0], pooled->data[1], pooled->data[2], pooled->data[3]);

    /* ---- 9. GlobalAvgPool ---- */
    printf("--- GlobalAvgPool ---\n");
    AloTensor* gavg = alo_global_avgpool(input);
    CHECK(gavg && gavg->shape[2] == 1 && gavg->shape[3] == 1, "global_avgpool shape");
    float expected_avg = (1+2+3+4+5+6+7+8+9+10+11+12+13+14+15+16) / 16.0f; /* 8.5 */
    CHECK(fabsf(gavg->data[0] - expected_avg) < 0.01f, "global_avgpool value=8.5");

    /* ---- 10. BatchNorm ---- */
    printf("--- BatchNorm ---\n");
    /* gamma=2, beta=1, mean=8.5, var=21.25 for channel 0 */
    int sh1[] = {1};
    float g_val[] = {2.0f}, b_val[] = {1.0f};
    float m_val[] = {8.5f}, v_val[] = {21.25f};
    AloTensor* gamma_t = alo_tensor_from_data(g_val, sh1, 1);
    AloTensor* beta_t = alo_tensor_from_data(b_val, sh1, 1);
    AloTensor* mean_t = alo_tensor_from_data(m_val, sh1, 1);
    AloTensor* var_t = alo_tensor_from_data(v_val, sh1, 1);
    AloTensor* bn_out = alo_batchnorm(input, gamma_t, beta_t, mean_t, var_t, 1e-5f);
    CHECK(bn_out != NULL, "batchnorm output");
    /* For input[0]=1: scale=2/sqrt(21.25+1e-5)=0.4339, shift=1-8.5*0.4339=-2.688
       y = 1*0.4339 + (-2.688) = -2.254 */
    printf("  batchnorm[0] = %.3f (expected ~-2.254)\n", bn_out->data[0]);
    CHECK(fabsf(bn_out->data[0] - (-2.254f)) < 0.05f, "batchnorm value");

    /* ---- 11. Flatten ---- */
    printf("--- Flatten ---\n");
    AloTensor* flat = alo_flatten(input, 1);
    CHECK(flat && flat->ndim == 2, "flatten ndim=2");
    CHECK(flat->shape[0] == 1 && flat->shape[1] == 16, "flatten [1,16]");

    /* ---- 12. Reshape ---- */
    printf("--- Reshape ---\n");
    int rsh[] = {4, 4};
    AloTensor* reshaped = alo_reshape(input, rsh, 2);
    CHECK(reshaped && reshaped->shape[0] == 4 && reshaped->shape[1] == 4, "reshape [4,4]");

    /* ---- 13. Concat ---- */
    printf("--- Concat ---\n");
    float d1[] = {1,2,3}, d2[] = {4,5,6};
    int sh1d[] = {3};
    AloTensor* c1 = alo_tensor_from_data(d1, sh1d, 1);
    AloTensor* c2 = alo_tensor_from_data(d2, sh1d, 1);
    AloTensor* cat_inputs[] = {c1, c2};
    AloTensor* catted = alo_concat(cat_inputs, 2, 0);
    CHECK(catted && catted->shape[0] == 6, "concat [6]");
    CHECK(catted->data[0] == 1.0f && catted->data[5] == 6.0f, "concat values");

    /* ---- 14. Memory Pool ---- */
    printf("--- Memory Pool ---\n");
    AloMemPool* pool = alo_pool_create(1024 * 1024);
    CHECK(pool != NULL, "pool create 1MB");
    float* p1 = (float*)alo_pool_alloc(pool, 256 * sizeof(float));
    float* p2 = (float*)alo_pool_alloc(pool, 512 * sizeof(float));
    CHECK(p1 && p2 && p1 != p2, "pool alloc two blocks");
    alo_pool_print(pool);
    alo_pool_reset(pool);
    CHECK(pool->offset == 0, "pool reset");
    alo_pool_destroy(pool);

    /* ---- 15. Graph (manual build) ---- */
    printf("--- Graph ---\n");
    AloGraph* graph = alo_graph_create();
    /* Build: input -> conv2d -> relu -> flatten -> output */
    int inp_id = alo_graph_add_tensor(graph, "input", NULL);
    int w_id = alo_graph_add_tensor(graph, "conv_w", alo_tensor_clone(weight));
    int conv_out_id = alo_graph_add_tensor(graph, "conv_out", NULL);
    int relu_out_id = alo_graph_add_tensor(graph, "relu_out", NULL);
    int flat_out_id = alo_graph_add_tensor(graph, "flat_out", NULL);

    graph->input_ids[0] = inp_id;
    graph->num_inputs = 1;
    graph->output_ids[0] = flat_out_id;
    graph->num_outputs = 1;

    AloGraphNode n1 = {0};
    n1.type = ALO_NODE_CONV2D;
    strcpy(n1.name, "conv1");
    n1.input_ids[0] = inp_id; n1.input_ids[1] = w_id;
    n1.num_inputs = 2;
    n1.output_ids[0] = conv_out_id; n1.num_outputs = 1;
    n1.kernel_h = 3; n1.kernel_w = 3;
    n1.stride_h = 1; n1.stride_w = 1;
    n1.pad_h = 0; n1.pad_w = 0;
    n1.groups = 1;
    alo_graph_add_node(graph, &n1);

    AloGraphNode n2 = {0};
    n2.type = ALO_NODE_RELU;
    strcpy(n2.name, "relu1");
    n2.input_ids[0] = conv_out_id; n2.num_inputs = 1;
    n2.output_ids[0] = relu_out_id; n2.num_outputs = 1;
    alo_graph_add_node(graph, &n2);

    AloGraphNode n3 = {0};
    n3.type = ALO_NODE_FLATTEN;
    strcpy(n3.name, "flatten1");
    n3.input_ids[0] = relu_out_id; n3.num_inputs = 1;
    n3.output_ids[0] = flat_out_id; n3.num_outputs = 1;
    alo_graph_add_node(graph, &n3);

    alo_graph_print(graph);

    /* Run graph */
    AloTensor* result = alo_graph_run(graph, input);
    CHECK(result != NULL, "graph run produced output");
    if (result) {
        CHECK(result->ndim == 2 && result->shape[1] == 4, "graph output [1,4]");
        printf("  graph output: [%.1f, %.1f, %.1f, %.1f]\n",
               result->data[0], result->data[1], result->data[2], result->data[3]);
        /* Should be relu of conv2d: [18, 20, 26, 28] all positive -> same */
        CHECK(result->data[0] > 0, "graph output values positive (relu)");
        alo_tensor_free(result);
    }
    alo_graph_destroy(graph);

    /* ---- Cleanup ---- */
    alo_tensor_free(a);
    alo_tensor_free(ma); alo_tensor_free(mb); alo_tensor_free(mc);
    alo_tensor_free(orig); alo_tensor_free(qt);
    alo_tensor_free(input); alo_tensor_free(weight);
    alo_tensor_free(conv_out); alo_tensor_free(conv_pad);
    alo_tensor_free(pooled); alo_tensor_free(gavg);
    alo_tensor_free(gamma_t); alo_tensor_free(beta_t);
    alo_tensor_free(mean_t); alo_tensor_free(var_t);
    alo_tensor_free(bn_out);
    alo_tensor_free(flat); alo_tensor_free(reshaped);
    alo_tensor_free(c1); alo_tensor_free(c2); alo_tensor_free(catted);
    alo_device_destroy(dev);

    printf("\n  RESULTS: %d / %d passed\n", pass_count, test_count);
    if (pass_count == test_count)
        printf("  ALL TESTS PASSED\n\n");
    else
        printf("  SOME TESTS FAILED\n\n");

    return (pass_count == test_count) ? 0 : 1;
}
