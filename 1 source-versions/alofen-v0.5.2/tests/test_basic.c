/*
 * Alofen v0.4.1 - Full Test Suite
 * Covers: v0.2 tests + Conv2D, Pooling, BatchNorm, Flatten,
 *         Concat, MemPool, Graph, Optimizer, im2col,
 *         MISRA-C safety (NULL, shape, overflow, diagnostics)
 */

#include "alofen.h"
#include "alofen_safety.h"
#include <stdint.h>

static int test_count = 0, pass_count = 0;

#define CHECK(cond, msg) do { \
    test_count++; \
    if (cond) { pass_count++; printf("  [PASS] %s\n", msg); } \
    else { printf("  [FAIL] %s\n", msg); } \
} while(0)

int main() {
    printf("\n  ALOFEN v0.4.1 TEST SUITE\n");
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

    /* ---- 6. Conv2D (naive, functional API) ---- */
    printf("\n--- Conv2D ---\n");
    int sh_in[] = {1, 1, 4, 4};
    float img[] = { 1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16 };
    AloTensor* input = alo_tensor_from_data(img, sh_in, 4);
    CHECK(input && input->size == 16, "conv input [1,1,4,4]");

    int sh_w[] = {1, 1, 3, 3};
    float kern[] = {1,0,0, 0,1,0, 0,0,1};
    AloTensor* weight = alo_tensor_from_data(kern, sh_w, 4);

    AloTensor* conv_out = alo_conv2d(input, weight, NULL, 1, 1, 0, 0, 1);
    CHECK(conv_out != NULL, "conv2d output exists");
    CHECK(conv_out->shape[2] == 2 && conv_out->shape[3] == 2, "conv2d output [1,1,2,2]");
    CHECK(fabsf(conv_out->data[0] - 18.0f) < 0.01f, "conv2d value [0,0]=18");

    /* ---- 7. Conv2D padded ---- */
    printf("--- Conv2D (padded) ---\n");
    AloTensor* conv_pad = alo_conv2d(input, weight, NULL, 1, 1, 1, 1, 1);
    CHECK(conv_pad && conv_pad->shape[2] == 4 && conv_pad->shape[3] == 4,
          "conv2d pad=1 -> [1,1,4,4]");

    /* ---- 8. im2col Conv2D (fused path) ---- */
    printf("--- Conv2D im2col ---\n");
    AloTensor* conv_im2col = alo_conv2d_fused(input, weight, NULL,
                                               1, 1, 0, 0, 1, 0, 0, 0, 0);
    CHECK(conv_im2col != NULL, "im2col conv output exists");
    CHECK(conv_im2col->shape[2] == 2 && conv_im2col->shape[3] == 2, "im2col conv [1,1,2,2]");
    CHECK(fabsf(conv_im2col->data[0] - 18.0f) < 0.01f, "im2col conv [0,0]=18");
    printf("  im2col output: [%.0f, %.0f, %.0f, %.0f]\n",
           conv_im2col->data[0], conv_im2col->data[1],
           conv_im2col->data[2], conv_im2col->data[3]);

    /* ---- 9. im2col Conv2D + fused ReLU ---- */
    printf("--- Conv2D fused ReLU ---\n");
    /* Use negative bias to make some outputs negative */
    int sh_b[] = {1};
    float bias_neg[] = {-25.0f};
    AloTensor* bias_t = alo_tensor_from_data(bias_neg, sh_b, 1);
    AloTensor* conv_fused = alo_conv2d_fused(input, weight, bias_t,
                                              1, 1, 0, 0, 1, 1, 0, 0, 0);
    /* 18-25=-7 -> relu -> 0, 21-25=-4 -> 0, 30-25=5 -> 5, 33-25=8 -> 8 */
    CHECK(conv_fused != NULL, "fused conv+relu exists");
    CHECK(fabsf(conv_fused->data[0] - 0.0f) < 0.01f, "fused relu clamps negative");
    CHECK(fabsf(conv_fused->data[2] - 5.0f) < 0.01f, "fused relu passes positive");
    printf("  fused output: [%.0f, %.0f, %.0f, %.0f]\n",
           conv_fused->data[0], conv_fused->data[1],
           conv_fused->data[2], conv_fused->data[3]);

    /* ---- 10. MaxPool2D ---- */
    printf("--- MaxPool2D ---\n");
    AloTensor* pooled = alo_maxpool2d(input, 2, 2, 2, 2, 0, 0);
    CHECK(pooled && pooled->shape[2] == 2, "maxpool [1,1,2,2]");
    CHECK(fabsf(pooled->data[0] - 6.0f) < 0.01f &&
          fabsf(pooled->data[3] - 16.0f) < 0.01f,
          "maxpool values [6,8,14,16]");

    /* ---- 11. GlobalAvgPool ---- */
    printf("--- GlobalAvgPool ---\n");
    AloTensor* gavg = alo_global_avgpool(input);
    CHECK(gavg && gavg->shape[2] == 1 && gavg->shape[3] == 1, "global_avgpool shape");
    CHECK(fabsf(gavg->data[0] - 8.5f) < 0.01f, "global_avgpool value=8.5");

    /* ---- 12. BatchNorm ---- */
    printf("--- BatchNorm ---\n");
    int sh1[] = {1};
    float g_val[] = {2.0f}, b_val[] = {1.0f};
    float m_val[] = {8.5f}, v_val[] = {21.25f};
    AloTensor* gamma_t = alo_tensor_from_data(g_val, sh1, 1);
    AloTensor* beta_t = alo_tensor_from_data(b_val, sh1, 1);
    AloTensor* mean_t = alo_tensor_from_data(m_val, sh1, 1);
    AloTensor* var_t = alo_tensor_from_data(v_val, sh1, 1);
    AloTensor* bn_out = alo_batchnorm(input, gamma_t, beta_t, mean_t, var_t, 1e-5f);
    CHECK(bn_out && fabsf(bn_out->data[0] - (-2.254f)) < 0.05f, "batchnorm value");

    /* ---- 13. Flatten ---- */
    printf("--- Flatten ---\n");
    AloTensor* flat = alo_flatten(input, 1);
    CHECK(flat && flat->ndim == 2 && flat->shape[1] == 16, "flatten [1,16]");

    /* ---- 14. Reshape ---- */
    printf("--- Reshape ---\n");
    int rsh[] = {4, 4};
    AloTensor* reshaped = alo_reshape(input, rsh, 2);
    CHECK(reshaped && reshaped->shape[0] == 4, "reshape [4,4]");

    /* ---- 15. Concat ---- */
    printf("--- Concat ---\n");
    float d1[] = {1,2,3}, d2[] = {4,5,6};
    int sh1d[] = {3};
    AloTensor* c1 = alo_tensor_from_data(d1, sh1d, 1);
    AloTensor* c2 = alo_tensor_from_data(d2, sh1d, 1);
    AloTensor* cat_inputs[] = {c1, c2};
    AloTensor* catted = alo_concat(cat_inputs, 2, 0);
    CHECK(catted && catted->shape[0] == 6 && catted->data[5] == 6.0f, "concat [6]");

    /* ---- 16. Memory Pool ---- */
    printf("--- Memory Pool ---\n");
    AloMemPool* pool = alo_pool_create(1024 * 1024);
    CHECK(pool != NULL, "pool create 1MB");
    float* p1 = (float*)alo_pool_alloc(pool, 256 * sizeof(float));
    float* p2 = (float*)alo_pool_alloc(pool, 512 * sizeof(float));
    CHECK(p1 && p2 && p1 != p2, "pool alloc two blocks");
    alo_pool_reset(pool);
    CHECK(pool->offset == 0, "pool reset");
    alo_pool_destroy(pool);

    /* ============================================
     *  OPTIMIZER TESTS
     * ============================================ */

    /* ---- 17. Conv+BN Fusion ---- */
    printf("\n--- Optimizer: Conv+BN Fusion ---\n");
    {
        AloGraph* g = alo_graph_create();

        /* Tensors: input(0), conv_w(1), conv_b(2), conv_out(3),
           bn_gamma(4), bn_beta(5), bn_mean(6), bn_var(7), bn_out(8) */
        int inp_id = alo_graph_add_tensor(g, "input", NULL);

        /* Weight 1x1 conv: just scale by 1 for simplicity */
        int sw2[] = {1, 1, 3, 3};
        AloTensor* cw = alo_tensor_from_data(kern, sw2, 4); /* reuse diagonal kernel */
        int w_id = alo_graph_add_tensor(g, "conv_w", cw);
        int b_id = alo_graph_add_tensor(g, "conv_b", alo_tensor_zeros(sh1, 1));
        int co_id = alo_graph_add_tensor(g, "conv_out", NULL);

        /* BN params: gamma=2, beta=0.5, mean=0, var=1 => scale=2, shift=0.5 */
        float gv2[] = {2.0f}, bv2[] = {0.5f}, mv2[] = {0.0f}, vv2[] = {1.0f};
        int gid = alo_graph_add_tensor(g, "gamma", alo_tensor_from_data(gv2, sh1, 1));
        int bid2 = alo_graph_add_tensor(g, "beta", alo_tensor_from_data(bv2, sh1, 1));
        int mid = alo_graph_add_tensor(g, "mean", alo_tensor_from_data(mv2, sh1, 1));
        int vid = alo_graph_add_tensor(g, "var", alo_tensor_from_data(vv2, sh1, 1));
        int bno_id = alo_graph_add_tensor(g, "bn_out", NULL);

        g->input_ids[0] = inp_id; g->num_inputs = 1;
        g->output_ids[0] = bno_id; g->num_outputs = 1;

        /* Conv node */
        AloGraphNode n1 = {0};
        n1.type = ALO_NODE_CONV2D;
        strcpy(n1.name, "conv1");
        n1.input_ids[0] = inp_id; n1.input_ids[1] = w_id; n1.input_ids[2] = b_id;
        n1.num_inputs = 3;
        n1.output_ids[0] = co_id; n1.num_outputs = 1;
        n1.kernel_h = 3; n1.kernel_w = 3;
        n1.stride_h = 1; n1.stride_w = 1;
        n1.groups = 1;
        alo_graph_add_node(g, &n1);

        /* BN node */
        AloGraphNode n2 = {0};
        n2.type = ALO_NODE_BATCHNORM;
        strcpy(n2.name, "bn1");
        n2.input_ids[0] = co_id; n2.input_ids[1] = gid;
        n2.input_ids[2] = bid2; n2.input_ids[3] = mid; n2.input_ids[4] = vid;
        n2.num_inputs = 5;
        n2.output_ids[0] = bno_id; n2.num_outputs = 1;
        n2.epsilon = 1e-5f;
        alo_graph_add_node(g, &n2);

        printf("  Before optimization:\n");
        alo_graph_print(g);

        /* Run reference (unoptimized) */
        AloTensor* ref = alo_graph_run(g, input);

        /* Reload graph fresh for optimization (re-create to avoid stale state) */
        /* Actually, since fusion modifies weights in-place and kills BN,
           we already have the fused graph. Let's just verify by re-running. */

        /* Reset input tensor */
        if (g->tensors[g->input_ids[0]])
            alo_tensor_free(g->tensors[g->input_ids[0]]);
        g->tensors[g->input_ids[0]] = NULL;

        /* Now run the fused graph */
        /* But wait - we already ran it unoptimized. For proper test,
           let's just check the BN node is now dead and weights are correct. */

        /* Actually let's build a fresh graph and optimize before running */
        alo_graph_destroy(g);

        g = alo_graph_create();
        inp_id = alo_graph_add_tensor(g, "input", NULL);
        cw = alo_tensor_from_data(kern, sw2, 4);
        w_id = alo_graph_add_tensor(g, "conv_w", cw);
        b_id = alo_graph_add_tensor(g, "conv_b", alo_tensor_zeros(sh1, 1));
        co_id = alo_graph_add_tensor(g, "conv_out", NULL);
        gid = alo_graph_add_tensor(g, "gamma", alo_tensor_from_data(gv2, sh1, 1));
        bid2 = alo_graph_add_tensor(g, "beta", alo_tensor_from_data(bv2, sh1, 1));
        mid = alo_graph_add_tensor(g, "mean", alo_tensor_from_data(mv2, sh1, 1));
        vid = alo_graph_add_tensor(g, "var", alo_tensor_from_data(vv2, sh1, 1));
        bno_id = alo_graph_add_tensor(g, "bn_out", NULL);
        g->input_ids[0] = inp_id; g->num_inputs = 1;
        g->output_ids[0] = bno_id; g->num_outputs = 1;

        n1.input_ids[0] = inp_id; n1.input_ids[1] = w_id; n1.input_ids[2] = b_id;
        n1.output_ids[0] = co_id;
        alo_graph_add_node(g, &n1);
        n2.input_ids[0] = co_id; n2.input_ids[1] = gid;
        n2.input_ids[2] = bid2; n2.input_ids[3] = mid; n2.input_ids[4] = vid;
        n2.output_ids[0] = bno_id;
        alo_graph_add_node(g, &n2);

        int fused = alo_opt_fuse_conv_bn(g);
        CHECK(fused == 1, "conv+bn fusion: 1 pair fused");
        CHECK(g->nodes[1].dead == 1, "bn node marked dead");

        /* Verify fused weights: scale=2/sqrt(1+eps)~=2, W_new = 2*W_old */
        AloTensor* fused_w = g->tensors[w_id];
        CHECK(fabsf(fused_w->data[0] - 2.0f) < 0.01f, "fused weight[0]=2*1=2");

        /* Verify fused bias: shift=0.5-0*2=0.5, b_new = 2*0 + 0.5 = 0.5 */
        AloTensor* fused_b = g->tensors[b_id];
        CHECK(fabsf(fused_b->data[0] - 0.5f) < 0.01f, "fused bias[0]=0.5");

        /* Run optimized graph and compare with reference */
        AloTensor* opt_result = alo_graph_run(g, input);
        CHECK(opt_result != NULL, "optimized graph runs");

        /* Reference: conv diagonal kernel on [1..16] -> [18,21,30,33]
           then BN: 2*x + 0.5 -> [36.5, 42.5, 60.5, 66.5] */
        if (opt_result && ref) {
            float max_diff = 0;
            for (size_t i = 0; i < ref->size && i < opt_result->size; i++) {
                float diff = fabsf(ref->data[i] - opt_result->data[i]);
                if (diff > max_diff) max_diff = diff;
            }
            CHECK(max_diff < 0.01f, "fused output matches reference");
            printf("  max diff: %.6f\n", max_diff);
            printf("  ref:  [%.1f, %.1f, %.1f, %.1f]\n",
                   ref->data[0], ref->data[1], ref->data[2], ref->data[3]);
            printf("  fused:[%.1f, %.1f, %.1f, %.1f]\n",
                   opt_result->data[0], opt_result->data[1],
                   opt_result->data[2], opt_result->data[3]);
        }

        printf("  After optimization:\n");
        alo_graph_print(g);

        if (ref) alo_tensor_free(ref);
        if (opt_result) alo_tensor_free(opt_result);
        alo_graph_destroy(g);
    }

    /* ---- 18. Activation Fusion ---- */
    printf("--- Optimizer: Activation Fusion ---\n");
    {
        AloGraph* g = alo_graph_create();
        int inp_id = alo_graph_add_tensor(g, "input", NULL);
        int sw2[] = {1, 1, 3, 3};
        AloTensor* cw = alo_tensor_from_data(kern, sw2, 4);
        int w_id = alo_graph_add_tensor(g, "conv_w", cw);
        int co_id = alo_graph_add_tensor(g, "conv_out", NULL);
        int relu_id = alo_graph_add_tensor(g, "relu_out", NULL);

        g->input_ids[0] = inp_id; g->num_inputs = 1;
        g->output_ids[0] = relu_id; g->num_outputs = 1;

        AloGraphNode n1 = {0};
        n1.type = ALO_NODE_CONV2D;
        strcpy(n1.name, "conv1");
        n1.input_ids[0] = inp_id; n1.input_ids[1] = w_id;
        n1.num_inputs = 2;
        n1.output_ids[0] = co_id; n1.num_outputs = 1;
        n1.kernel_h = 3; n1.kernel_w = 3;
        n1.stride_h = 1; n1.stride_w = 1;
        n1.groups = 1;
        alo_graph_add_node(g, &n1);

        AloGraphNode n2 = {0};
        n2.type = ALO_NODE_RELU;
        strcpy(n2.name, "relu1");
        n2.input_ids[0] = co_id; n2.num_inputs = 1;
        n2.output_ids[0] = relu_id; n2.num_outputs = 1;
        alo_graph_add_node(g, &n2);

        int fused = alo_opt_fuse_activation(g);
        CHECK(fused == 1, "activation fusion: 1 relu fused");
        CHECK(g->nodes[0].fused_relu == 1, "conv has fused_relu flag");
        CHECK(g->nodes[1].dead == 1, "relu node dead");

        /* Run and verify (all values are positive so no clamping) */
        AloTensor* result = alo_graph_run(g, input);
        CHECK(result && fabsf(result->data[0] - 18.0f) < 0.01f,
              "fused conv+relu output correct");

        alo_graph_print(g);
        if (result) alo_tensor_free(result);
        alo_graph_destroy(g);
    }

    /* ---- 19. Full optimization pipeline: Conv+BN+ReLU ---- */
    printf("--- Optimizer: Full Conv+BN+ReLU Pipeline ---\n");
    {
        AloGraph* g = alo_graph_create();
        int inp_id = alo_graph_add_tensor(g, "input", NULL);
        int sw2[] = {1, 1, 3, 3};
        AloTensor* cw = alo_tensor_from_data(kern, sw2, 4);
        int w_id = alo_graph_add_tensor(g, "conv_w", cw);
        int co_id = alo_graph_add_tensor(g, "conv_out", NULL);
        float gv[] = {1.0f}, bv[] = {0.0f}, mv[] = {0.0f}, vv[] = {1.0f};
        int gid = alo_graph_add_tensor(g, "gamma", alo_tensor_from_data(gv, sh1, 1));
        int bid2 = alo_graph_add_tensor(g, "beta", alo_tensor_from_data(bv, sh1, 1));
        int mid = alo_graph_add_tensor(g, "mean", alo_tensor_from_data(mv, sh1, 1));
        int vid = alo_graph_add_tensor(g, "var", alo_tensor_from_data(vv, sh1, 1));
        int bno_id = alo_graph_add_tensor(g, "bn_out", NULL);
        int relu_id = alo_graph_add_tensor(g, "relu_out", NULL);

        g->input_ids[0] = inp_id; g->num_inputs = 1;
        g->output_ids[0] = relu_id; g->num_outputs = 1;

        /* Conv */
        AloGraphNode n1 = {0};
        n1.type = ALO_NODE_CONV2D; strcpy(n1.name, "conv1");
        n1.input_ids[0] = inp_id; n1.input_ids[1] = w_id; n1.num_inputs = 2;
        n1.output_ids[0] = co_id; n1.num_outputs = 1;
        n1.kernel_h = 3; n1.kernel_w = 3; n1.stride_h = 1; n1.stride_w = 1; n1.groups = 1;
        alo_graph_add_node(g, &n1);

        /* BN (identity: gamma=1, beta=0, mean=0, var=1) */
        AloGraphNode n2 = {0};
        n2.type = ALO_NODE_BATCHNORM; strcpy(n2.name, "bn1");
        n2.input_ids[0] = co_id; n2.input_ids[1] = gid; n2.input_ids[2] = bid2;
        n2.input_ids[3] = mid; n2.input_ids[4] = vid; n2.num_inputs = 5;
        n2.output_ids[0] = bno_id; n2.num_outputs = 1; n2.epsilon = 1e-5f;
        alo_graph_add_node(g, &n2);

        /* ReLU */
        AloGraphNode n3 = {0};
        n3.type = ALO_NODE_RELU; strcpy(n3.name, "relu1");
        n3.input_ids[0] = bno_id; n3.num_inputs = 1;
        n3.output_ids[0] = relu_id; n3.num_outputs = 1;
        alo_graph_add_node(g, &n3);

        printf("  Before: 3 nodes (Conv, BN, ReLU)\n");
        int total = alo_graph_optimize(g);

        /* After optimization: should be 1 node (Conv+BN+ReLU fused) */
        int alive = 0;
        for (int i = 0; i < g->num_nodes; i++)
            if (!g->nodes[i].dead) alive++;
        CHECK(alive == 1, "after opt: 1 alive node (was 3)");
        CHECK(g->nodes[0].fused_relu == 1, "conv has fused relu");
        CHECK(total >= 2, "optimizer made >= 2 changes");

        AloTensor* result = alo_graph_run(g, input);
        CHECK(result != NULL, "optimized pipeline produces output");
        /* Conv with identity BN + ReLU = same as plain conv (all positive) */
        if (result)
            printf("  output: [%.1f, %.1f, %.1f, %.1f]\n",
                   result->data[0], result->data[1],
                   result->data[2], result->data[3]);
        CHECK(result && fabsf(result->data[0] - 18.0f) < 0.1f,
              "pipeline output correct");

        alo_graph_print(g);
        if (result) alo_tensor_free(result);
        alo_graph_destroy(g);
    }

    /* ---- 20. im2col larger conv (multi-channel) ---- */
    printf("--- im2col Multi-channel ---\n");
    {
        /* 2 input channels, 2 output channels, 3x3 conv */
        int sh_in2[] = {1, 2, 4, 4};
        float img2[32];
        for (int i = 0; i < 32; i++) img2[i] = (float)(i + 1);
        AloTensor* in2ch = alo_tensor_from_data(img2, sh_in2, 4);

        int sh_w2[] = {2, 2, 3, 3};
        float w2[36];
        for (int i = 0; i < 36; i++) w2[i] = (i % 2 == 0) ? 0.1f : -0.1f;
        AloTensor* w2t = alo_tensor_from_data(w2, sh_w2, 4);

        AloTensor* out_naive = alo_conv2d(in2ch, w2t, NULL, 1, 1, 0, 0, 1);
        AloTensor* out_im2col = alo_conv2d_fused(in2ch, w2t, NULL,
                                                  1, 1, 0, 0, 1, 0, 0, 0, 0);

        CHECK(out_naive && out_im2col, "multi-ch conv both produce output");
        if (out_naive && out_im2col) {
            float max_diff = 0;
            for (size_t i = 0; i < out_naive->size; i++) {
                float d = fabsf(out_naive->data[i] - out_im2col->data[i]);
                if (d > max_diff) max_diff = d;
            }
            CHECK(max_diff < 0.01f, "im2col matches naive (multi-ch)");
            printf("  max diff: %.6f\n", max_diff);
        }

        alo_tensor_free(in2ch); alo_tensor_free(w2t);
        if (out_naive) alo_tensor_free(out_naive);
        if (out_im2col) alo_tensor_free(out_im2col);
    }

    /* ---- MISRA Safety Tests (v0.4) ---- */
    printf("\n--- MISRA Safety: NULL handling ---\n");
    {
        AloTensor* null_add = alo_add(NULL, NULL);
        CHECK(null_add == NULL, "alo_add(NULL,NULL) returns NULL");

        AloTensor* null_matmul = alo_matmul(NULL, NULL);
        CHECK(null_matmul == NULL, "alo_matmul(NULL,NULL) returns NULL");

        AloTensor* null_relu = alo_relu(NULL);
        CHECK(null_relu == NULL, "alo_relu(NULL) returns NULL");

        AloTensor* null_clone = alo_tensor_clone(NULL);
        CHECK(null_clone == NULL, "alo_tensor_clone(NULL) returns NULL");

        /* Free NULL should not crash */
        alo_tensor_free(NULL);
        CHECK(1, "alo_tensor_free(NULL) no crash");

        /* Zero grad on NULL should not crash */
        alo_zero_grad(NULL);
        CHECK(1, "alo_zero_grad(NULL) no crash");
    }

    printf("--- MISRA Safety: Shape validation ---\n");
    {
        int shape_a[] = {2, 3};
        int shape_b[] = {3, 4};
        AloTensor* ta = alo_tensor_ones(shape_a, 2);
        AloTensor* tb = alo_tensor_ones(shape_b, 2);
        AloTensor* bad_add = alo_add(ta, tb);
        CHECK(bad_add == NULL, "alo_add shape mismatch returns NULL");

        /* Invalid ndim */
        AloTensor* bad_dim = alo_tensor_create(shape_a, 0, ALO_FLOAT32);
        CHECK(bad_dim == NULL, "ndim=0 returns NULL");

        AloTensor* bad_dim2 = alo_tensor_create(shape_a, 9, ALO_FLOAT32);
        CHECK(bad_dim2 == NULL, "ndim=9 (>MAX_DIMS) returns NULL");

        /* NULL shape */
        AloTensor* null_shape = alo_tensor_create(NULL, 2, ALO_FLOAT32);
        CHECK(null_shape == NULL, "NULL shape returns NULL");

        alo_tensor_free(ta);
        alo_tensor_free(tb);
    }

    printf("--- MISRA Safety: Overflow detection ---\n");
    {
        /* Overflow: 2^31 * 2^31 would overflow size_t on 32-bit */
        int huge_shape[] = {1000000, 1000000};
        /* This should either return NULL or succeed depending on memory */
        /* The point is it doesn't crash due to overflow */
        AloTensor* huge = alo_tensor_create(huge_shape, 2, ALO_FLOAT32);
        if (huge) {
            CHECK(huge->size == 1000000000000UL, "huge tensor size correct");
            alo_tensor_free(huge);
        } else {
            CHECK(1, "huge tensor safely fails (OOM or overflow)");
        }
    }

    printf("--- MISRA Safety: Diagnostics ---\n");
    {
        alo_print_diagnostics();
        CHECK(1, "diagnostics printed without crash");
    }

    /* ---- Cleanup ---- */
    alo_tensor_free(a);
    alo_tensor_free(ma); alo_tensor_free(mb); alo_tensor_free(mc);
    alo_tensor_free(orig); alo_tensor_free(qt);
    alo_tensor_free(input); alo_tensor_free(weight);
    alo_tensor_free(conv_out); alo_tensor_free(conv_pad);
    alo_tensor_free(conv_im2col); alo_tensor_free(bias_t); alo_tensor_free(conv_fused);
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
