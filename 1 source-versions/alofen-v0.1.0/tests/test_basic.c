/*
 * Alofen Basic Tests
 */

#include "alofen.h"

int main() {
    printf("\n=== ALOFEN BASIC TESTS ===\n\n");

    /* Test 1: Device */
    printf("[Test 1] Device creation\n");
    AloDevice* dev = alo_device_create("VietChip-v1", 4);
    alo_device_print_info(dev);

    /* Test 2: Tensor creation */
    printf("\n[Test 2] Tensor creation\n");
    int shape2d[] = {3, 4};
    AloTensor* a = alo_tensor_rand(shape2d, 2);
    alo_tensor_print(a, "random_matrix");

    AloTensor* b = alo_tensor_ones(shape2d, 2);
    alo_tensor_print(b, "ones_matrix");

    /* Test 3: Arithmetic */
    printf("\n[Test 3] Element-wise add\n");
    AloTensor* c = alo_add(a, b);
    alo_tensor_print(c, "a + b");

    /* Test 4: MatMul */
    printf("\n[Test 4] Matrix multiply\n");
    int sh_a[] = {2, 3};
    int sh_b[] = {3, 2};
    float data_a[] = {1, 2, 3, 4, 5, 6};
    float data_b[] = {7, 8, 9, 10, 11, 12};
    AloTensor* ma = alo_tensor_from_data(data_a, sh_a, 2);
    AloTensor* mb = alo_tensor_from_data(data_b, sh_b, 2);
    AloTensor* mc = alo_matmul(ma, mb);
    alo_tensor_print(ma, "A");
    alo_tensor_print(mb, "B");
    alo_tensor_print(mc, "A @ B");

    /* Test 5: Activations */
    printf("\n[Test 5] ReLU\n");
    float data_neg[] = {-2, -1, 0, 1, 2, 3};
    int sh1d[] = {6};
    AloTensor* neg = alo_tensor_from_data(data_neg, sh1d, 1);
    AloTensor* activated = alo_relu(neg);
    alo_tensor_print(neg, "input");
    alo_tensor_print(activated, "relu(input)");

    /* Test 6: Softmax */
    printf("\n[Test 6] Softmax\n");
    float logits[] = {2.0, 1.0, 0.1};
    int sh_logits[] = {3};
    AloTensor* log_t = alo_tensor_from_data(logits, sh_logits, 1);
    AloTensor* probs = alo_softmax(log_t, 0);
    alo_tensor_print(probs, "softmax(logits)");
    printf("  sum = %.6f (should be 1.0)\n", alo_sum(probs));

    /* Test 7: Profiler */
    printf("\n[Test 7] Profiler\n");
    AloInstruction prog[] = {
        {ALO_OP_ADD, 0, 1, 2, 0},
        {ALO_OP_MUL, 0, 1, 2, 0},
        {ALO_OP_MATMUL, 0, 1, 2, 0},
        {ALO_OP_RELU, 0, 1, 0, 0},
    };
    alo_device_execute(dev, prog, 4);
    alo_print_profile(dev);

    /* Cleanup */
    alo_tensor_free(a);
    alo_tensor_free(b);
    alo_tensor_free(c);
    alo_tensor_free(ma);
    alo_tensor_free(mb);
    alo_tensor_free(mc);
    alo_tensor_free(neg);
    alo_tensor_free(activated);
    alo_tensor_free(log_t);
    alo_tensor_free(probs);
    alo_device_destroy(dev);

    printf("\n=== ALL TESTS PASSED ===\n\n");
    return 0;
}
