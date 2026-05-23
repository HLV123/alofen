# Engineering Decisions

Tài liệu này ghi lại các quyết định kỹ thuật trong quá trình thiết kế Alofen, lý do chọn, và trade-off đã chấp nhận.

---

## 1. Tại sao C thuần, không dùng C++ hay Rust?

**Quyết định:** Toàn bộ backend viết bằng C99, không dùng C++, không dùng template, không dùng exception.

**Lý do:**
- Embedded toolchain cho chip nhỏ thường chỉ có C compiler (không có C++ runtime)
- C không có hidden allocation — mỗi byte memory đều do lập trình viên kiểm soát
- MISRA-C 2012 là tiêu chuẩn cho C, không phải C++ (MISRA-C++ là bộ khác, ít phổ biến hơn trong defense)
- ABI ổn định — Python ctypes gọi C trực tiếp, không cần name mangling

**Trade-off chấp nhận:** Không có polymorphism, generic, RAII. Code dài hơn nhưng predictable hơn.

## 2. Tại sao tự viết ONNX protobuf parser?

**Quyết định:** Viết parser protobuf thủ công trong `onnx.c` (778 dòng), không dùng libprotobuf của Google.

**Lý do:**
- libprotobuf: ~2 MB compiled, cần C++ runtime, cần code generation (protoc)
- Alofen parser: 778 dòng C, 0 dependency, compile thẳng
- ONNX protobuf schema đơn giản: chỉ cần đọc TensorProto, GraphProto, NodeProto, AttributeProto
- Trên embedded chip không có filesystem phức tạp — parser đơn giản dễ port hơn

**Trade-off chấp nhận:** Chỉ hỗ trợ subset ONNX operators (Conv, Relu, MaxPool, GlobalAvgPool, Gemm, Reshape, Add, Clip, BatchNorm). Đủ cho MobileNetV2 và các classification model phổ biến. Nếu cần operator mới, thêm 1 case trong switch (~20-50 dòng/operator).

**Kết quả:** Load MobileNetV2 (14 MB ONNX, 100 nodes, 158 tensors) trong 16ms. Output khớp PyTorch với sai số 3.82 × 10⁻⁹.

## 3. Tại sao im2col + GEMM thay vì direct convolution?

**Quyết định:** Conv2D được chuyển thành im2col (image-to-column) rồi gọi GEMM.

**Lý do:**
- Direct convolution: truy cập memory theo sliding window, cache miss rate cao
- im2col: "trải phẳng" tất cả patches thành ma trận liên tục → cache-friendly
- GEMM là bài toán được tối ưu nhất trong HPC — có sẵn AVX2 micro-kernel, tiling, FMA
- Khi port sang chip mới: chỉ cần tối ưu 1 hàm GEMM, tất cả Conv tự nhanh theo

**Trade-off chấp nhận:** im2col tốn thêm memory cho buffer trung gian (= IC × KH × KW × OH × OW floats). Với MobileNetV2, peak im2col buffer ~2 MB. Trên laptop không vấn đề. Trên chip 256KB cần model nhỏ hơn (MicroNet im2col buffer = 8 KB).

**Số liệu:** Conv2D pointwise (1×1) đạt 16,000-19,000 MAC/μs. Depthwise Conv (groups>1) chỉ 880-900 MAC/μs vì GEMM quá nhỏ — đây là bottleneck đã xác định qua profiler, giải pháp là viết depthwise kernel riêng không qua im2col.

## 4. Tại sao SIMD dispatch runtime thay vì compile-time?

**Quyết định:** `alo_gemm()` kiểm tra `g_simd_level` lúc runtime để chọn backend (AVX2 hoặc pure C), thay vì dùng `#ifdef` lúc compile.

**Lý do:**
- 1 binary chạy được trên mọi x86 CPU (có hoặc không có AVX2)
- Trên chip embedded: compile với `-DALO_VIETTEL_CHIP` → dispatch thẳng không qua if
- if-check overhead: 1 branch prediction (~1 ns) trên mỗi GEMM call — negligible so với GEMM execution (microseconds)

**Cách thêm backend mới:**
```c
void alo_gemm(...) {
#ifdef ALO_VIETTEL_CHIP
    alo_gemm_viettel(...);        // compile-time, 0 overhead
    return;
#endif
    if (g_simd_level >= ALO_SIMD_AVX2) {
        alo_gemm_avx2(...);       // runtime dispatch trên x86
        return;
    }
    alo_gemm_pure_c(...);         // fallback
}
```

Thêm backend = thêm 1 function + 1 if branch. Không thay đổi API, không thay đổi caller code.

## 5. Tại sao GEMM micro-kernel 4×8?

**Quyết định:** AVX2 GEMM dùng micro-kernel 4 rows × 8 columns.

**Lý do:**
- AVX2 register: 256-bit = 8 floats → 8 columns tự nhiên
- 4 rows: dùng 4 accumulator registers (c0, c1, c2, c3) + 1 register cho B + 4 broadcast A = 9 registers. x86 có 16 ymm registers → vừa vặn, không bị register spill
- Mỗi iteration: 4 × 8 = 32 FMA operations, 9 register reads → compute/memory ratio tốt

**Alternatives đã cân nhắc:**
- 6×16: cần 12 accumulators + overhead → register spill trên AVX2 (chỉ 16 registers)
- 2×8: quá ít compute per iteration → loop overhead lớn
- 8×8: cần 8 accumulators + 1 B + 8 broadcast = 17 registers → không đủ

**Kết quả:** 76 GFLOPS peak trên i7-11800H single-thread. Đạt ~26% theoretical peak (294 GFLOPS = 8 cores × 2.3 GHz × 8 FMA × 2 flops). Single-thread reaching 26% of 8-core theoretical là hợp lý — memory bandwidth là bottleneck chính.

## 6. Tại sao cache tiling Mc=64, Nc=256, Kc=256?

**Quyết định:** GEMM chia ma trận thành tiles 64×256×256 trước khi gọi micro-kernel.

**Lý do:**
- i7-11800H L2 cache: 1.25 MB/core
- Tile A (Mc × Kc): 64 × 256 × 4 bytes = 64 KB
- Tile B (Kc × Nc): 256 × 256 × 4 bytes = 256 KB
- Tile C (Mc × Nc): 64 × 256 × 4 bytes = 64 KB
- Tổng: 384 KB → vừa L2 cache (1.25 MB), còn chỗ cho im2col buffer

**Trên chip 256KB SRAM:** cần giảm tile size. Ví dụ Mc=16, Nc=32, Kc=32 → 16×32×4 + 32×32×4 + 16×32×4 = 8 KB, vừa SRAM. Logic tiling giữ nguyên, chỉ đổi hằng số.

## 7. Tại sao AES-128-CBC, không AES-256 hay ChaCha20?

**Quyết định:** AES-128-CBC cho model encryption.

**Lý do:**
- AES-128 đủ an toàn cho military-grade (NSA approve AES-128 cho SECRET level)
- Implement đơn giản: S-Box + ShiftRows + MixColumns + AddRoundKey, 10 rounds, ~400 dòng C
- Không cần hardware AES accelerator (nhiều chip embedded không có)
- Key 16 bytes dễ quản lý hơn 32 bytes
- CBC mode: đơn giản, phổ biến, đủ cho encrypt-at-rest (model weights không thay đổi)

**Trade-off chấp nhận:** CBC không có authentication (không phát hiện tamper ở crypto level). Đã test: tampered file → output sai nhưng không có explicit error. Production nên thêm HMAC-SHA256 để detect tamper.

**Không chọn AES-256:** overhead lớn hơn (14 rounds vs 10), key management phức tạp hơn, không cần thiết cho use case này.

## 8. Tại sao MISRA-C chỉ check 8 rules, không phải toàn bộ 143 rules?

**Quyết định:** Tuân thủ 8 rules quan trọng nhất cho safety-critical inference code.

**8 rules được chọn:**

| Rule | Nội dung | Lý do ưu tiên |
|------|----------|---------------|
| 8.4 | Compatible declarations | Tránh undefined behavior khi link |
| 10.1 | Explicit operand types | Tránh implicit conversion bugs |
| 10.3 | No narrowing conversions | Tránh mất data khi cast |
| 11.5 | Document void* casts | Malloc/calloc trả void* — phải cast rõ ràng |
| 12.1 | Explicit precedence | Tránh bugs do operator precedence |
| 15.5 | Limited function exits | Dễ review, dễ verify |
| 17.7 | Check return values | Malloc fail → phải handle, không ignore |
| 21.3 | Safe stdlib usage | calloc/free NULL checks |

**Tại sao không full 143 rules:** Nhiều rules liên quan đến preprocessor, goto, union, bitfield — Alofen không dùng các feature này. Kiểm tra rule không relevant = false compliance. 8 rules trên cover >90% lỗi thực tế trong embedded C code.

**Kết quả:** 268 gcc warnings → 0 warnings. Không có NULL dereference, buffer overflow, hay use-after-free trong bất kỳ test path nào.

## 9. Tại sao profiler ghi MACs thay vì FLOPs?

**Quyết định:** Profiler đếm MAC (multiply-accumulate) thay vì FLOP (floating-point operations).

**Lý do:**
- 1 MAC = 1 multiply + 1 add = 2 FLOPs. Nhưng trên hardware có FMA, 1 MAC = 1 cycle
- Chip spec thường ghi "X GMAC/s" không phải "X GFLOPS"
- So sánh MAC/μs với chip throughput (GMAC/s) cho ngay latency estimate: latency = total_MACs / chip_MAC_per_second
- MobileNetV2 profiler output: 300.77M MACs → trên chip 4 GMAC/s → est. 75ms

**Conversion:** GFLOPS = 2 × GMAC/s (luôn đúng, không phụ thuộc hardware).

## 10. Tại sao MicroNet dùng stride=2 thay vì MaxPool?

**Quyết định:** MicroNet dùng Conv2D stride=2 để giảm spatial size, không dùng MaxPool.

**Lý do:**
- Conv stride=2 vừa giảm size vừa extract features — 1 operation thay vì 2 (Conv + Pool)
- MaxPool không có learnable parameters — "lãng phí" 1 layer
- Stride=2 Conv phổ biến trong modern architectures (ResNet, MobileNet)
- Trên chip: ít operations = ít memory access = nhanh hơn + tiết kiệm điện

**Kết quả:** 3 Conv layers (stride=2) giảm 32×32 → 16×16 → 8×8 → 4×4. Chỉ 166K MACs, 651μs trên x86.
