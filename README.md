# Alofen

Inference engine cho chip AI tự chủ. Viết từ đầu bằng C, không phụ thuộc thư viện ngoài, chạy được trên chip embedded 256KB SRAM.

Load MobileNetV2 (3.5M params) từ ONNX, inference khớp PyTorch đến 3.82 × 10⁻⁹. SIMD AVX2+FMA đạt 76 GFLOPS. Mã hóa model AES-128. MISRA-C 2012, 0 warnings.

**Phần khó nhất đã xong** — software architecture hoàn chỉnh: inference engine, ONNX loader, graph optimizer, SIMD kernels, INT8 quantization, encryption, profiler, safety layer. Tất cả hoạt động, đã đo, đã verify. Phần còn lại là hardware-specific optimization — cần chip thật hoặc ít nhất ISA spec từ Viettel. Khi có, viết 1 file C (~200 dòng), 97% codebase giữ nguyên.

---

## Tài liệu

### Chưa biết lập trình — đọc `document/doc 0/`

| Thứ tự | File | Nội dung |
|--------|------|----------|
| 1 | WHY THIS EXISTS | Tại sao project này tồn tại, bài toán chip tự chủ, ứng dụng cụ thể |
| 2 | HOW IT WORKS PLAIN | Toàn bộ kỹ thuật giải thích bằng ngôn ngữ phổ thông, không có code |

### Biết Deep Learning — đọc `document/doc 1/`

| Thứ tự | File | Nội dung |
|--------|------|----------|
| 1 | README | Tổng quan project, cách build, cách chạy |
| 2 | architecture | Kiến trúc: Python → ctypes → C, Tensor struct, module map |
| 3 | how_inference_works | Pipeline: ONNX → parse → graph → im2col → GEMM → output |
| 4 | optimization_explained | 5 tầng tối ưu: graph fusion, tiling, SIMD, FMA, INT8 |
| 5 | for_defense_deployment | MISRA-C, AES-128, MicroNet, memory budget, chip porting |

### Engineer đánh giá — đọc `document/doc 2/`

| Thứ tự | File | Nội dung |
|--------|------|----------|
| 1 | TECHNICAL SUMMARY | Bài toán, kiến trúc, số liệu chính, scope — đọc 3 phút |
| 2 | ENGINEERING DECISIONS | 10 quyết định kỹ thuật, lý do, trade-off, alternatives |
| 3 | BENCHMARK REPORT | Tất cả số liệu thực đo, methodology, phân tích bottleneck |

---

## Build và chạy

```
.\build.bat
build\benchmark_simd.exe
python playground.py
python examples\profile_mobilenet.py
python examples\demo_micronet.py
```

Yêu cầu: Windows 10/11, GCC (MinGW-w64), Python 3.8+, NumPy.
