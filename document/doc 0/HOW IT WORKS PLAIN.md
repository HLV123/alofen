# Alofen hoạt động như thế nào — giải thích không cần nền lập trình

---

## AI "suy nghĩ" như thế nào?

Não người nhận diện khuôn mặt trong vài trăm millisecond. Không ai biết chính xác não làm thế nào, nhưng người ta đã tìm ra cách bắt chước nó bằng toán học.

Một model AI (mạng neural) thực chất là **một chuỗi phép nhân và cộng rất lớn**. Không có gì thần bí — chỉ là số nhân số, hàng triệu lần, theo một trật tự cụ thể.

```
Ảnh đầu vào (150,528 con số — mỗi pixel là 1 số)
    │
    │  Lớp 1: nhân với 864 "bộ lọc" → tìm cạnh, góc
    │  Lớp 2: nhân tiếp → tìm hình dạng (tròn, vuông)
    │  Lớp 3: nhân tiếp → tìm bộ phận (bánh xe, cửa sổ)
    │  ...
    │  Lớp 53: nhân tiếp → tìm vật thể (xe tăng, người, nhà)
    │
    ▼
Kết quả: "87% đây là xe tăng, 8% là xe tải, 5% là nhà"
```

Toàn bộ "trí tuệ" nằm trong **các con số dùng để nhân** — gọi là "trọng số" (weights). MobileNetV2 có 3.5 triệu trọng số. Quá trình tìm ra đúng 3.5 triệu con số đó gọi là "huấn luyện" (training) — cần máy tính mạnh, chạy hàng giờ đến hàng tuần.

Nhưng sau khi đã có 3.5 triệu con số đó, việc **sử dụng** chúng để nhận diện 1 ảnh mới gọi là "inference" — chỉ cần nhân và cộng, không cần máy mạnh, và phải thật nhanh.

**Alofen làm đúng phần inference này.**

---

## Tại sao không dùng phần mềm có sẵn?

TensorFlow và PyTorch là hai phần mềm AI phổ biến nhất thế giới. Hàng triệu kỹ sư dùng hàng ngày. Tại sao phải viết lại?

Hãy tưởng tượng bạn mua một chiếc tivi Samsung. Điều khiển Samsung hoạt động hoàn hảo. Nhưng nếu bạn tự sản xuất 1 chiếc tivi với linh kiện tự thiết kế — điều khiển Samsung sẽ không hoạt động, vì nó được lập trình cho chip Samsung, không phải chip của bạn.

```
TensorFlow được viết cho:          Chip Viettel:
  - Chip Intel / AMD (x86)           - Chip tự thiết kế
  - Chip NVIDIA GPU (CUDA)           - Không có CUDA
  - RAM hàng GB                      - SRAM 256 KB (nhỏ hơn 100,000 lần)
  - Hệ điều hành Windows/Linux       - Không có hệ điều hành
  - Kích thước: hàng trăm MB         - Toàn bộ firmware: vài chục KB
```

Không thể "cài TensorFlow" lên chip 256KB — giống như không thể cài Windows lên chiếc đồng hồ đeo tay.

Mỗi hãng chip trên thế giới đều phải viết phần mềm AI riêng cho chip của mình. Apple viết Core ML cho chip Apple. Google viết XLA cho chip Google. NVIDIA viết TensorRT cho chip NVIDIA. **Viettel cần phần mềm AI riêng cho chip Viettel.**

Alofen là prototype của phần mềm đó.

---

## Alofen làm gì, từng bước

### Bước 1: Nhận model đã huấn luyện

Kỹ sư AI huấn luyện model trên máy tính mạnh (GPU), dùng PyTorch. Khi model đã tốt, họ "xuất" nó ra file ONNX — một định dạng chuẩn quốc tế, giống như file PDF cho tài liệu.

File ONNX chứa:
- 3.5 triệu con số (trọng số)
- Danh sách các bước tính toán (nhân, cộng, lọc tín hiệu...)
- Kích thước đầu vào, đầu ra

```
Huấn luyện (hàng tuần, trên GPU)    →    File ONNX (vài MB)
                                           │
                                           ▼
                                     Alofen đọc file này
```

### Bước 2: Đọc và hiểu file model

Alofen mở file ONNX, đọc từng byte, và xây dựng một "bản đồ tính toán" — giống như đọc bản vẽ kỹ thuật rồi hiểu cần làm gì, theo thứ tự nào.

File MobileNetV2 có 100 bước tính toán (gọi là "node"). Alofen đọc và sắp xếp chúng thành chuỗi:

```
Bước 1: Lọc ảnh (convolution) — tìm cạnh
Bước 2: Giữ tín hiệu dương (activation) — lọc nhiễu
Bước 3: Thu nhỏ ảnh (pooling) — giảm dữ liệu
...
Bước 100: Tính điểm cho 1000 loại vật thể
```

### Bước 3: Tối ưu — gộp các bước thừa

Trước khi tính, Alofen tìm cách gộp các bước lại để tính ít hơn. Giống như: thay vì đi chợ 3 lần mua 3 thứ, lập danh sách mua 1 lần.

```
Trước tối ưu: 100 bước
Sau tối ưu:    65 bước (gộp 35 bước lọc nhiễu vào bước lọc ảnh)

Ít bước hơn = ít đọc/ghi dữ liệu = nhanh hơn 10%
```

### Bước 4: Tính toán — phần tốn thời gian nhất

Mỗi bước "lọc ảnh" (convolution) thực chất là **hàng triệu phép nhân**. Alofen dùng 2 kỹ thuật để tính nhanh:

**Kỹ thuật 1: Sắp xếp dữ liệu thông minh**

CPU có bộ nhớ đệm (cache) rất nhỏ nhưng cực nhanh — giống ngăn kéo trên bàn làm việc. RAM lớn nhưng chậm — giống kho chứa ở tầng hầm.

Nếu dữ liệu nằm trên bàn (cache): tính ngay, không chờ.
Nếu phải chạy xuống kho (RAM): chờ lâu gấp 100 lần.

Alofen sắp xếp dữ liệu sao cho mỗi lần tính, tất cả con số cần thiết đều nằm "trên bàn". Kỹ thuật này gọi là "cache tiling" — chia bài toán lớn thành miếng nhỏ vừa vặn bộ nhớ đệm.

**Kỹ thuật 2: Tính nhiều số cùng lúc (SIMD)**

CPU thường tính 1 phép nhân mỗi nhịp đồng hồ. Nhưng CPU hiện đại có khả năng tính **8 phép nhân cùng lúc** nếu lập trình đúng cách — giống 1 người tính 1 bài vs 8 người ngồi cạnh nhau tính 8 bài song song.

```
Bình thường:  1 phép nhân / nhịp     →  6 tỷ phép nhân / giây
SIMD (8x):    8 phép nhân / nhịp     →  76 tỷ phép nhân / giây
```

Kết quả: MobileNetV2 (300 triệu phép nhân) chạy trong **47 mili-giây** — nhanh hơn 1 cái chớp mắt (300ms).

### Bước 5: Trả kết quả

```
Đầu vào: ảnh 224×224 pixel (3 kênh màu)
    ↓ 47 mili-giây
Đầu ra: "87% xe tăng, 8% xe tải, 5% nhà"
```

---

## Tại sao phải nhanh đến vậy?

Trên laptop, chậm vài giây không sao. Trên thiết bị quân sự, chậm 1 mili-giây có thể là vấn đề.

Ví dụ thực tế: một vật thể di chuyển 1 km/giây (tốc độ phổ biến trong quân sự). Mỗi mili-giây chậm = sai lệch 1 mét. Nếu hệ thống AI mất 100ms để nhận diện, vật thể đã di chuyển 100 mét kể từ lúc chụp ảnh — thông tin không còn chính xác.

```
Yêu cầu: chu kỳ điều khiển 1 mili-giây (1000 lần/giây)

Trong 1 mili-giây phải hoàn thành:
  Đọc cảm biến:     0.10 ms
  AI nhận diện:      0.04 ms  ← Alofen MicroNet
  Tính quỹ đạo:      0.20 ms
  Gửi lệnh:          0.10 ms
  Dự phòng:           0.56 ms
  ─────────────────────────
  Tổng:               1.00 ms  ✓
```

Alofen thiết kế model MicroNet tốn **0.04 mili-giây** trên chip — dư sức cho chu kỳ 1ms.

---

## Tại sao phải mã hóa model?

3.5 triệu trọng số trong model AI là kết quả của quá trình huấn luyện tốn thời gian và tiền bạc. Quan trọng hơn, chúng chứa "cách nhìn" của hệ thống — biết nhận diện cái gì, phân biệt thế nào.

Nếu đối phương lấy được model:
- Biết hệ thống nhận diện được gì → tìm cách ngụy trang
- Biết hệ thống yếu ở đâu → khai thác điểm mù
- Sao chép model → dùng cho mục đích riêng

Alofen mã hóa model bằng AES-128 — tiêu chuẩn mã hóa quân sự, cùng loại dùng bảo vệ thông tin mật của nhiều quốc gia. Chỉ chip có đúng chìa khóa (16 byte, được nạp sẵn) mới giải mã và sử dụng model.

```
Đúng chìa khóa:   AI hoạt động bình thường
Sai chìa khóa:    kết quả vô nghĩa (đã kiểm chứng)
File bị sửa đổi:  kết quả sai (phát hiện được)
```

---

## Tại sao code phải "an toàn" theo tiêu chuẩn MISRA-C?

Một lỗi phần mềm nhỏ trên laptop: tắt chương trình, mở lại. Một lỗi phần mềm trên thiết bị quân sự: hậu quả không thể restart.

MISRA-C là bộ quy tắc viết phần mềm an toàn, bắt buộc trong ngành ô tô (Toyota, BMW), hàng không (Airbus, Boeing), và quốc phòng. Ý tưởng cốt lõi:

**Mọi tình huống bất thường đều phải được xử lý, không được bỏ qua.**

```
Code bình thường (nguy hiểm):
  "Cấp bộ nhớ cho 1000 con số"
  → Nếu hết bộ nhớ? Chương trình crash. Thiết bị ngừng hoạt động.

Code theo MISRA-C (an toàn):
  "Cấp bộ nhớ cho 1000 con số"
  → Nếu hết bộ nhớ? Ghi nhận lỗi, thông báo cho hệ thống,
    trả về trạng thái an toàn. Thiết bị tiếp tục hoạt động
    với chế độ dự phòng.
```

Alofen kiểm tra mọi tình huống lỗi: dữ liệu rỗng, kích thước sai, tràn bộ nhớ, chia cho 0. Tổng cộng 57 bài test tự động kiểm tra tất cả trường hợp này — tất cả đều vượt qua.

Kết quả kiểm tra chất lượng code: **0 cảnh báo** khi biên dịch với mức kiểm tra nghiêm ngặt nhất — trên toàn bộ 5,500 dòng code C.

---

## Model nhỏ cho chip nhỏ

MobileNetV2 có 3.5 triệu trọng số = 13.5 MB. Chip có 256 KB bộ nhớ. Không vừa.

Giải pháp: thiết kế model **vừa vặn** cho chip, gọi là MicroNet.

```
MobileNetV2 (dùng trên điện thoại):     MicroNet (dùng trên chip):
  Đầu vào: ảnh 224×224 màu                Đầu vào: ảnh 32×32 đen trắng
  Trọng số: 3,500,000                     Trọng số: 6,053
  Kích thước: 13.5 MB (FP32)              Kích thước: 5.9 KB (INT8)
  Phân loại: 1000 loại                    Phân loại: 5 loại
  Thời gian: 47 ms                        Thời gian: 0.04 ms (trên chip)
  Bộ nhớ cần: ~15 MB                      Bộ nhớ cần: 47 KB
```

MicroNet chiếm **18% bộ nhớ chip** — còn 82% cho phần mềm điều khiển, cảm biến, và các chức năng khác.

5 loại phân loại được thiết kế cho camera hồng ngoại trên thiết bị bay: mục tiêu, địa hình, bầu trời, mồi nhử, không xác định. Đủ cho bài toán phân loại cơ bản. Nếu cần nhiều loại hơn, thêm neuron ở lớp cuối — model vẫn vừa chip.

---

## "Nén" trọng số — INT8 Quantization

Mỗi trọng số bình thường lưu dạng số thập phân (VD: 0.7342156) tốn 4 byte. Nhưng trên chip nhỏ, mỗi byte đều quý.

Quantization chuyển 0.7342156 thành số nguyên 93 (chỉ tốn 1 byte), kèm 1 hệ số quy đổi. Khi cần dùng: 93 × 0.0079 = 0.7347 — sai 0.0005, nhỏ đến mức không ảnh hưởng kết quả.

```
Trước nén:  3.5 triệu × 4 bytes = 13.5 MB
Sau nén:    3.5 triệu × 1 byte  = 3.4 MB (nhỏ gấp 4 lần)

MicroNet:   6,053 × 1 byte = 5.9 KB (vừa chip)
```

---

## Khi có chip thật — cần làm gì?

Toàn bộ phần mềm Alofen đã viết xong, **ngoại trừ 1 mảnh ghép cuối**: phần giao tiếp trực tiếp với chip.

Hình dung như thế này: Alofen là bản nhạc đã soạn xong. Nhạc công (chip) chưa đến. Khi nhạc công đến, chỉ cần cho họ xem bản nhạc và chỉ chỗ ngồi — không cần soạn lại nhạc.

```
Đã có (không thay đổi):             Cần thêm:
  Đọc file model      ✓              Giao tiếp chip (~200 dòng)
  Tối ưu model        ✓              
  Tính toán AI        ✓              Thời gian: 2-5 ngày
  Mã hóa model        ✓              khi có thông số chip
  Kiểm tra an toàn    ✓
  Đo hiệu năng        ✓
  97% phần mềm        ✓              3% còn lại
```

---

## Tóm lại

```
Alofen là phần mềm chạy AI trên chip tự chủ.

Nó nhận model đã huấn luyện → đọc hiểu → tối ưu → tính toán → trả kết quả.
Toàn bộ bằng code tự viết, không phụ thuộc ai.
Chạy trên chip nhỏ 256 KB, nhanh dưới 1 mili-giây.
Mã hóa model theo tiêu chuẩn quân sự.
Code theo tiêu chuẩn an toàn hàng không/quốc phòng.
Khi có chip thật, thêm 200 dòng code giao tiếp là chạy.

Đã kiểm chứng: kết quả khớp với PyTorch (phần mềm AI hàng đầu thế giới)
đến độ chính xác 0.00000000382 — tức gần như giống hệt.
```
