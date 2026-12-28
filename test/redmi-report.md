# Báo cáo kiểm thử GridRestore trên Redmi Note 9 Pro

**Ngày đo** 28/12/2026, múi giờ UTC+7  
**Thiết bị** Xiaomi Redmi Note 9 Pro, Android 12 (API 31)  
**Runtime** Android LiteRT 1.4.2. CPU thử với 4 luồng và XNNPACK. GPU delegate chạy với tùy chọn giảm độ chính xác tắt.

## 1. Mục tiêu và phương pháp

Phép thử xác minh ba tình huống suy luận trên thiết bị Android thật: GPU toàn phần, GPU kết hợp CPU và GPU không khả dụng cho một mô hình. Ba mô hình được dùng để quan sát các tình huống này. GridFormer được đo trên bản 0.3.0; kết quả được giữ lại khi cập nhật app lên 0.3.1 để đo YOLO và Conv2D.

Mỗi cấu hình nạp và chạy được thực hiện **5 lượt làm nóng**, sau đó chạy **50 lượt tính giờ**. Bảng kết quả dùng trung bình cộng, min, max và độ lệch chuẩn của 50 lượt đo. Thời gian gồm gọi trình thông dịch và nhận đầu ra, loại trừ nạp mô hình, giải mã ảnh, chuẩn bị tensor, ghép ô, hậu xử lý YOLO và ghi ảnh. CPU và GPU được cấp cùng một đầu vào cho từng mô hình.

| Mô hình | Đầu vào | Vai trò |
| --- | --- | --- |
| GridFormer Multi-Weather | Ô RGB FP32 ở giữa ảnh 530 × 297, kích thước 256 × 256 | Đo khôi phục bằng CPU và kiểm tra khả năng nạp GPU delegate |
| YOLO Detection | Tensor FP32 1 × 640 × 640 × 3, dãy giá trị cố định trong [0,1] | Đo ca thực thi kết hợp GPU và CPU |
| Conv2D đối chứng | Tensor FP32 1 × 64 × 64 × 4, dãy giá trị cố định trong [0,1] | Xác nhận một đồ thị nhỏ có thể chạy toàn bộ trên GPU |

App đọc kế hoạch thực thi LiteRT trước và sau khi áp dụng GPU delegate. Số **toán tử gốc** chuyển sang GPU cộng với số toán tử còn ở CPU phải khớp tổng số toán tử gốc để xác nhận phân bổ.

## 2. Kết quả benchmark

Đơn vị trong bảng là **ms/lượt suy luận**.

| Mô hình | Cấu hình thực tế | Làm nóng / đo | Trung bình | Min | Max | Độ lệch chuẩn |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GridFormer | CPU | 5 / 50 | 30.792,48 | 30.286,79 | 33.763,89 | 588,44 |
| GridFormer | GPU delegate không khả dụng | 0 / 0 | — | — | — | — |
| YOLO Detection | CPU | 5 / 50 | 338,05 | 337,21 | 341,05 | 0,64 |
| YOLO Detection | GPU + CPU | 5 / 50 | 184,93 | 175,28 | 189,30 | 2,67 |
| Conv2D đối chứng | CPU | 5 / 50 | 0,288 | 0,268 | 0,368 | 0,016 |
| Conv2D đối chứng | GPU toàn phần | 5 / 50 | 2,251 | 1,291 | 3,847 | 0,459 |

**GridFormer · CPU.** Một ô mất trung bình **30,79 giây**. GPU delegate thất bại khi áp dụng vào mô hình. Nhật ký nêu `GATHER_ND` chưa được hỗ trợ, `ABS` yêu cầu phiên bản toán tử 5 trong khi delegate hỗ trợ tối đa phiên bản 2, và một số toán tử có kiểu hoặc shape tensor không tương thích. Nhiệt độ pin tăng từ **30,9°C lên 37,4°C**, trạng thái nhiệt Android được ghi là **0** ở cả hai đầu phép đo. [JSON và số đo thô GridFormer](reports/benchmark-gridformer-redmi.json)

**YOLO Detection · GPU + CPU.** Delegate đưa **242/256 toán tử gốc sang GPU**, còn **14 toán tử chạy CPU**. Trên cùng mô hình và đầu vào, cấu hình kết hợp giảm trung bình **153,12 ms/lượt** so với CPU, tương đương **45,3%** hoặc hệ số tăng tốc khoảng **1,83×**. [JSON và số đo thô YOLO](reports/benchmark-yolo-detect-redmi.json)

**Conv2D · GPU toàn phần.** Cả **1/1 toán tử gốc** được giao cho GPU và **0 toán tử** còn lại trên CPU. GPU mất **2,251 ms/lượt**, khoảng **7,81 lần thời gian CPU** đối với đồ thị nhỏ này. Phép đo chỉ xác nhận khả năng chạy GPU toàn phần và thời gian tổng. Chi phí giao việc cho GPU và nhận đầu ra chưa được tách để đo riêng. [JSON và số đo thô Conv2D](reports/benchmark-gpu-conv-redmi.json)

## 3. Phép thử ảnh và ý nghĩa với bộ 165 ảnh

Phép thử trước đó dùng cùng một ảnh 530 × 297 trên Redmi, với GridFormer Multi-Weather chạy CPU:

| Chế độ | Kích thước PNG đầu ra | Số ô | Thời gian từ thao tác đến PNG hoàn chỉnh |
| --- | --- | ---: | ---: |
| Độ phân giải gốc | 530 × 297 | 6 | 190,78 giây |
| Nhanh | 256 × 143 | 1 | 34,17 giây |

Chế độ Nhanh giảm thời gian tổng khoảng **5,58×** trên ảnh này nhờ giảm số ô. Một phép thử riêng với Outdoor-Rain mất **32,71 giây cho một ô trên CPU**, chưa tính nạp mô hình. Hai phép thử này là số đo chạy thử ảnh, tách khỏi benchmark 50 lượt. [Thời gian chế độ Nhanh](reports/restoration-speed-redmi.json) · [Phép thử Outdoor-Rain](reports/outdoor-rain-redmi.json)

[Bộ 165 ảnh](datasets/GridRestore-test-165.zip) đã được kiểm tra kích thước. Mỗi ảnh có cạnh dài tối đa 256 px và cần đúng **một ô GridFormer**. Ngoại suy từ trung bình ở mục 2, bước khôi phục 165 ô mất khoảng **1 giờ 25 phút**, trước khi cộng YOLO Detection và Segmentation trước/sau, xử lý nhãn và ghi kết quả. Chưa chạy trọn bộ 165 ảnh trên Redmi, nên chưa có thời gian toàn lô hoặc mAP của bộ này.

## 4. Đánh giá mAP 5 ảnh trên Redmi (Detection & Segmentation độc lập)

Chạy lúc 22:38:59 ngày 28/12/2026 (UTC+7) bằng [tools/run_android_eval_5.py](../tools/run_android_eval_5.py) trên bộ [GridRestore-test-5.zip](datasets/GridRestore-test-5.zip) (cảnh COCO `val2017` số `724`, kích thước 192×256 px, 4 đối tượng instance gốc × 5 loại thời tiết). Toàn bộ pipeline khôi phục GridFormer Multi-Weather (CPU) + YOLO Detection + YOLO Segmentation + tính mAP hoàn thành trong **285,09 giây** (~4 phút 45 giây).

| Loại | Detection mAP50:95 trước → sau | Δ điểm % | Segmentation mAP50:95 trước → sau | Δ điểm % |
| --- | ---: | ---: | ---: | ---: |
| `rain` | 23.50% → 23.50% | +0.00 | 21.83% → 25.17% | +3.33 |
| `haze` | 31.20% → 41.72% | +10.52 | 25.17% → 36.83% | +11.67 |
| `rain_haze` | 23.50% → 23.50% | +0.00 | 22.39% → 22.39% | +0.00 |
| `snow` | 37.87% → 40.07% | +2.20 | 33.50% → 33.50% | +0.00 |
| `multi_weather` | 25.15% → 31.83% | +6.68 | 23.50% → 25.72% | +2.22 |
| **ALL** | **26.18% → 27.48%** | **+1.30** | **23.44% → 24.80%** | **+1.36** |

Cả hai tác vụ độc lập đều ghi nhận cải thiện trên tổng tập (`+1.30` điểm % ở Detection và `+1.36` điểm % ở Segmentation), nổi bật nhất ở `haze` (`+10.52` / `+11.67` điểm %) và `multi_weather` (`+6.68` / `+2.22` điểm %). [JSON mAP 5 ảnh Redmi](reports/evaluation-5-ad463c39.json)

## 5. Kết luận và giới hạn

- Redmi đã thể hiện cả ba tình huống với **ba đồ thị khác nhau**. GPU toàn phần được xác nhận cho Conv2D, GPU + CPU cho YOLO Detection và GPU không khả dụng cho GridFormer Multi-Weather.
- Có thể so sánh CPU với GPU **trên cùng một mô hình**. Kết quả Conv2D và YOLO không đưa ra thời gian GPU của GridFormer.
- App 0.3.1 lưu báo cáo riêng cho từng mô hình để hiển thị trong tab **Hiệu năng**. Tác vụ xuất ảnh của lượt benchmark GridFormer bị dừng theo yêu cầu, nên lượt này chỉ có ảnh đầu vào, chưa có ảnh sau khôi phục để ghép cặp.

