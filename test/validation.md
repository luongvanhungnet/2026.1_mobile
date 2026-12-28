# Kiểm chứng và bàn giao

## GridFormer trên Colab NVIDIA T4

Đã đo sáu checkpoint PyTorch FP32 với 5 lượt làm nóng và 50 lượt tính giờ trên cùng một ô `rain_285`. Mỗi checkpoint còn có kết quả trên 15 ảnh bổ sung, gồm MAE, PSNR, tỷ lệ pixel thay đổi và số liệu ở cường độ 1× và 1,5×. Thời gian trên T4 không đại diện cho LiteRT trên Redmi.

| Checkpoint | Trung bình (ms/ô) | P95 (ms/ô) |
| --- | ---: | ---: |
| Outdoor-Rain | 418,85 | 425,22 |
| Multi-Weather | 431,29 | 438,78 |
| RainDrop | 449,92 | 457,05 |
| Haze4K | 470,94 | 479,45 |
| SOTS-Indoor | 470,31 | 473,24 |
| Snow100K | 470,27 | 479,43 |

- [Báo cáo đầy đủ và 50 số đo từng checkpoint](reports/gridrestore-t4-benchmark.json)
- [CSV theo ảnh và cường độ](reports/gridrestore-t4-per-image.csv)

## GridRestore 0.3.0 trên Redmi Note 9 Pro

Đo một lần mỗi chế độ với GridFormer Multi-Weather, CPU 4 luồng, cùng ảnh 530 × 297 px. Thời gian tính từ thao tác Khôi phục đến khi đọc được PNG hoàn chỉnh.

| Chế độ | Số ô | PNG | Thời gian |
| --- | ---: | --- | ---: |
| Độ phân giải gốc | 6 | 530 × 297 | 190,78 giây |
| Nhanh | 1 | 256 × 143 | 34,17 giây |

Phép đo riêng trên một ô, với 2, 4, 6 và 8 luồng, lần lượt là 31,69 / 31,27 / 31,10 / 31,29 giây. GPU delegate không nạp được mô hình trên Redmi. Các phép thử này chưa thay thế bộ benchmark 5 warm-up và 50 lần đo.

Trên ảnh mưa tổng hợp `rain_285`, mức tăng 1,5× đã được chạy trên Redmi. MAE so với ảnh sạch trong vùng vệt mưa giảm từ 22,65 (ảnh đầu vào) xuống 19,09 (mặc định) và 17,09 (1,5×), trên thang 0–255. Trên mẫu phụ `rain_724` chạy bằng LiteRT máy tính, tăng chênh lệch giảm MAE ở vùng vệt nhưng tăng MAE ngoài vùng vệt, nên mức tăng vẫn là tùy chọn.

- [Thời gian và kích thước ảnh](reports/restoration-speed-redmi.json)
- [So sánh cường độ và luồng CPU](reports/rain-strength-redmi.json)

Cập nhật kiểm chứng: **28/12/2026**. Đã hoàn thành chuyển các mô hình FP32 thật, kiểm chứng chức năng trên Android 11 giả lập (15 ảnh), **hoàn tất benchmark CPU/GPU 5+50 và đánh giá mAP 5 ảnh trên thiết bị thật Xiaomi Redmi Note 9 Pro (Android 12, API 31)** (xem [redmi-report.md](redmi-report.md)), và tải **15 cặp ảnh từ 5 tập test gốc bài báo** theo **Hướng A** tại [test/paper-samples/](paper-samples/README.md). Bộ test đo mAP là bộ bổ sung COCO `val2017` có nhãn gốc, được tách rõ khỏi tập test restoration gốc của bài báo.

| Hạng mục | Bằng chứng / trạng thái |
| --- | --- |
| Checkpoint / strict load / FP32 | Đạt, 5 biến thể GridFormer + 2 mô hình YOLO đóng gói trong APK; báo cáo hash và sai số trong [báo cáo chuyển đổi](../docs/conversion-results.md) |
| Ảnh test gốc bài báo (Hướng A) | Đạt, 15 cặp `(input, gt)` từ 5 tập test gốc (`RainDrop`, `Outdoor-Rain`, `SOTS-Indoor`, `Snow100K-S/L`) tại [test/paper-samples/](paper-samples/README.md) |
| JVM tests / lint | 18 test đạt; lint 0 lỗi (còn cảnh báo phiên bản/phụ thuộc) |
| Android YOLO và native observer | Đạt trên giả lập (256 node CPU) và Redmi thật (YOLO GPU+CPU 242/256 node, Conv2D GPU toàn phần 1/1 node) |
| Android toàn luồng mAP | Đạt trên giả lập (15 ảnh) và **Redmi Note 9 Pro thật (5 ảnh, +1.30% Det / +1.36% Seg)** — xem [results.md](results.md) |
| Ảnh nhỏ / cạnh lẻ | 31×19 và 257×259 qua inference thật, ghép đúng kích thước |
| Pixel Android so với host | 99,99944% kênh giống hệt; tối đa một mức màu 8-bit khác biệt |
| Giao diện | Đã xem screenshot bốn tab và video thao tác giả lập, không âm thanh (app không có audio) |
| Redmi 5 warm-up + 50 đo / GPU plan | **Đạt** cho GridFormer (CPU 30,79 s/ô; GPU không khả dụng), YOLO Detection (CPU 338,05 ms vs GPU+CPU 184,93 ms), Conv2D (CPU 0,288 ms vs GPU toàn phần 2,251 ms) — xem [redmi-report.md](redmi-report.md) |

Kết quả số và các ảnh đối chiếu ở [results.md](results.md) và [redmi-report.md](redmi-report.md). Bằng chứng gốc ở `dist/validation/ad463c39-eval-5` (Redmi) và `dist/validation/emulator-5580` (giả lập). Không trộn lẫn số liệu giả lập với số đo điện thoại thật.

## Kiểm tra tự động

Chạy tại gốc dự án:

```powershell
.\gradlew.bat :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

Giữ test XML/HTML, lint HTML và build log trong `dist/validation`. JVM test kiểm tra coverage ô, ghép identity, NMS/letterbox, mAP xếp hạng confidence toàn tập, matching một-một, sweep IoU, class macro, ảnh âm tính, không có nhãn và mask IoU. Không chứng minh ảnh thật phục hồi tốt hoặc GPU hoạt động.

## Các bước phải hoàn tất trên Android

1. Chuyển ba mô hình bằng tools, giữ `.validation.json`, môi trường pip và log; so sánh PyTorch/TFLite trên ảnh thật. Cài APK trên thiết bị, nhập mô hình và kiểm tra không có unsupported ops/non-finite output. Giữ model hash.
2. Khôi phục ảnh <256, đúng256, kích thước lẻ và lớn hơn256; xác nhận kích thước gốc, biên ảnh và đường nối. Chụp màn hình cả trước/sau, kiểm tra xoay ảnh EXIF và xuất PNG mở lại được.
3. Nhập ZIP thật có nhãn cho năm loại đã thống nhất, vài ảnh mỗi loại. Chạy hai tác vụ độc lập; giữ JSON toàn bộ/từng loại, ảnh khôi phục và nhãn. mAP có thể giảm; báo cáo đúng giá trị delta, không mặc định phải tăng.
4. Benchmark khi thiết bị ổn định: lưu model hash, hãng/model, ABI, phiên bản Android, cấu hình luồng (4), pin/thermal, ít tác vụ nền. Mỗi backend 5 warm-up +50 lần đo, giữ đủ50 mẫu và trung bình trên app. Đo tile inference khác với tổng thời gian phục hồi ảnh.
5. App đã có native observing delegate trước/sau GPU, đọc `TfLiteContext.GetExecutionPlan` và `TfLiteDelegateParams.nodes_to_replace`. Không thay graph/output. Chỉ phân loại khi số node gốc khớp GPU nodes +CPU nodes còn lại: GPU_FULL (CPU=0), GPU_MIXED (có cả hai), CPU_ONLY (không có GPU partition), hoặc UNVERIFIED nếu chưa khớp. Lỗi khởi tạo là UNAVAILABLE. Tắt XNNPACK cho GPU request để không nhầm delegate CPU với GPU. Native ABI/quan sát CPU đã qua test; phân bố GPU trên Redmi cần thực thi thật. Một model/thiết bị không nhất thiết có đủ cả ba loại GPU để tạo ba bảng thời gian.
6. Test GPU không hỗ trợ, sai model/task/dtype/shape, ZIP đường dẫn lỗi, nhãn thiếu, ảnh quá lớn và bộ test thay thế; giữ thông báo lỗi. Quay video thao tác ứng dụng trên thiết bị, ghi logcat và ghi nhận crash/ANR nếu có.

Các phép đo 5+50 trên Redmi Note 9 Pro (Android 12, API 31) đã hoàn tất và được tổng hợp tại [test/redmi-report.md](redmi-report.md) cùng các file JSON gốc trong `test/reports/`. Kết quả đánh giá mAP 5 ảnh trên Redmi nằm tại [test/reports/evaluation-5-ad463c39.json](reports/evaluation-5-ad463c39.json).

Nếu cần chạy lại benchmark hoặc đánh giá mAP 5 ảnh trên thiết bị khác, dùng các lệnh:

```powershell
python tools/run_android_benchmarks.py --serial <serial> --java-home "D:\program\android_studio\jbr"
python tools/run_android_eval_5.py --serial <serial>
```

Không chạy lệnh opt-in khi điện thoại đang dùng cho việc khác; cần giữ máy rảnh để số đo có ý nghĩa. Báo cáo có 50 mẫu, trung bình/std/min/max, hash input/model, thông tin pin/thermal/RAM và execution plan. Thu thêm logcat khi cần chẩn đoán driver.

## Gói nộp Teams

- ZIP mã nguồn có Gradle Wrapper, hướng dẫn build, scripts chuyển đổi, nguồn tải/hash mô hình và kết quả kiểm chứng.
- APK 0.2.0 kèm ba mô hình, model ZIP và test ZIP đã có SHA-256. Không cần chuyển đổi hoặc nhập model thủ công để demo.
- Ảnh test/nhãn theo từng loại, vài ảnh trước/sau, JSON mAP và benchmark, log GPU placement, screenshot/video.
- Text hướng dẫn sử dụng, thông tin nhóm, ID nhóm và ngày nộp. Tạo thư mục `BTL/<ID nhóm>` trên Teams; source/APK lớn nên dùng link tải theo yêu cầu môn học. Không tự upload/publish từ script.

Deadline là trước ngày thi cuối kỳ 7 ngày; cần điền ngày thi và ID nhóm. `tools/package.ps1` chỉ đóng gói cục bộ, xác minh hash model trong APK. Khi nộp cần giữ rõ sự phân biệt giữa 15 cặp ảnh test gốc bài báo ([test/paper-samples/](paper-samples/README.md)) dùng cho khôi phục và bộ test bổ sung COCO có nhãn gốc dùng cho mAP YOLO theo **Hướng A**.
