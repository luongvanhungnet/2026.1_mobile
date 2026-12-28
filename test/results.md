# Kết quả chạy Android

## 1. Thiết bị thật — Xiaomi Redmi Note 9 Pro (28/12/2026, 5 ảnh)

Đo lúc 22:38:59 (UTC+7, `2026-12-28T15:38:59Z`) trên **Xiaomi Redmi Note 9 Pro**, Android 12 (API 31, `arm64-v8a`), LiteRT 1.4.2; `isEmulator=false`, backend `CPU`. Toàn bộ pipeline (khôi phục GridFormer Multi-Weather, YOLO Detection độc lập, YOLO Segmentation độc lập và tính mAP) chạy trực tiếp trên điện thoại trong **285,09 giây** (~4 phút 45 giây).

Bộ dữ liệu: [GridRestore-test-5.zip](datasets/GridRestore-test-5.zip) — cảnh COCO `val2017` số `724` (192×256 px, 4 nhãn instance gốc thuộc 3 lớp COCO) áp dụng 5 dạng suy thoái thời tiết với seed cố định `2026`. Đây là bộ bổ sung theo **Hướng A** để đo mAP có ground truth chuẩn (tách biệt với 15 cặp ảnh test gốc bài báo ở [test/paper-samples/](paper-samples/README.md) dùng cho tab Khôi phục).

| Loại | Detection mAP50:95 trước → sau | Δ điểm % | Segmentation mAP50:95 trước → sau | Δ điểm % |
| --- | ---: | ---: | ---: | ---: |
| Mưa (`rain`) | 23.50% → 23.50% | +0.00 | 21.83% → 25.17% | +3.33 |
| Sương (`haze`) | 31.20% → 41.72% | +10.52 | 25.17% → 36.83% | +11.67 |
| Mưa + sương (`rain_haze`) | 23.50% → 23.50% | +0.00 | 22.39% → 22.39% | +0.00 |
| Tuyết (`snow`) | 37.87% → 40.07% | +2.20 | 33.50% → 33.50% | +0.00 |
| Đa thời tiết (`multi_weather`) | 25.15% → 31.83% | +6.68 | 23.50% → 25.72% | +2.22 |
| **Toàn bộ (`ALL`)** | **26.18% → 27.48%** | **+1.30** | **23.44% → 24.80%** | **+1.36** |

- Bằng chứng thiết bị thật: [JSON mAP 5 ảnh Redmi](reports/evaluation-5-ad463c39.json) · [Thư mục bằng chứng & ảnh khôi phục](../dist/validation/ad463c39-eval-5/) · Script chạy tái lập: [tools/run_android_eval_5.py](../tools/run_android_eval_5.py).

---

## 2. Giả lập Android 11 (`emulator-5580`) — 30/10/2026 (15 ảnh)

Đo lúc 16:43:58 (Asia/Bangkok) trên **Android 11 AOSP x86_64 giả lập**, LiteRT 1.4.2; `isEmulator=true`. Khôi phục, YOLO Detection, YOLO Segmentation và tính AP đều chạy trong app Android. **Đây là số liệu giả lập, tách riêng khỏi số đo Redmi ở mục 1.**

Bộ bổ sung: ba cảnh COCO val2017 có nhãn instance gốc, mỗi cảnh tạo năm suy thoái thời tiết bằng seed cố định → 15 ảnh, ba ảnh/loại. Đây không phải test split restoration gốc của GridFormer và không đủ để kết luận khả năng tổng quát hóa. Không dùng dự đoán làm nhãn.

| Loại | Detection mAP50:95 trước → sau | Δ điểm % | Segmentation mAP50:95 trước → sau | Δ điểm % |
| --- | ---: | ---: | ---: | ---: |
| Mưa | 30.13% → 31.22% | +1.09 | 30.40% → 32.07% | +1.67 |
| Sương | 39.39% → 45.09% | +5.70 | 35.20% → 41.86% | +6.66 |
| Mưa + sương | 24.54% → 27.90% | +3.37 | 13.53% → 24.82% | +11.30 |
| Tuyết | 34.77% → 37.81% | +3.03 | 35.37% → 35.65% | +0.28 |
| Đa thời tiết | 19.24% → 20.36% | +1.12 | 11.75% → 16.19% | +4.44 |
| Toàn bộ | 29.14% → 29.49% | +0.35 | 23.91% → 27.51% | +3.59 |

`ALL` được tính lại từ ranking confidence toàn tập theo từng class, không lấy trung bình các hàng. AP dùng 101 điểm recall, IoU 0,50:0,05:0,95, class macro; không có crowd/ignore/area ranges. JSON gốc có cả mAP50, số nhãn, số prediction và AP từng class.

## Bằng chứng

- [JSON mAP Android](../dist/validation/emulator-5580/evaluation.json)
- [Kiểm tra runtime và kích thước ảnh](../dist/validation/emulator-5580/device-validation.json)
- [Ảnh 31×19 và 257×259](../dist/validation/emulator-5580/edge-size-validation.json)
- [Đối chiếu pixel Android/host](../dist/validation/emulator-5580/host-android-comparison.json)
- [Execution plan native, CPU output không đổi](../dist/validation/emulator-5580/native-probe-validation.json)
- [YOLO và trường hợp GPU giả lập không khả dụng](../dist/validation/emulator-5580/yolo-device-validation.json)
- [Giao diện so sánh](../dist/validation/emulator-5580/11-comparison-slider.png)
- [Giao diện mAP](../dist/validation/emulator-5580/13-evaluation-results.png)
- [Ba model trong app](../dist/validation/emulator-5580/15-models-bundled.png)
- [Video thao tác app, không âm thanh](../dist/validation/emulator-5580/walkthrough.mp4)

GPU giả lập khởi tạo thất bại ở OpenCL/EGL; lỗi được lưu, không coi các node dự kiến hỗ trợ là bằng chứng GPU đã chạy. Native observer đã đọc đúng 256 node YOLO trước/sau và không đổi đầu ra CPU. Các phép đo CPU/GPU 5+50 và đánh giá mAP 5 ảnh trên thiết bị thật Redmi Note 9 Pro được ghi riêng tại [mục 1](#1-thiết-bị-thật--xiaomi-redmi-note-9-pro-28122026-5-ảnh) và [báo cáo Redmi](redmi-report.md).

## Ảnh đối chiếu

Cột: ảnh suy thoái → ảnh khôi phục thực sự lấy từ app Android → ảnh clean gốc để đối chiếu bằng mắt. Các ảnh clean không dùng làm nhãn giả.

![COCO 285: degraded, Android restored, clean](../dist/validation/emulator-5580/comparison-285.png)

![COCO 724: degraded, Android restored, clean](../dist/validation/emulator-5580/comparison-724.png)

![COCO 776: degraded, Android restored, clean](../dist/validation/emulator-5580/comparison-776.png)
