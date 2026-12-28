# Ảnh mẫu từ 5 tập test gốc của bài báo GridFormer

Thư mục này chứa **15 cặp ảnh `(input, gt)`** (3 cặp × 5 nhóm suy thoái thời tiết) được trích trực tiếp từ các tập test gốc trong các file cấu hình chính thức của bài báo **GridFormer** (`TaoWangzj/GridFormer`, commit `d0ec11c2bf3bb0f09e00059006523c4c44c535a0`).

- **Mục đích (Hướng A):** Dùng cho tab **Khôi phục** trên app Android GridRestore để kiểm chứng trực quan trước/sau trên ảnh test thật của bài báo (và đối chiếu với `gt` gốc khi cần).
- **Phân biệt với bộ đo mAP:** Các ảnh này chỉ có cặp `(input, gt)` phục vụ đánh giá khôi phục ảnh (PSNR/SSIM), **không có nhãn bounding box / polygon COCO**. Để đánh giá mAP của YOLO Detection và Segmentation, dùng bộ bổ sung COCO `val2017` có nhãn gốc tại [test/datasets/GridRestore-test-15.zip](../datasets/GridRestore-test-15.zip) hoặc [GridRestore-test-165.zip](../datasets/GridRestore-test-165.zip).

## Danh sách 15 cặp ảnh mẫu

| Nhóm | Mô hình trong app | Tập test gốc | Mẫu (`input` / `gt`) | Kích thước |
| --- | --- | --- | --- | --- |
| `raindrop` | `RainDrop` | `RainDrop (test_a)` | `raindrop_01_19.png`, `raindrop_02_29.png`, `raindrop_03_39.png` | 720×480 |
| `outdoor_rain` | `Outdoor-Rain` | `Outdoor-Rain (test1)` | `outdoor_rain_01_im_0311_s100_a04.png`, `outdoor_rain_02_im_0321_s100_a04.png`, `outdoor_rain_03_im_0331_s100_a04.png` | 720×480 |
| `sots_indoor` | `SOTS-Indoor` | `RESIDE SOTS-Indoor` | `sots_indoor_01_1412_10.png`, `sots_indoor_02_1424_10.png`, `sots_indoor_03_1436_10.png` | 620×460 |
| `snow100k` | `Snow100K` | `Snow100K-S` | `snow100k_s_01_parking_lot_00003.jpg`, `snow100k_s_02_snow_vehicle_00007.jpg`, `snow100k_s_03_winter_japan_00001.jpg` | 640×425, 640×273, 640×480 |
| `multi_weather` | `Multi-Weather` | `RainDrop (test_a)`, `Outdoor-Rain (test1)`, `Snow100K-L` | `mw_raindrop_49.png`, `mw_outdoor_rain_im_0341_s100_a04.png`, `mw_snow100k_l_snow_intersection_00009.jpg` | 720×480, 720×480, 640×480 |

## Tái lập và kiểm tra toàn vẹn

- Toàn bộ đường dẫn gốc trong archive, kích thước ảnh (`sizeMatches=true` cho cả 15/15 cặp) và mã băm SHA-256 được lưu trong [manifest.json](manifest.json).
- Script tải tái lập qua HTTP Range (không cần tải toàn bộ archive nhiều GB): [tools/fetch_paper_samples.py](../../tools/fetch_paper_samples.py).

```powershell
python tools/fetch_paper_samples.py
```

## Cách thử trên app Android

1. Chép các ảnh trong `test/paper-samples/<nhóm>/input/` vào điện thoại (ví dụ `adb push test/paper-samples /sdcard/Pictures/GridFormer-PaperSamples`).
2. Mở app **GridRestore** → tab **Khôi phục** → chọn ảnh và chọn đúng biến thể GridFormer tương ứng trong bảng trên.
3. Kéo thanh so sánh trước/sau và lưu PNG kết quả để đối chiếu với ảnh trong thư mục `gt/`.
