# Kiểm thử GridRestore

## Bộ ảnh để nhập vào app

| Bộ test | Số ảnh | Mục đích |
| --- | ---: | --- |
| [paper-samples/](paper-samples/README.md) | 15 cặp `(input, gt)` | Ảnh thật từ 5 tập test gốc của bài báo GridFormer dùng cho tab **Khôi phục** (Hướng A) |
| [GridRestore-test-5.zip](datasets/GridRestore-test-5.zip) | 5 | Đánh giá nhanh mAP trên thiết bị thật (1 cảnh COCO `724` × 5 kiểu thời tiết, 4 nhãn/ảnh) |
| [GridRestore-test-15.zip](datasets/GridRestore-test-15.zip) | 15 | Bộ mẫu đi kèm app (3 cảnh COCO × 5 kiểu thời tiết) |
| [GridRestore-test-165.zip](datasets/GridRestore-test-165.zip) | 165 | Đánh giá theo lô (33 cảnh COCO × 5 kiểu thời tiết), mỗi ảnh có cạnh dài tối đa 256 px |

Bộ 165 ảnh gồm **33 cảnh COCO val2017 × 5 kiểu thời tiết tổng hợp**. ZIP có cả ảnh thời tiết, 33 ảnh sạch tham chiếu và nhãn Detection/Segmentation. Mỗi ảnh thời tiết liên kết với ảnh sạch qua trường `cleanFile`. Trong GridRestore, vào **Đánh giá → Nhập bộ test ZIP** rồi chọn tệp. Xem [định dạng bộ test](dataset.md).

## Báo cáo

- [Báo cáo kết quả chạy trên Redmi Note 9 Pro](redmi-report.md) · [JSON mAP 5 ảnh trên Redmi](reports/evaluation-5-ad463c39.json)
- [Kiểm thử thiết bị và quy trình benchmark](validation.md)
- [Kết quả mAP trên Redmi (5 ảnh) và giả lập (15 ảnh)](results.md)
- [Benchmark T4 cho 6 checkpoint, 5 lượt làm nóng và 50 lượt đo](reports/gridrestore-t4-benchmark.json) · [CSV theo từng ảnh](reports/gridrestore-t4-per-image.csv)
- [Thời gian chế độ Nhanh và độ phân giải gốc trên Redmi](reports/restoration-speed-redmi.json) · [Thử Outdoor-Rain trên Redmi](reports/outdoor-rain-redmi.json)
- [So sánh mức thay đổi pixel](reports/pixel-changes.json) · [Kiểm tra mức tăng cường 1,5× trên Redmi](reports/rain-strength-redmi.json)

Các kết quả hiện có thuộc các phép thử được mô tả trong từng báo cáo. Chưa có kết quả chạy toàn bộ bộ 165 ảnh trên Redmi. Ảnh chụp, video và log sinh khi chạy nằm trong `dist/validation/`.

## Mã kiểm thử

- [Unit test JVM](../app/src/test/)
- [Kiểm thử trên Android](../app/src/androidTest/)
- [Script tạo bộ ảnh test COCO](../tools/prepare_test_data.py)
- [Script tải 15 cặp ảnh mẫu từ 5 tập test gốc bài báo](../tools/fetch_paper_samples.py)
- [Script chạy đánh giá mAP 5 ảnh trên Android qua ADB](../tools/run_android_eval_5.py)


## Chạy benchmark Android tự động

Cần ADB trên PATH, một thiết bị đã bật gỡ lỗi USB, JDK Android và Pillow cho Python. Chạy từ thư mục gốc dự án:

```powershell
python tools/run_android_benchmarks.py --serial ad463c39 --java-home "D:\program\android_studio\jbr"
```

Script build và cài APK, chạy CPU và thử GPU với **Conv2D đối chứng, YOLO Detection và GridFormer Multi-Weather**, kiểm tra mỗi ca đo có đủ 5 lượt làm nóng và 50 mẫu, rồi lưu JSON vào `test/reports/`. Ảnh trước–sau của đúng ô GridFormer đã đo và ảnh chụp kết quả trên app nằm trong `dist/validation/device/android-benchmark/`. Thiết bị cần mở khóa để chụp màn hình trong app.

Dùng `--skip-build` nếu hai APK đã build. Dùng `--reuse-gridformer` nếu muốn giữ một kết quả 5+50 hợp lệ đã có trên điện thoại. Kèm `--wait-gridformer` khi một lượt GridFormer đang chạy qua Android instrumentation, để script đợi lượt đó hoàn tất trước khi cài APK mới. Trên máy khác, nếu phân bổ GPU thực tế khác với ba ca đối chứng của Redmi, script vẫn lưu báo cáo và báo rõ tình huống không quan sát được.

