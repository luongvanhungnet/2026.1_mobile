# Kiểm thử GridRestore

## Bộ ảnh để nhập vào app

| Bộ test | Số ảnh | Mục đích |
| --- | ---: | --- |
| [GridRestore-test-15.zip](datasets/GridRestore-test-15.zip) | 15 | Bộ mẫu đi kèm app để kiểm tra nhanh quy trình |
| [GridRestore-test-165.zip](datasets/GridRestore-test-165.zip) | 165 | Đánh giá theo lô, mỗi ảnh có cạnh dài tối đa 256 px |

Bộ 165 ảnh gồm **33 cảnh COCO val2017 × 5 kiểu thời tiết tổng hợp**. ZIP có cả ảnh thời tiết, 33 ảnh sạch tham chiếu và nhãn Detection/Segmentation. Mỗi ảnh thời tiết liên kết với ảnh sạch qua trường `cleanFile`. Trong GridRestore, vào **Đánh giá → Nhập bộ test ZIP** rồi chọn tệp. Xem [định dạng bộ test](dataset.md).

## Báo cáo

- [Kiểm thử thiết bị và quy trình benchmark](validation.md)
- [Kết quả mAP và ảnh so sánh trên giả lập](results.md)
- [Benchmark T4 cho 6 checkpoint, 5 lượt làm nóng và 50 lượt đo](reports/gridrestore-t4-benchmark.json) · [CSV theo từng ảnh](reports/gridrestore-t4-per-image.csv)
- [Thời gian chế độ Nhanh và độ phân giải gốc trên Redmi](reports/restoration-speed-redmi.json) · [Thử Outdoor-Rain trên Redmi](reports/outdoor-rain-redmi.json)
- [So sánh mức thay đổi pixel](reports/pixel-changes.json) · [Kiểm tra mức tăng cường 1,5× trên Redmi](reports/rain-strength-redmi.json)

Các kết quả hiện có thuộc các phép thử được mô tả trong từng báo cáo. Chưa có kết quả chạy toàn bộ bộ 165 ảnh trên Redmi. Ảnh chụp, video và log sinh khi chạy nằm trong `dist/validation/`.

## Mã kiểm thử

- [Unit test JVM](../app/src/test/)
- [Kiểm thử trên Android](../app/src/androidTest/)
- [Script tạo bộ ảnh test](../tools/prepare_test_data.py)

