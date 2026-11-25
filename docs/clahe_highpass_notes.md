# CLAHE + Butterworth high-pass

## Cách dùng

Từ thư mục gốc repo, cài dependencies rồi chạy:

```powershell
python -m pip install -r requirements.txt
python -m src.preprocessing.clahe_highpass --limit 8
```

`--limit 0` xử lý toàn bộ cặp ảnh–mask. Có thể truyền `--images`, `--masks`,
`--output`, `--clip-limit`, `--cutoff` và `--order` để đổi đường dẫn/tham số.
Ảnh CLAHE, bản đồ high-pass và ảnh kết hợp nằm trong
`data/outputs/clahe_highpass/comparisons/`; `timings.csv` ghi thời gian cho
mỗi ảnh. Mask chỉ dùng để xác nhận dữ liệu đồng bộ, không tham gia lọc ảnh.

## Tham số và nhận xét

- CLAHE chạy trên kênh L* trong LAB, mặc định `clipLimit=2.0` và lưới 8×8.
  CLAHE tăng tương phản cục bộ nên có thể làm rõ vết nứt tối dưới bóng râm;
  nó cũng có thể kéo hạt đá và nhiễu nền lên rõ hơn.
- Butterworth high-pass mặc định dùng bán kính cắt 30 tần số-pixel và bậc 2.
  Tần số thấp (biến thiên chiếu sáng lớn) bị giảm, còn chi tiết/cạnh tần số cao
  được nhấn. `cutoff` nhỏ giữ nhiều thành phần cao tần hơn; bậc lớn làm vùng
  chuyển tiếp quanh ngưỡng gắt hơn. Kết quả được chuẩn hóa theo từng ảnh để
  dễ xem, không phải cường độ tuyệt đối để so sánh trực tiếp giữa ảnh.
- Ảnh kết hợp pha 75% ảnh CLAHE với 25% bản đồ high-pass để giữ ngữ cảnh đồng
  thời làm rõ chi tiết. High-pass nhạy với hạt nhiễu, mép vạch sơn và kết cấu
  nhựa; nên xem cùng ảnh gốc và tinh chỉnh cutoff theo kích thước ảnh.

## Đồng bộ và đo thời gian

Tập hiện có `455` ảnh trong `data/raw/images/Img` và `455` mask trong
`data/raw/masks/GT`; đối chiếu tên nền cho thấy `0` ảnh thiếu mask và `0` mask
thiếu ảnh. Thời gian được đo bằng `perf_counter` cho phần CLAHE + high-pass +
kết hợp của từng ảnh; không gồm đọc/ghi file. Chưa ghi số mili giây mẫu vì môi
trường chạy hiện tại chưa có OpenCV/NumPy và Python được cung cấp không có pip.
Sau khi cài dependencies, CSV sẽ ghi lại thời gian thực tế trên máy chạy.
