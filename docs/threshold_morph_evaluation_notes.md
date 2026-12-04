# Phân ngưỡng, Hình thái học và Đánh giá / Overlay

- `src/segmentation/threshold_morph.py`: Phân ngưỡng (`Otsu`, `Adaptive Thresholding`) + hậu xử lý hình thái học (`Opening`, `Closing`, lọc thành phần diện tích nhỏ).
- `src/evaluation/metrics_overlay.py`: Tính các chỉ số đánh giá (`Precision`, `Recall`, `IoU`, `Dice Score`, `MSE`, `PSNR`), vẽ ảnh `Overlay` / bảng đối chiếu `Panel` và xuất báo cáo `.csv`, `.json`.


### Cấu trúc output trong `data/outputs/`

- `data/outputs/masks/<method>/`: Mask nhị phân dự đoán (`0` / `255`, định dạng `.png`).
- `data/outputs/overlays/<method>/`: Ảnh phủ màu trên ảnh gốc:
  - Khi có Ground Truth: **Xanh lá = TP** (bắt đúng), **Đỏ = FP** (nhận nhầm nền/nhiễu), **Vàng = FN** (vết nứt bị bỏ sót).
  - Khi không có Ground Truth (`gt_mask=None`): Phủ màu đỏ lên vùng vết nứt dự đoán.
- `data/outputs/panels/<method>/`: Bảng đối chiếu trực quan 4 khung (`Original | Ground Truth | Prediction | Overlay`) kèm chỉ số từng ảnh.
- `data/outputs/evaluations/`: Bảng chỉ số từng ảnh (`<method>_metrics.csv`, `<method>_metrics.json`) và bảng tổng hợp so sánh các nhánh (`comparison_summary.csv`, `comparison_summary.json`).

## Bảng so sánh thực nghiệm (8 ảnh mẫu `0001`–`0008`, `512×512`)

| Phương pháp / Cấu hình | Precision | Recall | IoU | Dice Score | PSNR (dB) | Avg (ms/ảnh) |
|---|---:|---:|---:|---:|---:|---:|
| `otsu_raw_nomorph` | 0.0210 | 0.9019 | 0.0210 | 0.0411 | 1.98 | 5.21 |
| `otsu_clahe_morph` | 0.0235 | 0.9062 | 0.0234 | 0.0456 | 2.28 | 39.78 |
| `adaptive_raw_nomorph` | 0.0658 | 0.6522 | 0.0629 | 0.1170 | 8.10 | 4.92 |
| `adaptive_raw_morph` (`open=3, close=5, min_area=60`) | **0.1350** | 0.5545 | **0.1198** | **0.2130** | 12.19 | 7.73 |
| `adaptive_clahe_morph` (`C=12, open=3, close=5, min_area=60`) | 0.0578 | 0.7507 | 0.0563 | 0.1050 | 6.82 | 9.88 |
| `adaptive_clahe_large_morph` (`C=12, open=5, close=9, min_area=60`) | 0.0872 | 0.1895 | 0.0610 | 0.1143 | **14.00** | 10.54 |
| `highpass_otsu_morph` (`cutoff=30, open=3, close=5, min_area=60`) | 0.0477 | 0.6864 | 0.0463 | 0.0880 | 6.50 | 62.73 |

## Nhận xét và phân tích lỗi

1. **Otsu toàn cục vs Adaptive Thresholding:**
   - Trong tập ảnh mẫu, vết nứt chỉ chiếm khoảng `1%–2%` tổng số pixel (`~2.651–5.200` / `262.144` pixel) và mặt đường có bóng râm/vùng vá loang lổ.
   - `Otsu` chọn một ngưỡng toàn cục duy nhất nên gần như toàn bộ nền nhựa tối bị nhận nhầm thành vết nứt (**Precision ≈ 0.021–0.023**, rất nhiều vùng đỏ FP trên overlay dù Recall > 0.90).
   - `Adaptive Thresholding` (Gaussian, `block_size=31`) tính ngưỡng cục bộ quanh từng điểm ảnh nên bám tốt hơn dưới ánh sáng không đều, giúp IoU và Dice tăng hơn `3×–5×` so với Otsu.

2. **Tác động của tiền xử lý CLAHE và Butterworth High-pass:**
   - `CLAHE` kéo tương phản cục bộ giúp bắt được nhiều đoạn nứt mờ hơn (**Recall tăng từ `0.5545` lên `0.7507`**), nhưng đồng thời làm nổi hạt đá dăm trên nền nhựa nên nếu giữ `C=12` thì nhiễu nền tăng (Precision giảm còn `0.0578`). Khi tích hợp cùng nhánh khử nhiễu giữ biên (`edge_denoise.py`) hoặc tăng `C`, tỷ lệ FP này sẽ giảm mạnh.
   - `Butterworth high-pass + Otsu` làm nổi rõ các cạnh tần số cao, cải thiện Precision gấp đôi so với Otsu trên ảnh gốc (`0.0477` vs `0.0210`), nhưng thời gian chạy cao hơn (`~62.73 ms/ảnh` do biến đổi FFT 2D) và vẫn nhạy với kết cấu hạt đá.

3. **Hiệu quả của Opening, Closing và lọc diện tích nhỏ:**
   - So sánh `adaptive_raw_nomorph` với `adaptive_raw_morph` (`open_ksize=3`, `close_ksize=5`, `min_area=60`):
     - **Precision tăng hơn gấp đôi (`0.0658` → `0.1350`)**, **IoU tăng gần gấp đôi (`0.0629` → `0.1198`)**, **Dice tăng từ `0.1170` lên `0.2130`**, và **PSNR tăng từ `8.10 dB` lên `12.19 dB`**.
     - Phép **Opening (`3×3`) + lọc vùng liên thông `< 60` pixel** loại bỏ phần lớn các đốm nhiễu đá dăm li ti, còn **Closing (`5×5`)** giúp nối các đoạn nứt bị đứt quãng dọc thân vết nứt.
   - **Rủi ro khi chọn kernel quá lớn** (quan sát rõ ở `adaptive_clahe_large_morph` với `open_ksize=5, close_ksize=9`):
     - Do vết nứt mặt đường mảnh (thường chỉ `1–3` pixel ở ảnh `512×512`), phép **Opening `5×5` xóa mất phần lớn các nét nứt siêu mảnh**, làm **Recall tụt mạnh từ `0.7507` xuống còn `0.1895`** (trên ảnh Overlay xuất hiện rất nhiều đường vàng FN).
     - Các đoạn nứt lớn còn sót lại sau Opening lại bị **Closing `9×9` làm phình dày nét**, gây lệch biên so với Ground Truth mảnh.
     - Ngoài ra, lưu ý rằng **PSNR cao hơn (`14.00 dB`) không đồng nghĩa phân đoạn tốt hơn** trên bài toán mất cân bằng lớp mạnh (~98–99% là pixel nền): một mask dự đoán ít pixel hơn sẽ giảm số pixel sai tuyệt đối trên nền nhưng có thể bỏ sót gần hết vết nứt (Recall rất thấp). Do đó cần ưu tiên đánh giá bằng **IoU, Dice Score, Precision và Recall** kết hợp quan sát **ảnh Overlay**.
