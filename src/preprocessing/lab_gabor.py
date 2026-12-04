from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import convolve
from skimage.filters import gabor_kernel

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image_bgr(image_input, resize_shape=None):
    """Đọc ảnh từ đường dẫn (str/Path) hoặc mảng numpy."""
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Không thể đọc ảnh: {image_input}")
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            img = cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        elif image_input.ndim == 3 and image_input.shape[2] == 3:
            img = image_input.copy()
        else:
            raise ValueError(f"Kích thước mảng ảnh không hợp lệ: {image_input.shape}")
    else:
        raise TypeError("image_input phải là đường dẫn (str/Path) hoặc numpy.ndarray")

    if resize_shape is not None:
        img = cv2.resize(img, resize_shape, interpolation=cv2.INTER_AREA)

    return img


def extract_lab_l_channel(img_bgr):
    """Chuyển ảnh BGR sang LAB và trả về kênh độ sáng L* chuẩn hóa [0.0, 1.0]."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_norm = lab[:, :, 0].astype(np.float32) / 255.0
    return l_norm


def process_lab_gabor(
    image_input,
    output_path=None,
    frequencies=(0.08, 0.14),
    angles=(0, 30, 60, 90, 120, 150),
    sigma=3.5,
    gamma=1.3,
    resize_shape=None,
    save_per_angle=False,
):
    """
    Chuyển ảnh sang không gian màu LAB, tách kênh độ sáng L* để giảm ảnh hưởng
    bóng râm/ánh sáng loang lổ, sau đó lọc Gabor đa hướng/đa tần số làm nổi vết nứt.

    Trả về:
        np.ndarray: Bản đồ đặc trưng kết cấu uint8 [0, 255].
    """
    img_bgr = load_image_bgr(image_input, resize_shape=resize_shape)
    l_norm = extract_lab_l_channel(img_bgr)

    response_max = np.zeros_like(l_norm, dtype=np.float32)
    angle_responses = {}

    for angle_deg in angles:
        theta = np.deg2rad(float(angle_deg))
        per_angle = np.zeros_like(l_norm, dtype=np.float32)

        for freq in frequencies:
            kernel = gabor_kernel(
                frequency=float(freq),
                theta=theta,
                sigma_x=float(sigma),
                sigma_y=float(sigma),
            )
            real_resp = convolve(l_norm, kernel.real.astype(np.float32), mode="reflect")
            imag_resp = convolve(l_norm, kernel.imag.astype(np.float32), mode="reflect")
            magnitude = np.hypot(real_resp, imag_resp)
            per_angle = np.maximum(per_angle, magnitude)

        angle_responses[angle_deg] = per_angle
        response_max = np.maximum(response_max, per_angle)

    feature_u8 = cv2.normalize(
        response_max, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
    ).astype(np.uint8)

    if gamma is not None and gamma > 0 and gamma != 1.0:
        feature_u8 = np.clip(
            np.power(feature_u8.astype(np.float32) / 255.0, float(gamma)) * 255.0,
            0,
            255,
        ).astype(np.uint8)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_file), feature_u8):
            raise OSError(f"Không thể lưu ảnh tại: {out_file}")

        if save_per_angle:
            angle_dir = out_file.parent / f"{out_file.stem}_angles"
            angle_dir.mkdir(parents=True, exist_ok=True)
            for angle_deg, amap in angle_responses.items():
                amap_u8 = cv2.normalize(
                    amap, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
                ).astype(np.uint8)
                cv2.imwrite(str(angle_dir / f"angle_{int(angle_deg):03d}.png"), amap_u8)

    return feature_u8


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    default_input = project_root / "data" / "raw" / "images" / "img"
    if not default_input.exists():
        default_input = project_root / "data" / "raw" / "images"

    default_output = project_root / "data" / "outputs" / "lab_gabor"
    default_output.mkdir(parents=True, exist_ok=True)

    print(f"Đang quét ảnh tại: {default_input}")
    if not default_input.exists():
        print("Lỗi: Thư mục ảnh đầu vào không tồn tại.")
    else:
        files = sorted(
            p for p in default_input.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        print(f"Tìm thấy {len(files)} ảnh.")
        ok = 0
        for f in files:
            rel = f.relative_to(default_input)
            dst = default_output / rel.with_name(f"{f.stem}_gabor.png")
            try:
                process_lab_gabor(f, output_path=dst)
                ok += 1
                print(f"[OK] {rel} -> {dst.relative_to(project_root)}")
            except Exception as exc:
                print(f"[ERR] {rel}: {exc}")
        print(f"Hoàn tất: {ok}/{len(files)} ảnh lưu tại {default_output}")