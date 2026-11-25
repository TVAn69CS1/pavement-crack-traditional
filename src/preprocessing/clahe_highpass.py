from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def clahe_enhance(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    _validate_image(image)
    if clip_limit <= 0 or min(tile_grid_size) <= 0:
        raise ValueError("clip_limit and tile_grid_size values must be positive")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    enhanced_l = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def butterworth_highpass(
    image: np.ndarray,
    cutoff: float = 30.0,
    order: int = 2,
) -> np.ndarray:
    _validate_image(image)
    if cutoff <= 0 or order <= 0:
        raise ValueError("cutoff and order must be positive")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)
    height, width = gray.shape
    y, x = np.ogrid[:height, :width]
    distance = np.sqrt((x - width / 2.0) ** 2 + (y - height / 2.0) ** 2)
    # Butterworth low-pass complement; a small epsilon keeps the center finite.
    lowpass = 1.0 / (1.0 + (distance / float(cutoff)) ** (2 * int(order)))
    highpass = 1.0 - lowpass
    spectrum = np.fft.fftshift(np.fft.fft2(gray_f))
    response = np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * highpass)))
    peak = float(response.max())
    if peak <= 1e-8:
        return np.zeros(gray.shape, dtype=np.uint8)
    return np.clip(response * (255.0 / peak), 0, 255).astype(np.uint8)


def clahe_then_highpass(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    cutoff: float = 30.0,
    order: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clahe_image = clahe_enhance(image, clip_limit, tile_grid_size)
    highpass_image = butterworth_highpass(clahe_image, cutoff, order)
    # The high-pass emphasizes edges; blend it gently with enhanced luminance
    # to retain recognizable pavement context for downstream visual inspection.
    combined = cv2.addWeighted(
        clahe_image, 0.75, cv2.cvtColor(highpass_image, cv2.COLOR_GRAY2BGR), 0.25, 0
    )
    return clahe_image, highpass_image, combined


def find_unpaired_files(
    image_dir: str | Path,
    mask_dir: str | Path,
    image_extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"),
    mask_extensions: Sequence[str] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"),
) -> tuple[list[Path], list[Path]]:
    image_root, mask_root = Path(image_dir), Path(mask_dir)
    images = [p for p in image_root.iterdir() if p.is_file() and p.suffix.lower() in image_extensions] if image_root.is_dir() else []
    masks = [p for p in mask_root.iterdir() if p.is_file() and p.suffix.lower() in mask_extensions] if mask_root.is_dir() else []
    image_stems = {p.stem for p in images}
    mask_stems = {p.stem for p in masks}
    return sorted((p for p in images if p.stem not in mask_stems)), sorted(
        (p for p in masks if p.stem not in image_stems)
    )


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("image must be grayscale or a 3-channel BGR image")


def process_dataset(
    image_dir: str | Path,
    mask_dir: str | Path,
    output_dir: str | Path,
    limit: int | None = 8,
    clip_limit: float = 2.0,
    cutoff: float = 30.0,
    order: int = 2,
) -> Path:
    image_root, mask_root, output_root = Path(image_dir), Path(mask_dir), Path(output_dir)
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_root}")
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    comparisons = output_root / "comparisons"
    comparisons.mkdir(exist_ok=True)

    images = sorted(p for p in image_root.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    missing_images, missing_masks = find_unpaired_files(image_root, mask_root)
    print(f"Pair check: {len(images) - len(missing_images)} paired; {len(missing_images)} images lack masks; {len(missing_masks)} masks lack images.")
    if missing_images:
        print("Images without masks:", ", ".join(p.name for p in missing_images[:10]))
    if missing_masks:
        print("Masks without images:", ", ".join(p.name for p in missing_masks[:10]))

    selected = [p for p in images if p.stem not in {x.stem for x in missing_images}]
    if limit is not None:
        selected = selected[:max(0, limit)]
    rows: list[dict[str, str | int | float]] = []
    for image_path in selected:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skip unreadable image: {image_path}")
            continue
        start = time.perf_counter()
        clahe_image, highpass_image, combined = clahe_then_highpass(
            image, clip_limit=clip_limit, cutoff=cutoff, order=order
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        output_paths = {
            "clahe": comparisons / f"{image_path.stem}_clahe.png",
            "highpass": comparisons / f"{image_path.stem}_highpass.png",
            "combined": comparisons / f"{image_path.stem}_combined.png",
        }
        for key, result in (("clahe", clahe_image), ("highpass", highpass_image), ("combined", combined)):
            if not cv2.imwrite(str(output_paths[key]), result):
                raise OSError(f"Could not save output: {output_paths[key]}")
        rows.append({"image": image_path.name, "mask": next(p.name for p in mask_root.iterdir() if p.is_file() and p.stem == image_path.stem), "processing_ms": round(elapsed_ms, 3), "clip_limit": clip_limit, "cutoff": cutoff, "order": order})

    csv_path = output_root / "timings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("image", "mask", "processing_ms", "clip_limit", "cutoff", "order"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Processed {len(rows)} images; timing and comparison files: {output_root}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/raw/images/Img"))
    parser.add_argument("--masks", type=Path, default=Path("data/raw/masks/GT"))
    parser.add_argument("--output", type=Path, default=Path("data/outputs/clahe_highpass"))
    parser.add_argument("--limit", type=int, default=8, help="Number of paired samples; use 0 for all")
    parser.add_argument("--clip-limit", type=float, default=2.0)
    parser.add_argument("--cutoff", type=float, default=30.0, help="Butterworth cutoff radius in frequency pixels")
    parser.add_argument("--order", type=int, default=2)
    args = parser.parse_args()
    process_dataset(args.images, args.masks, args.output, None if args.limit == 0 else args.limit,
                    args.clip_limit, args.cutoff, args.order)


if __name__ == "__main__":
    main()
