"""Thresholding and morphological post-processing for pavement crack segmentation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

_KERNEL_SHAPES = {
    "ellipse": cv2.MORPH_ELLIPSE,
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
}


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("image must be grayscale or a 3-channel BGR image")


def _ensure_binary_mask(mask: np.ndarray) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.size == 0:
        raise ValueError("mask must be a non-empty NumPy array")
    if mask.ndim == 3 and mask.shape[2] == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    elif mask.ndim != 2:
        raise ValueError("mask must be 2D or 3-channel BGR")
    return np.where(mask > 0, np.uint8(255), np.uint8(0))


def _make_kernel(ksize: int, shape: str = "ellipse") -> np.ndarray:
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"kernel size must be a positive odd integer, got {ksize}")
    if shape not in _KERNEL_SHAPES:
        raise ValueError(f"unsupported kernel shape '{shape}', expected one of {tuple(_KERNEL_SHAPES)}")
    return cv2.getStructuringElement(_KERNEL_SHAPES[shape], (ksize, ksize))


def _optional_gaussian_blur(gray: np.ndarray, blur_ksize: int) -> np.ndarray:
    if blur_ksize == 0:
        return gray
    if blur_ksize < 3 or blur_ksize % 2 == 0:
        raise ValueError(f"blur_ksize must be 0 or an odd integer >= 3, got {blur_ksize}")
    return cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)


def otsu_threshold(
    image: np.ndarray,
    invert: bool = True,
    blur_ksize: int = 5,
) -> np.ndarray:
    """Segment crack pixels using global Otsu thresholding."""
    gray = _optional_gaussian_blur(_to_grayscale(image), blur_ksize)
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
    return mask


def adaptive_threshold(
    image: np.ndarray,
    method: str = "gaussian",
    block_size: int = 31,
    c_value: float = 10.0,
    invert: bool = True,
    blur_ksize: int = 3,
) -> np.ndarray:
    """Segment crack pixels using local adaptive thresholding."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}")
    if method == "gaussian":
        adaptive_method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif method == "mean":
        adaptive_method = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError(f"unsupported adaptive method '{method}', expected 'gaussian' or 'mean'")

    gray = _optional_gaussian_blur(_to_grayscale(image), blur_ksize)
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(
        gray,
        255,
        adaptive_method,
        thresh_type,
        block_size,
        float(c_value),
    )


def apply_morphology(
    mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 5,
    open_iterations: int = 1,
    close_iterations: int = 1,
    kernel_shape: str = "ellipse",
    order: str = "open_close",
) -> np.ndarray:
    """Apply morphological Opening and Closing to remove speckles and bridge crack gaps."""
    result = _ensure_binary_mask(mask)
    if open_iterations < 0 or close_iterations < 0:
        raise ValueError("open_iterations and close_iterations must be non-negative")
    if order not in ("open_close", "close_open"):
        raise ValueError("order must be 'open_close' or 'close_open'")

    def _run_open(arr: np.ndarray) -> np.ndarray:
        if open_ksize <= 0 or open_iterations == 0:
            return arr
        return cv2.morphologyEx(
            arr,
            cv2.MORPH_OPEN,
            _make_kernel(open_ksize, kernel_shape),
            iterations=open_iterations,
        )

    def _run_close(arr: np.ndarray) -> np.ndarray:
        if close_ksize <= 0 or close_iterations == 0:
            return arr
        return cv2.morphologyEx(
            arr,
            cv2.MORPH_CLOSE,
            _make_kernel(close_ksize, kernel_shape),
            iterations=close_iterations,
        )

    if order == "open_close":
        return _run_close(_run_open(result))
    return _run_open(_run_close(result))


def remove_small_components(
    mask: np.ndarray,
    min_area: int = 50,
    connectivity: int = 8,
) -> np.ndarray:
    """Filter out connected foreground regions smaller than ``min_area`` pixels."""
    binary = _ensure_binary_mask(mask)
    if min_area <= 1:
        return binary
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    if num_labels <= 1:
        return binary

    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = areas[1:] >= int(min_area)
    cleaned = np.where(keep[labels], np.uint8(255), np.uint8(0))
    return cleaned


def postprocess_mask(
    mask: np.ndarray,
    open_ksize: int = 3,
    close_ksize: int = 5,
    open_iterations: int = 1,
    close_iterations: int = 1,
    kernel_shape: str = "ellipse",
    morph_order: str = "open_close",
    min_area: int = 50,
    connectivity: int = 8,
) -> np.ndarray:
    """Run morphological cleanup followed by small-component area filtering."""
    morphed = apply_morphology(
        mask,
        open_ksize=open_ksize,
        close_ksize=close_ksize,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        kernel_shape=kernel_shape,
        order=morph_order,
    )
    return remove_small_components(morphed, min_area=min_area, connectivity=connectivity)


def segment_crack(
    image: np.ndarray,
    threshold_method: str = "adaptive",
    adaptive_mode: str = "gaussian",
    block_size: int = 31,
    c_value: float = 10.0,
    blur_ksize: int = 3,
    invert: bool = True,
    open_ksize: int = 3,
    close_ksize: int = 5,
    open_iterations: int = 1,
    close_iterations: int = 1,
    kernel_shape: str = "ellipse",
    morph_order: str = "open_close",
    min_area: int = 50,
) -> np.ndarray:
    """Produce a cleaned binary crack mask from an input image or feature map."""
    if threshold_method == "adaptive":
        raw_mask = adaptive_threshold(
            image,
            method=adaptive_mode,
            block_size=block_size,
            c_value=c_value,
            invert=invert,
            blur_ksize=blur_ksize,
        )
    elif threshold_method == "otsu":
        raw_mask = otsu_threshold(
            image,
            invert=invert,
            blur_ksize=blur_ksize,
        )
    else:
        raise ValueError(f"unsupported threshold_method '{threshold_method}', expected 'adaptive' or 'otsu'")

    return postprocess_mask(
        raw_mask,
        open_ksize=open_ksize,
        close_ksize=close_ksize,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        kernel_shape=kernel_shape,
        morph_order=morph_order,
        min_area=min_area,
    )


def process_images(
    input_path: str | Path,
    output_dir: str | Path,
    limit: int | None = None,
    extensions: Sequence[str] = IMAGE_EXTENSIONS,
    **segment_kwargs: object,
) -> list[Path]:
    """Run thresholding and morphology on a single image or a directory of images."""
    source = Path(input_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if source.is_file():
        files = [source]
    elif source.is_dir():
        ext_set = {e.lower() for e in extensions}
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in ext_set)
        if limit is not None:
            files = files[: max(0, limit)]
    else:
        raise FileNotFoundError(f"Input path not found: {source}")

    saved: list[Path] = []
    total_ms = 0.0
    for image_path in files:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skip unreadable image: {image_path}")
            continue
        start = time.perf_counter()
        mask = segment_crack(image, **segment_kwargs)  # type: ignore[arg-type]
        total_ms += (time.perf_counter() - start) * 1000.0
        dest = out_root / f"{image_path.stem}.png"
        if not cv2.imwrite(str(dest), mask):
            raise OSError(f"Could not save mask: {dest}")
        saved.append(dest)

    avg_ms = total_ms / len(saved) if saved else 0.0
    print(f"Saved {len(saved)} binary masks to {out_root} (avg {avg_ms:.2f} ms/image)")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/images/Img"))
    parser.add_argument("--output", type=Path, default=Path("data/outputs/masks/adaptive_morph"))
    parser.add_argument("--limit", type=int, default=8, help="Number of images; use 0 for all")
    parser.add_argument("--method", choices=("adaptive", "otsu"), default="adaptive")
    parser.add_argument("--adaptive-mode", choices=("gaussian", "mean"), default="gaussian")
    parser.add_argument("--block-size", type=int, default=31)
    parser.add_argument("--c-value", type=float, default=10.0)
    parser.add_argument("--blur-ksize", type=int, default=3)
    parser.add_argument("--bright-crack", action="store_true", help="Set when input map has bright cracks instead of dark cracks")
    parser.add_argument("--open-ksize", type=int, default=3)
    parser.add_argument("--close-ksize", type=int, default=5)
    parser.add_argument("--open-iterations", type=int, default=1)
    parser.add_argument("--close-iterations", type=int, default=1)
    parser.add_argument("--kernel-shape", choices=tuple(_KERNEL_SHAPES), default="ellipse")
    parser.add_argument("--morph-order", choices=("open_close", "close_open"), default="open_close")
    parser.add_argument("--min-area", type=int, default=50)
    args = parser.parse_args()

    process_images(
        args.input,
        args.output,
        limit=None if args.limit == 0 else args.limit,
        threshold_method=args.method,
        adaptive_mode=args.adaptive_mode,
        block_size=args.block_size,
        c_value=args.c_value,
        blur_ksize=args.blur_ksize,
        invert=not args.bright_crack,
        open_ksize=args.open_ksize,
        close_ksize=args.close_ksize,
        open_iterations=args.open_iterations,
        close_iterations=args.close_iterations,
        kernel_shape=args.kernel_shape,
        morph_order=args.morph_order,
        min_area=args.min_area,
    )


if __name__ == "__main__":
    main()
