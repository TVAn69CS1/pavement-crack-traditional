"""Pixel-level evaluation metrics, overlay rendering, and benchmark reporting."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MASK_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def normalize_binary_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Convert a 2D or 3-channel mask array into a boolean foreground array."""
    if not isinstance(mask, np.ndarray) or mask.size == 0:
        raise ValueError("mask must be a non-empty NumPy array")
    if mask.ndim == 3 and mask.shape[2] == 3:
        gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    elif mask.ndim == 2:
        gray = mask
    else:
        raise ValueError("mask must be 2D or 3-channel BGR")

    if gray.dtype == bool:
        return gray
    if np.issubdtype(gray.dtype, np.floating) and float(gray.max()) <= 1.0:
        return gray > 0.5
    if int(gray.max()) <= 1:
        return gray > 0
    return gray > threshold


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty NumPy array")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    raise ValueError("image must be grayscale or 3-channel BGR")


def compute_confusion_counts(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, int]:
    """Compute TP, FP, FN, TN pixel counts between prediction and ground truth."""
    pred = normalize_binary_mask(pred_mask)
    gt = normalize_binary_mask(gt_mask)
    if pred.shape != gt.shape:
        raise ValueError(f"mask shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = int(np.logical_and(np.logical_not(pred), gt).sum())
    tn = int(np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float | int]:
    """Compute Precision, Recall, IoU, Dice Score, MSE, and PSNR for binary masks."""
    pred_bool = normalize_binary_mask(pred_mask)
    gt_bool = normalize_binary_mask(gt_mask)
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"mask shape mismatch: pred {pred_bool.shape} vs gt {gt_bool.shape}")

    tp = int(np.logical_and(pred_bool, gt_bool).sum())
    fp = int(np.logical_and(pred_bool, np.logical_not(gt_bool)).sum())
    fn = int(np.logical_and(np.logical_not(pred_bool), gt_bool).sum())
    tn = int(pred_bool.size - tp - fp - fn)

    if tp + fp == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)

    union = tp + fp + fn
    iou = 1.0 if union == 0 else tp / union

    denom_dice = 2 * tp + fp + fn
    dice = 1.0 if denom_dice == 0 else (2.0 * tp) / denom_dice

    pred_u8 = pred_bool.astype(np.float64) * 255.0
    gt_u8 = gt_bool.astype(np.float64) * 255.0
    mse = float(np.mean((pred_u8 - gt_u8) ** 2))
    psnr = float("inf") if mse == 0.0 else 20.0 * math.log10(255.0 / math.sqrt(mse))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "dice": dice,
        "mse": mse,
        "psnr": psnr,
    }


def create_overlay(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    alpha: float = 0.55,
    pred_color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Overlay predicted crack pixels onto the original BGR image.

    When ``gt_mask`` is omitted, predicted pixels are tinted with ``pred_color``
    (red by default). When ``gt_mask`` is provided, pixels are color-coded as:
    TP = green, FP = red, FN = yellow so missed and false-positive regions stand out.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0")

    base = _ensure_bgr(image)
    pred_bool = normalize_binary_mask(pred_mask)
    if pred_bool.shape != base.shape[:2]:
        raise ValueError(f"mask shape {pred_bool.shape} does not match image {base.shape[:2]}")

    overlay_layer = base.copy()
    if gt_mask is None:
        active = pred_bool
        overlay_layer[active] = pred_color
    else:
        gt_bool = normalize_binary_mask(gt_mask)
        if gt_bool.shape != base.shape[:2]:
            raise ValueError(f"gt_mask shape {gt_bool.shape} does not match image {base.shape[:2]}")
        tp_mask = np.logical_and(pred_bool, gt_bool)
        fp_mask = np.logical_and(pred_bool, np.logical_not(gt_bool))
        fn_mask = np.logical_and(np.logical_not(pred_bool), gt_bool)
        overlay_layer[tp_mask] = (0, 220, 0)      # Green: True Positive
        overlay_layer[fp_mask] = (0, 0, 255)      # Red: False Positive
        overlay_layer[fn_mask] = (0, 235, 255)    # Yellow: False Negative
        active = np.logical_or(pred_bool, gt_bool)

    result = base.copy()
    blended = cv2.addWeighted(base, 1.0 - alpha, overlay_layer, alpha, 0.0)
    result[active] = blended[active]
    return result


def create_comparison_panel(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    metrics: dict[str, float | int] | None = None,
) -> np.ndarray:
    """Build a side-by-side visual panel: Original | GT (if given) | Prediction | Overlay."""
    orig = _ensure_bgr(image)
    pred_u8 = normalize_binary_mask(pred_mask).astype(np.uint8) * 255
    pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_GRAY2BGR)
    over = overlay if overlay is not None else create_overlay(orig, pred_mask, gt_mask=gt_mask)

    tiles: list[tuple[str, np.ndarray]] = [("Original", orig)]
    if gt_mask is not None:
        gt_u8 = normalize_binary_mask(gt_mask).astype(np.uint8) * 255
        tiles.append(("Ground Truth", cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2BGR)))
    tiles.append(("Prediction", pred_bgr))
    overlay_label = "Overlay (G=TP R=FP Y=FN)" if gt_mask is not None else "Overlay (Red=Pred)"
    tiles.append((overlay_label, over))

    labeled_tiles: list[np.ndarray] = []
    for title, tile in tiles:
        canvas = tile.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (24, 24, 24), -1)
        cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        labeled_tiles.append(canvas)

    panel = np.hstack(labeled_tiles)
    if metrics is not None:
        footer = np.full((30, panel.shape[1], 3), 24, dtype=np.uint8)
        psnr_val = metrics.get("psnr", 0.0)
        psnr_str = "inf" if math.isinf(float(psnr_val)) else f"{float(psnr_val):.2f}"
        summary_text = (
            f"IoU: {float(metrics['iou']):.4f} | Dice: {float(metrics['dice']):.4f} | "
            f"Precision: {float(metrics['precision']):.4f} | Recall: {float(metrics['recall']):.4f} | "
            f"PSNR: {psnr_str} dB"
        )
        cv2.putText(footer, summary_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        panel = np.vstack([panel, footer])
    return panel


def _index_by_stem(directory: Path, extensions: Sequence[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    ext_set = {e.lower() for e in extensions}
    return {
        p.stem: p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in ext_set
    }


def _finite_mean(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if not math.isinf(float(v))]
    return float(sum(finite) / len(finite)) if finite else float("inf")


def _serialize_metric(value: float | int) -> float | int | str:
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    if isinstance(value, float):
        return round(value, 6)
    return value


def evaluate_directory(
    pred_dir: str | Path,
    gt_dir: str | Path,
    image_dir: str | Path | None = None,
    overlay_dir: str | Path | None = None,
    panel_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
    json_path: str | Path | None = None,
    method_name: str = "method",
    limit: int | None = None,
    timings_ms: dict[str, float] | None = None,
) -> dict[str, object]:
    """Evaluate a directory of predicted masks against Ground Truth and save overlays/reports."""
    pred_map = _index_by_stem(Path(pred_dir), MASK_EXTENSIONS)
    gt_map = _index_by_stem(Path(gt_dir), MASK_EXTENSIONS)
    image_map = _index_by_stem(Path(image_dir), IMAGE_EXTENSIONS) if image_dir is not None else {}

    paired_stems = sorted(set(pred_map) & set(gt_map))
    if not paired_stems:
        raise ValueError(f"No matching mask stems found between {pred_dir} and {gt_dir}")
    if limit is not None:
        paired_stems = paired_stems[: max(0, limit)]

    if overlay_dir is not None:
        Path(overlay_dir).mkdir(parents=True, exist_ok=True)
    if panel_dir is not None:
        Path(panel_dir).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for stem in paired_stems:
        pred_img = cv2.imread(str(pred_map[stem]), cv2.IMREAD_UNCHANGED)
        gt_img = cv2.imread(str(gt_map[stem]), cv2.IMREAD_UNCHANGED)
        if pred_img is None or gt_img is None:
            raise OSError(f"Failed to read mask pair for stem '{stem}'")

        metrics = compute_metrics(pred_img, gt_img)
        row: dict[str, object] = {
            "method": method_name,
            "sample": stem,
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tn": metrics["tn"],
            "precision": round(float(metrics["precision"]), 6),
            "recall": round(float(metrics["recall"]), 6),
            "iou": round(float(metrics["iou"]), 6),
            "dice": round(float(metrics["dice"]), 6),
            "mse": round(float(metrics["mse"]), 3),
            "psnr": _serialize_metric(metrics["psnr"]),
        }
        if timings_ms is not None and stem in timings_ms:
            row["processing_ms"] = round(float(timings_ms[stem]), 3)
        rows.append(row)

        if (overlay_dir is not None or panel_dir is not None) and stem in image_map:
            orig = cv2.imread(str(image_map[stem]), cv2.IMREAD_COLOR)
            if orig is not None:
                overlay = create_overlay(orig, pred_img, gt_mask=gt_img)
                if overlay_dir is not None:
                    out_overlay = Path(overlay_dir) / f"{stem}_overlay.png"
                    if not cv2.imwrite(str(out_overlay), overlay):
                        raise OSError(f"Could not write overlay: {out_overlay}")
                if panel_dir is not None:
                    panel = create_comparison_panel(orig, pred_img, gt_mask=gt_img, overlay=overlay, metrics=metrics)
                    out_panel = Path(panel_dir) / f"{stem}_panel.png"
                    if not cv2.imwrite(str(out_panel), panel):
                        raise OSError(f"Could not write panel: {out_panel}")

    total_tp = sum(int(r["tp"]) for r in rows)
    total_fp = sum(int(r["fp"]) for r in rows)
    total_fn = sum(int(r["fn"]) for r in rows)

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
    micro_dice = (2.0 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0.0

    psnr_vals = [float("inf") if r["psnr"] == "inf" else float(r["psnr"]) for r in rows]  # type: ignore[arg-type]
    summary: dict[str, object] = {
        "method": method_name,
        "count": len(rows),
        "macro_precision": round(sum(float(r["precision"]) for r in rows) / len(rows), 6),  # type: ignore[arg-type]
        "macro_recall": round(sum(float(r["recall"]) for r in rows) / len(rows), 6),  # type: ignore[arg-type]
        "macro_iou": round(sum(float(r["iou"]) for r in rows) / len(rows), 6),  # type: ignore[arg-type]
        "macro_dice": round(sum(float(r["dice"]) for r in rows) / len(rows), 6),  # type: ignore[arg-type]
        "macro_mse": round(sum(float(r["mse"]) for r in rows) / len(rows), 3),  # type: ignore[arg-type]
        "macro_psnr": _serialize_metric(_finite_mean(psnr_vals)),
        "micro_precision": round(micro_precision, 6),
        "micro_recall": round(micro_recall, 6),
        "micro_iou": round(micro_iou, 6),
        "micro_dice": round(micro_dice, 6),
    }
    if timings_ms is not None:
        matched_times = [timings_ms[s] for s in paired_stems if s in timings_ms]
        if matched_times:
            summary["avg_ms"] = round(sum(matched_times) / len(matched_times), 3)

    if csv_path is not None:
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with csv_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    if json_path is not None:
        json_file = Path(json_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "per_image": rows}
        json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"summary": summary, "per_image": rows}


def run_self_tests() -> None:
    """Verify metric calculations and overlay generation on synthetic binary masks."""
    gt = np.array(
        [
            [255, 255, 0, 0],
            [255, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    # Perfect match
    m_perfect = compute_metrics(gt, gt)
    assert m_perfect["tp"] == 3 and m_perfect["fp"] == 0 and m_perfect["fn"] == 0
    assert m_perfect["iou"] == 1.0 and m_perfect["dice"] == 1.0
    assert m_perfect["precision"] == 1.0 and m_perfect["recall"] == 1.0
    assert m_perfect["mse"] == 0.0 and math.isinf(float(m_perfect["psnr"]))

    # Known partial overlap: pred has 2 TP, 2 FP, 1 FN
    pred = np.array(
        [
            [255, 255, 255, 0],
            [0, 0, 255, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    m_partial = compute_metrics(pred, gt)
    assert m_partial["tp"] == 2 and m_partial["fp"] == 2 and m_partial["fn"] == 1 and m_partial["tn"] == 11
    assert math.isclose(float(m_partial["precision"]), 2 / 4, rel_tol=1e-9)
    assert math.isclose(float(m_partial["recall"]), 2 / 3, rel_tol=1e-9)
    assert math.isclose(float(m_partial["iou"]), 2 / 5, rel_tol=1e-9)
    assert math.isclose(float(m_partial["dice"]), 4 / 7, rel_tol=1e-9)
    expected_mse = (3 * (255.0 ** 2)) / 16.0
    assert math.isclose(float(m_partial["mse"]), expected_mse, rel_tol=1e-9)

    # Disjoint masks
    disjoint = np.zeros_like(gt)
    disjoint[3, 3] = 255
    m_disjoint = compute_metrics(disjoint, gt)
    assert m_disjoint["tp"] == 0 and m_disjoint["iou"] == 0.0 and m_disjoint["dice"] == 0.0

    # Overlay and comparison panel sanity checks
    dummy_img = np.full((4, 4, 3), 128, dtype=np.uint8)
    over_eval = create_overlay(dummy_img, pred, gt_mask=gt, alpha=1.0)
    assert tuple(over_eval[0, 0]) == (0, 220, 0)   # TP -> green
    assert tuple(over_eval[0, 2]) == (0, 0, 255)   # FP -> red
    assert tuple(over_eval[1, 0]) == (0, 235, 255) # FN -> yellow
    panel = create_comparison_panel(dummy_img, pred, gt_mask=gt, metrics=m_partial)
    assert panel.shape == (34, 16, 3)

    print("Self-tests passed: Precision, Recall, IoU, Dice, MSE, PSNR, and Overlay verified.")


def _print_summary_table(summaries: Sequence[dict[str, object]]) -> None:
    headers = ("Method", "N", "Precision", "Recall", "IoU", "Dice", "PSNR(dB)", "Avg(ms)")
    print("\n" + " | ".join(f"{h:<24}" if i == 0 else f"{h:>9}" for i, h in enumerate(headers)))
    print("-" * 102)
    for s in summaries:
        psnr_str = str(s["macro_psnr"]) if s["macro_psnr"] == "inf" else f"{float(s['macro_psnr']):.2f}"  # type: ignore[arg-type]
        ms_str = f"{float(s['avg_ms']):.2f}" if "avg_ms" in s else "-"  # type: ignore[arg-type]
        print(
            f"{str(s['method']):<24} | {int(s['count']):>9} | "  # type: ignore[arg-type]
            f"{float(s['macro_precision']):>9.4f} | {float(s['macro_recall']):>9.4f} | "  # type: ignore[arg-type]
            f"{float(s['macro_iou']):>9.4f} | {float(s['macro_dice']):>9.4f} | "  # type: ignore[arg-type]
            f"{psnr_str:>9} | {ms_str:>9}"
        )


def run_benchmark(
    image_dir: Path,
    gt_dir: Path,
    output_dir: Path,
    limit: int | None = 8,
) -> Path:
    """Compare thresholding and morphology branches on the paired dataset."""
    from src.preprocessing.clahe_highpass import butterworth_highpass, clahe_enhance
    from src.segmentation.threshold_morph import segment_crack

    image_map = _index_by_stem(image_dir, IMAGE_EXTENSIONS)
    gt_map = _index_by_stem(gt_dir, MASK_EXTENSIONS)
    stems = sorted(set(image_map) & set(gt_map))
    if not stems:
        raise ValueError("No paired image-mask samples found for benchmark.")
    if limit is not None:
        stems = stems[: max(0, limit)]

    configs: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        (
            "otsu_raw_nomorph",
            lambda img: segment_crack(
                img, threshold_method="otsu", blur_ksize=5, open_ksize=0, close_ksize=0, min_area=0
            ),
        ),
        (
            "otsu_clahe_morph",
            lambda img: segment_crack(
                clahe_enhance(img), threshold_method="otsu", blur_ksize=5, open_ksize=3, close_ksize=5, min_area=60
            ),
        ),
        (
            "adaptive_raw_nomorph",
            lambda img: segment_crack(
                img, threshold_method="adaptive", block_size=31, c_value=10.0, blur_ksize=3, open_ksize=0, close_ksize=0, min_area=0
            ),
        ),
        (
            "adaptive_raw_morph",
            lambda img: segment_crack(
                img, threshold_method="adaptive", block_size=31, c_value=10.0, blur_ksize=3, open_ksize=3, close_ksize=5, min_area=60
            ),
        ),
        (
            "adaptive_clahe_morph",
            lambda img: segment_crack(
                clahe_enhance(img, clip_limit=2.0),
                threshold_method="adaptive",
                block_size=31,
                c_value=12.0,
                blur_ksize=3,
                open_ksize=3,
                close_ksize=5,
                min_area=60,
            ),
        ),
        (
            "adaptive_clahe_large_morph",
            lambda img: segment_crack(
                clahe_enhance(img, clip_limit=2.0),
                threshold_method="adaptive",
                block_size=31,
                c_value=12.0,
                blur_ksize=3,
                open_ksize=5,
                close_ksize=9,
                min_area=60,
            ),
        ),
        (
            "highpass_otsu_morph",
            lambda img: segment_crack(
                butterworth_highpass(clahe_enhance(img, clip_limit=2.0), cutoff=30.0, order=2),
                threshold_method="otsu",
                blur_ksize=3,
                invert=False,
                open_ksize=3,
                close_ksize=5,
                min_area=60,
            ),
        ),
    ]

    masks_root = output_dir / "masks"
    overlays_root = output_dir / "overlays"
    panels_root = output_dir / "panels"
    reports_root = output_dir / "evaluations"
    reports_root.mkdir(parents=True, exist_ok=True)

    all_summaries: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []

    for method_name, pipeline_fn in configs:
        method_mask_dir = masks_root / method_name
        method_mask_dir.mkdir(parents=True, exist_ok=True)
        timings_ms: dict[str, float] = {}

        for stem in stems:
            image = cv2.imread(str(image_map[stem]), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Could not read image: {image_map[stem]}")
            start = time.perf_counter()
            pred_mask = pipeline_fn(image)
            timings_ms[stem] = (time.perf_counter() - start) * 1000.0
            out_mask = method_mask_dir / f"{stem}.png"
            if not cv2.imwrite(str(out_mask), pred_mask):
                raise OSError(f"Could not write predicted mask: {out_mask}")

        eval_result = evaluate_directory(
            pred_dir=method_mask_dir,
            gt_dir=gt_dir,
            image_dir=image_dir,
            overlay_dir=overlays_root / method_name,
            panel_dir=panels_root / method_name,
            csv_path=reports_root / f"{method_name}_metrics.csv",
            json_path=reports_root / f"{method_name}_metrics.json",
            method_name=method_name,
            limit=limit,
            timings_ms=timings_ms,
        )
        all_summaries.append(eval_result["summary"])  # type: ignore[arg-type]
        all_rows.extend(eval_result["per_image"])  # type: ignore[arg-type]

    summary_csv = reports_root / "comparison_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(all_summaries)

    summary_json = reports_root / "comparison_summary.json"
    summary_json.write_text(
        json.dumps({"summaries": all_summaries, "per_image": all_rows}, indent=2),
        encoding="utf-8",
    )
    _print_summary_table(all_summaries)
    print(f"\nSaved comparison CSV: {summary_csv}")
    print(f"Saved comparison JSON: {summary_json}")
    return summary_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run unit checks on synthetic binary masks")
    parser.add_argument("--benchmark", action="store_true", help="Run multi-branch comparison on dataset")
    parser.add_argument("--pred-dir", type=Path, help="Predicted binary masks directory")
    parser.add_argument("--gt-dir", type=Path, default=Path("data/raw/masks/GT"))
    parser.add_argument("--images", type=Path, default=Path("data/raw/images/Img"))
    parser.add_argument("--output", type=Path, default=Path("data/outputs"))
    parser.add_argument("--method-name", type=str, default="custom")
    parser.add_argument("--limit", type=int, default=8, help="Number of paired samples; use 0 for all")
    args = parser.parse_args()

    limit = None if args.limit == 0 else args.limit

    if args.self_test:
        run_self_tests()

    if args.benchmark:
        run_benchmark(args.images, args.gt_dir, args.output, limit=limit)
        return

    if args.pred_dir is not None:
        eval_result = evaluate_directory(
            pred_dir=args.pred_dir,
            gt_dir=args.gt_dir,
            image_dir=args.images,
            overlay_dir=args.output / "overlays" / args.method_name,
            panel_dir=args.output / "panels" / args.method_name,
            csv_path=args.output / "evaluations" / f"{args.method_name}_metrics.csv",
            json_path=args.output / "evaluations" / f"{args.method_name}_metrics.json",
            method_name=args.method_name,
            limit=limit,
        )
        _print_summary_table([eval_result["summary"]])  # type: ignore[list-item]
    elif not args.self_test:
        parser.print_help()


if __name__ == "__main__":
    main()
