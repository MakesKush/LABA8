from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.switch_backend("Agg")

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "input_images"
RESULTS_DIR = PROJECT_DIR / "results"
SOURCE_IMAGE = INPUT_DIR / "zhest_01.png"


@dataclass
class AnalysisSummary:
    key: str
    title: str
    source: str
    brightness_mean_before: float
    brightness_mean_after: float
    brightness_std_before: float
    brightness_std_after: float
    brightness_entropy_before: float
    brightness_entropy_after: float
    lbp_entropy_before: float
    lbp_entropy_after: float
    l1_distance: float
    euclidean_distance: float
    cosine_similarity: float
    dominant_bins_before: list[int]
    dominant_bins_after: list[int]


def prepare_results_dir() -> None:
    if RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def equalize_u8(channel: np.ndarray) -> np.ndarray:
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    nz = np.nonzero(hist)[0]
    if len(nz) == 0:
        return channel.copy()
    cdf_min = cdf[nz[0]]
    denom = channel.size - cdf_min
    if denom <= 0:
        return channel.copy()
    lut = np.round((cdf - cdf_min) / denom * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[channel]


def rgb_to_hls(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb.astype(np.float32) / 255.0
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    maxc = np.max(rgb, axis=2)
    minc = np.min(rgb, axis=2)
    l = (maxc + minc) / 2.0
    delta = maxc - minc

    h = np.zeros_like(l)
    s = np.zeros_like(l)

    mask = delta > 1e-12
    low = mask & (l <= 0.5)
    high = mask & (l > 0.5)
    s[low] = delta[low] / (maxc[low] + minc[low])
    s[high] = delta[high] / (2.0 - maxc[high] - minc[high])

    mask_r = mask & (r == maxc)
    mask_g = mask & (g == maxc)
    mask_b = mask & (b == maxc)

    h[mask_r] = ((g - b) / delta)[mask_r]
    h[mask_g] = 2.0 + ((b - r) / delta)[mask_g]
    h[mask_b] = 4.0 + ((r - g) / delta)[mask_b]
    h = (h / 6.0) % 1.0
    return h, l, s


def _hue_to_rgb(p: np.ndarray, q: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t % 1.0
    return np.where(
        t < 1 / 6,
        p + (q - p) * 6 * t,
        np.where(
            t < 1 / 2,
            q,
            np.where(t < 2 / 3, p + (q - p) * (2 / 3 - t) * 6, p),
        ),
    )


def hls_to_rgb(h: np.ndarray, l: np.ndarray, s: np.ndarray) -> np.ndarray:
    q = np.where(l < 0.5, l * (1.0 + s), l + s - l * s)
    p = 2.0 * l - q
    achrom = s <= 1e-12
    r = _hue_to_rgb(p, q, h + 1 / 3)
    g = _hue_to_rgb(p, q, h)
    b = _hue_to_rgb(p, q, h - 1 / 3)
    r = np.where(achrom, l, r)
    g = np.where(achrom, l, g)
    b = np.where(achrom, l, b)
    rgb = np.stack([r, g, b], axis=2)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def equalize_lightness_hls(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, l, s = rgb_to_hls(rgb)
    l_u8 = np.clip(np.round(l * 255.0), 0, 255).astype(np.uint8)
    l_eq_u8 = equalize_u8(l_u8)
    l_eq = l_eq_u8.astype(np.float32) / 255.0
    rgb_eq = hls_to_rgb(h, l_eq, s)
    return l_u8, l_eq_u8, rgb_eq


def compute_lbp(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.uint8)
    lbp = np.zeros_like(gray, dtype=np.uint8)
    c = gray[1:-1, 1:-1]
    codes = np.zeros_like(c, dtype=np.uint8)
    neighbors = [
        (gray[:-2, :-2], 1),
        (gray[:-2, 1:-1], 2),
        (gray[:-2, 2:], 4),
        (gray[1:-1, 2:], 8),
        (gray[2:, 2:], 16),
        (gray[2:, 1:-1], 32),
        (gray[2:, :-2], 64),
        (gray[1:-1, :-2], 128),
    ]
    for neigh, w in neighbors:
        codes |= ((neigh >= c).astype(np.uint8) * w)
    lbp[1:-1, 1:-1] = codes
    return lbp


def norm_hist_u8(arr: np.ndarray) -> np.ndarray:
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def entropy_from_hist(hist: np.ndarray) -> float:
    nz = hist[hist > 0]
    return float(-(nz * np.log2(nz)).sum()) if len(nz) else 0.0


def save_gray(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def save_brightness_hist(path: Path, values: np.ndarray, title: str) -> None:
    fig = plt.figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    ax.hist(values.ravel(), bins=256, range=(0, 255))
    ax.set_title(title)
    ax.set_xlabel("Яркость")
    ax.set_ylabel("Количество пикселей")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_lbp_hist(path: Path, hist: np.ndarray, title: str) -> None:
    fig = plt.figure(figsize=(9, 4.8))
    ax = fig.add_subplot(111)
    ax.bar(np.arange(256), hist, width=1.0)
    ax.set_title(title)
    ax.set_xlabel("LBP-код")
    ax.set_ylabel("Нормализованная частота")
    ax.set_xlim(0, 255)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_hist_csv(path: Path, hist: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lbp_code", "normalized_frequency"])
        for i, val in enumerate(hist.tolist()):
            writer.writerow([i, f"{val:.12f}"])


def analyze_image(key: str, title: str, source_label: str, image: Image.Image) -> AnalysisSummary:
    image = image.convert("RGB")
    image.save(RESULTS_DIR / f"{key}_original_color.png")

    l_before, l_after, rgb_eq = equalize_lightness_hls(image)
    save_gray(RESULTS_DIR / f"{key}_original_gray.png", l_before)
    save_rgb(RESULTS_DIR / f"{key}_equalized_color.png", rgb_eq)
    save_gray(RESULTS_DIR / f"{key}_equalized_gray.png", l_after)

    save_brightness_hist(RESULTS_DIR / f"{key}_brightness_hist_before.png", l_before, f"{title}: гистограмма яркости до")
    save_brightness_hist(RESULTS_DIR / f"{key}_brightness_hist_after.png", l_after, f"{title}: гистограмма яркости после")

    lbp_before = compute_lbp(l_before)
    lbp_after = compute_lbp(l_after)
    save_gray(RESULTS_DIR / f"{key}_lbp_before.png", lbp_before)
    save_gray(RESULTS_DIR / f"{key}_lbp_after.png", lbp_after)

    hist_before = norm_hist_u8(lbp_before)
    hist_after = norm_hist_u8(lbp_after)
    save_lbp_hist(RESULTS_DIR / f"{key}_lbp_hist_before.png", hist_before, f"{title}: H(LBP) до")
    save_lbp_hist(RESULTS_DIR / f"{key}_lbp_hist_after.png", hist_after, f"{title}: H(LBP) после")
    write_hist_csv(RESULTS_DIR / f"{key}_lbp_before.csv", hist_before)
    write_hist_csv(RESULTS_DIR / f"{key}_lbp_after.csv", hist_after)

    brightness_hist_before = norm_hist_u8(l_before)
    brightness_hist_after = norm_hist_u8(l_after)

    l1 = float(np.abs(hist_before - hist_after).sum())
    l2 = float(np.linalg.norm(hist_before - hist_after))
    denom = np.linalg.norm(hist_before) * np.linalg.norm(hist_after)
    cosine = float(np.dot(hist_before, hist_after) / denom) if denom else 1.0

    return AnalysisSummary(
        key=key,
        title=title,
        source=source_label,
        brightness_mean_before=float(l_before.mean()),
        brightness_mean_after=float(l_after.mean()),
        brightness_std_before=float(l_before.std()),
        brightness_std_after=float(l_after.std()),
        brightness_entropy_before=entropy_from_hist(brightness_hist_before),
        brightness_entropy_after=entropy_from_hist(brightness_hist_after),
        lbp_entropy_before=entropy_from_hist(hist_before),
        lbp_entropy_after=entropy_from_hist(hist_after),
        l1_distance=l1,
        euclidean_distance=l2,
        cosine_similarity=cosine,
        dominant_bins_before=[int(x) for x in np.argsort(hist_before)[-10:][::-1]],
        dominant_bins_after=[int(x) for x in np.argsort(hist_after)[-10:][::-1]],
    )


def write_summary_files(summaries: list[AnalysisSummary]) -> None:
    with (RESULTS_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in summaries], f, ensure_ascii=False, indent=2)

    with (RESULTS_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "key", "title", "source", "brightness_mean_before", "brightness_mean_after",
            "brightness_std_before", "brightness_std_after", "brightness_entropy_before",
            "brightness_entropy_after", "lbp_entropy_before", "lbp_entropy_after",
            "l1_distance", "euclidean_distance", "cosine_similarity"
        ])
        for s in summaries:
            writer.writerow([
                s.key, s.title, s.source,
                f"{s.brightness_mean_before:.6f}", f"{s.brightness_mean_after:.6f}",
                f"{s.brightness_std_before:.6f}", f"{s.brightness_std_after:.6f}",
                f"{s.brightness_entropy_before:.6f}", f"{s.brightness_entropy_after:.6f}",
                f"{s.lbp_entropy_before:.6f}", f"{s.lbp_entropy_after:.6f}",
                f"{s.l1_distance:.6f}", f"{s.euclidean_distance:.6f}", f"{s.cosine_similarity:.6f}"
            ])


def main() -> None:
    prepare_results_dir()
    image = Image.open(SOURCE_IMAGE).convert("RGB")
    w, h = image.size

    crops = [
        ("full_page", "Полная страница", "Вся страница целиком", image),
        ("upper_text", "Верхний текст", "Верхняя часть страницы", image.crop((120, 80, 1540, 750))),
        ("ornament", "Орнамент", "Декоративная полоса в центре", image.crop((130, 720, 1530, 1280))),
        ("lower_text", "Нижний текст", "Нижний текстовый блок", image.crop((120, 1180, 1540, 1860))),
    ]

    summaries = [analyze_image(key, title, source, img) for key, title, source, img in crops]
    write_summary_files(summaries)
    print("Готово. Результаты сохранены в", RESULTS_DIR)


if __name__ == "__main__":
    main()
