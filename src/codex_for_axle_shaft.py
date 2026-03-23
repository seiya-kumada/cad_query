from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
from PIL import Image


DEFAULT_ATLAS_PATH = Path(__file__).resolve().parents[1] / "Axle_shaft.jpg"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "axle_shaft_codex.stl"


@dataclass(frozen=True)
class AtlasCell:
    row: int
    col: int
    mask: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "20視点のデプス画像アトラスから軸対称シャフトの側面プロファイルを抽出し、"
            "回転体として STL 保存します。"
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_ATLAS_PATH, help="入力アトラス画像")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="出力 STL パス")
    parser.add_argument("--rows", type=int, default=5, help="アトラス行数")
    parser.add_argument("--cols", type=int, default=6, help="アトラス列数")
    parser.add_argument("--threshold", type=int, default=250, help="前景抽出の白背景しきい値")
    parser.add_argument("--length", type=float, default=100.0, help="生成するシャフト全長")
    parser.add_argument("--smooth-window", type=int, default=7, help="半径プロファイルの平滑化幅")
    return parser.parse_args()


def load_atlas(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def largest_foreground_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_component: list[tuple[int, int]] = []
    best_area = 0
    neighbors = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    for start_y, start_x in np.argwhere(mask):
        if visited[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        component: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for dy, dx in neighbors:
                ny = y + dy
                nx = x + dx
                if ny < 0 or ny >= height or nx < 0 or nx >= width:
                    continue
                if visited[ny, nx] or not mask[ny, nx]:
                    continue
                visited[ny, nx] = True
                queue.append((ny, nx))
        if len(component) > best_area:
            best_area = len(component)
            best_component = component

    result = np.zeros_like(mask, dtype=bool)
    for y, x in best_component:
        result[y, x] = True
    return result


def split_cells(atlas: np.ndarray, rows: int, cols: int, threshold: int) -> list[AtlasCell]:
    height, width = atlas.shape
    if height % rows or width % cols:
        raise ValueError(f"atlas size {width}x{height} is not divisible by {cols}x{rows}")

    cell_height = height // rows
    cell_width = width // cols
    cells: list[AtlasCell] = []

    for row in range(rows):
        for col in range(cols):
            tile = atlas[
                row * cell_height : (row + 1) * cell_height,
                col * cell_width : (col + 1) * cell_width,
            ]
            if int(tile.max()) < threshold:
                continue
            raw_mask = tile < threshold
            if not raw_mask.any():
                continue
            cells.append(AtlasCell(row=row, col=col, mask=largest_foreground_component(raw_mask)))
    return cells


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def choose_profile_cells(cells: list[AtlasCell]) -> list[AtlasCell]:
    grouped: dict[int, list[AtlasCell]] = defaultdict(list)
    for cell in cells:
        grouped[cell.row].append(cell)

    pole_rows = [row for row, row_cells in grouped.items() if len(row_cells) == 1]
    if pole_rows:
        return [grouped[row][0] for row in sorted(pole_rows)]

    ranked = []
    for cell in cells:
        xmin, ymin, xmax, ymax = mask_bbox(cell.mask)
        width = xmax - xmin + 1
        height = ymax - ymin + 1
        ranked.append((width / max(height, 1), cell))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [cell for _, cell in ranked[:2]]


def extract_radius_profile(mask: np.ndarray) -> tuple[int, int, np.ndarray]:
    xmin, ymin, xmax, ymax = mask_bbox(mask)
    radii = []
    for x in range(xmin, xmax + 1):
        ys = np.where(mask[:, x])[0]
        if ys.size == 0:
            radii.append(0.0)
            continue
        radii.append((ys.max() - ys.min() + 1) / 2.0)
    return xmin, xmax, np.asarray(radii, dtype=np.float32)


def average_profiles(cells: list[AtlasCell]) -> np.ndarray:
    profiles = [extract_radius_profile(cell.mask) for cell in cells]
    xmin = min(profile_xmin for profile_xmin, _, _ in profiles)
    xmax = max(profile_xmax for _, profile_xmax, _ in profiles)
    width = xmax - xmin + 1
    accum = np.zeros(width, dtype=np.float32)
    counts = np.zeros(width, dtype=np.float32)

    for profile_xmin, profile_xmax, radii in profiles:
        offset = profile_xmin - xmin
        accum[offset : offset + radii.size] += radii
        counts[offset : offset + radii.size] += 1.0

    counts[counts == 0.0] = 1.0
    return accum / counts


def smooth_profile(radii: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1 or radii.size < 3:
        return radii.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(radii, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    smoothed[smoothed < 0.75] = 0.0
    smoothed[0] = 0.0
    smoothed[-1] = 0.0
    return smoothed.astype(np.float32)


def build_profile_points(radii_px: np.ndarray, target_length: float) -> list[tuple[float, float]]:
    if radii_px.size < 2:
        raise ValueError("profile is too short")

    scale = target_length / max(radii_px.size - 1, 1)
    x_coords = np.arange(radii_px.size, dtype=np.float32) * scale
    points: list[tuple[float, float]] = [(0.0, 0.0)]

    for x_coord, radius_px in zip(x_coords, radii_px, strict=True):
        points.append((float(x_coord), float(radius_px * scale)))

    points.append((float(x_coords[-1]), 0.0))

    simplified: list[tuple[float, float]] = [points[0]]
    for point in points[1:]:
        last_x, last_y = simplified[-1]
        if abs(point[0] - last_x) < 1e-6 and abs(point[1] - last_y) < 1e-6:
            continue
        simplified.append(point)
    return simplified


def revolve_profile(points: list[tuple[float, float]]) -> cq.Workplane:
    return cq.Workplane("XY").polyline(points).close().revolve(360, (0, 0, 0), (1, 0, 0))


def reconstruct(input_path: Path, output_path: Path, rows: int, cols: int, threshold: int, target_length: float, smooth_window: int) -> tuple[int, int]:
    atlas = load_atlas(input_path)
    cells = split_cells(atlas, rows=rows, cols=cols, threshold=threshold)
    if not cells:
        raise ValueError("no occupied cells were found in the atlas")

    profile_cells = choose_profile_cells(cells)
    averaged_radii = average_profiles(profile_cells)
    smoothed_radii = smooth_profile(averaged_radii, window=smooth_window)
    points = build_profile_points(smoothed_radii, target_length=target_length)

    result = revolve_profile(points)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(result, str(output_path))
    return len(profile_cells), len(points)


def main() -> None:
    args = parse_args()
    profile_views, point_count = reconstruct(
        input_path=args.input,
        output_path=args.output,
        rows=args.rows,
        cols=args.cols,
        threshold=args.threshold,
        target_length=args.length,
        smooth_window=args.smooth_window,
    )
    print(f"profile_views: {profile_views}")
    print(f"profile_points: {point_count}")
    print(f"stl: {args.output}")


if __name__ == "__main__":
    main()
