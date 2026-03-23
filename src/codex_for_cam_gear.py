from __future__ import annotations

import argparse
import math
import struct
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_ATLAS_PATH = Path(__file__).resolve().parents[1] / "Cam-gear.jpg"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "cam_gear_codex.stl"


@dataclass(frozen=True)
class AtlasCell:
    row: int
    col: int
    image: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class View:
    row: int
    col: int
    theta: float
    phi: float
    mask: np.ndarray
    center_x: float
    center_y: float
    scale_px: float
    view_dir: np.ndarray
    right: np.ndarray
    up: np.ndarray


def mask_bbox(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("mask is empty")
    return int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "20視点のデプス画像アトラスから visual hull を復元し、"
            "binary STL として保存します。"
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_ATLAS_PATH, help="入力アトラス画像")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="出力 STL パス")
    parser.add_argument("--rows", type=int, default=5, help="アトラス行数")
    parser.add_argument("--cols", type=int, default=6, help="アトラス列数")
    parser.add_argument("--threshold", type=int, default=250, help="前景抽出の白背景しきい値")
    parser.add_argument("--resolution", type=int, default=96, help="ボクセル解像度")
    parser.add_argument("--outer-radius", type=float, default=20.0, help="STL 上の外半径スケール")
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
            cells.append(
                AtlasCell(
                    row=row,
                    col=col,
                    image=tile,
                    mask=largest_foreground_component(raw_mask),
                )
            )
    return cells


def estimate_scale_px(cells: list[AtlasCell]) -> float:
    grouped: dict[int, list[AtlasCell]] = defaultdict(list)
    for cell in cells:
        grouped[cell.row].append(cell)

    candidate_rows = [row for row, row_cells in grouped.items() if len(row_cells) == 1]
    if candidate_rows:
        reference_cell = grouped[min(candidate_rows)][0]
    else:
        reference_cell = cells[0]

    height, width = reference_cell.mask.shape
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0
    ys, xs = np.nonzero(reference_cell.mask)
    distances = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2)
    if distances.size == 0:
        raise ValueError("reference mask is empty")
    return float(np.percentile(distances, 99.5))


def estimate_target_extents(cells: list[AtlasCell], outer_radius: float) -> np.ndarray:
    grouped: dict[int, list[AtlasCell]] = defaultdict(list)
    for cell in cells:
        grouped[cell.row].append(cell)

    ordered_rows = sorted(grouped)
    pole_rows = [row for row in ordered_rows if len(grouped[row]) == 1]
    reference_row = min(pole_rows) if pole_rows else ordered_rows[0]
    pole_width, pole_height = mask_bbox(grouped[reference_row][0].mask)
    pole_diameter_px = 0.5 * (pole_width + pole_height)

    equator_row = ordered_rows[len(ordered_rows) // 2]
    equator_ratios = []
    for cell in grouped[equator_row]:
        width, height = mask_bbox(cell.mask)
        equator_ratios.append(min(width, height) / max(width, height))

    equator_ratios.sort()
    sample_count = max(1, min(2, len(equator_ratios)))
    thickness_ratio = float(sum(equator_ratios[:sample_count]) / sample_count)
    xy_extent = outer_radius * 2.0
    z_extent = xy_extent * thickness_ratio

    if pole_diameter_px <= 0.0:
        raise ValueError("invalid pole diameter")

    return np.array([xy_extent, xy_extent, z_extent], dtype=np.float32)


def camera_basis(theta: float, phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    view_dir = np.array(
        [
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            math.cos(theta),
        ],
        dtype=np.float32,
    )
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(view_dir, up_hint))) > 0.95:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = np.cross(view_dir, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, view_dir)
    up /= np.linalg.norm(up)
    return view_dir, right, up


def build_views(cells: list[AtlasCell], scale_px: float) -> list[View]:
    row_to_cells: dict[int, list[AtlasCell]] = defaultdict(list)
    for cell in cells:
        row_to_cells[cell.row].append(cell)

    ordered_rows = sorted(row_to_cells)
    if len(ordered_rows) < 2:
        raise ValueError("at least two occupied atlas rows are required")

    theta_by_row = {
        row: row_index * math.pi / (len(ordered_rows) - 1)
        for row_index, row in enumerate(ordered_rows)
    }

    views: list[View] = []
    for row in ordered_rows:
        row_cells = sorted(row_to_cells[row], key=lambda cell: cell.col)
        count = len(row_cells)
        for index, cell in enumerate(row_cells):
            phi = 0.0 if count == 1 else 2.0 * math.pi * index / count
            view_dir, right, up = camera_basis(theta_by_row[row], phi)
            height, width = cell.mask.shape
            views.append(
                View(
                    row=cell.row,
                    col=cell.col,
                    theta=theta_by_row[row],
                    phi=phi,
                    mask=cell.mask,
                    center_x=(width - 1) / 2.0,
                    center_y=(height - 1) / 2.0,
                    scale_px=scale_px,
                    view_dir=view_dir,
                    right=right,
                    up=up,
                )
            )
    return views


def carve_visual_hull(views: list[View], resolution: int) -> np.ndarray:
    voxel_size = 2.0 / resolution
    coordinates = np.linspace(-1.0 + voxel_size / 2.0, 1.0 - voxel_size / 2.0, resolution, dtype=np.float32)
    grid_x, grid_y, grid_z = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    points = np.column_stack((grid_x.ravel(), grid_y.ravel(), grid_z.ravel())).astype(np.float32)
    active = np.ones(points.shape[0], dtype=bool)

    for view in views:
        active_indices = np.flatnonzero(active)
        if active_indices.size == 0:
            break

        selected = points[active_indices]
        screen_x = selected @ view.right
        screen_y = selected @ view.up

        pixel_x = np.rint(view.center_x + view.scale_px * screen_x).astype(np.int32)
        pixel_y = np.rint(view.center_y - view.scale_px * screen_y).astype(np.int32)

        inside = (
            (pixel_x >= 0)
            & (pixel_x < view.mask.shape[1])
            & (pixel_y >= 0)
            & (pixel_y < view.mask.shape[0])
        )

        keep = np.zeros(active_indices.size, dtype=bool)
        keep[inside] = view.mask[pixel_y[inside], pixel_x[inside]]
        active[active_indices] = keep

    return active.reshape((resolution, resolution, resolution))


def keep_largest_component(volume: np.ndarray) -> np.ndarray:
    if not volume.any():
        return volume

    visited = np.zeros_like(volume, dtype=bool)
    best_component: list[tuple[int, int, int]] = []
    best_area = 0
    size_x, size_y, size_z = volume.shape
    neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

    for start_x, start_y, start_z in np.argwhere(volume):
        if visited[start_x, start_y, start_z]:
            continue
        queue = deque([(int(start_x), int(start_y), int(start_z))])
        visited[start_x, start_y, start_z] = True
        component: list[tuple[int, int, int]] = []
        while queue:
            x, y, z = queue.popleft()
            component.append((x, y, z))
            for dx, dy, dz in neighbors:
                nx = x + dx
                ny = y + dy
                nz = z + dz
                if nx < 0 or nx >= size_x or ny < 0 or ny >= size_y or nz < 0 or nz >= size_z:
                    continue
                if visited[nx, ny, nz] or not volume[nx, ny, nz]:
                    continue
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz))
        if len(component) > best_area:
            best_area = len(component)
            best_component = component

    result = np.zeros_like(volume, dtype=bool)
    for x, y, z in best_component:
        result[x, y, z] = True
    return result


def face_masks(volume: np.ndarray) -> dict[str, np.ndarray]:
    padded = np.pad(volume, 1, constant_values=False)
    core = padded[1:-1, 1:-1, 1:-1]
    return {
        "x-": core & ~padded[:-2, 1:-1, 1:-1],
        "x+": core & ~padded[2:, 1:-1, 1:-1],
        "y-": core & ~padded[1:-1, :-2, 1:-1],
        "y+": core & ~padded[1:-1, 2:, 1:-1],
        "z-": core & ~padded[1:-1, 1:-1, :-2],
        "z+": core & ~padded[1:-1, 1:-1, 2:],
    }


def quad_vertices(face: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if face == "x+":
        return (
            np.array([x1, y0, z0], dtype=np.float32),
            np.array([x1, y1, z0], dtype=np.float32),
            np.array([x1, y1, z1], dtype=np.float32),
            np.array([x1, y0, z1], dtype=np.float32),
        )
    if face == "x-":
        return (
            np.array([x0, y0, z0], dtype=np.float32),
            np.array([x0, y0, z1], dtype=np.float32),
            np.array([x0, y1, z1], dtype=np.float32),
            np.array([x0, y1, z0], dtype=np.float32),
        )
    if face == "y+":
        return (
            np.array([x0, y1, z0], dtype=np.float32),
            np.array([x0, y1, z1], dtype=np.float32),
            np.array([x1, y1, z1], dtype=np.float32),
            np.array([x1, y1, z0], dtype=np.float32),
        )
    if face == "y-":
        return (
            np.array([x0, y0, z0], dtype=np.float32),
            np.array([x1, y0, z0], dtype=np.float32),
            np.array([x1, y0, z1], dtype=np.float32),
            np.array([x0, y0, z1], dtype=np.float32),
        )
    if face == "z+":
        return (
            np.array([x0, y0, z1], dtype=np.float32),
            np.array([x1, y0, z1], dtype=np.float32),
            np.array([x1, y1, z1], dtype=np.float32),
            np.array([x0, y1, z1], dtype=np.float32),
        )
    if face == "z-":
        return (
            np.array([x0, y0, z0], dtype=np.float32),
            np.array([x0, y1, z0], dtype=np.float32),
            np.array([x1, y1, z0], dtype=np.float32),
            np.array([x1, y0, z0], dtype=np.float32),
        )
    raise ValueError(f"unknown face {face}")


def write_triangle(handle, normal: np.ndarray, vertices: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    handle.write(struct.pack("<3f", *normal))
    for vertex in vertices:
        handle.write(struct.pack("<3f", *vertex))
    handle.write(struct.pack("<H", 0))


def write_binary_stl(path: Path, volume: np.ndarray, target_extents: np.ndarray) -> int:
    masks = face_masks(volume)
    facet_count = int(sum(mask.sum() for mask in masks.values()) * 2)
    if facet_count == 0:
        raise ValueError("reconstruction is empty; no STL facets were generated")

    filled = np.argwhere(volume)
    bbox_min = filled.min(axis=0).astype(np.float32)
    bbox_max = (filled.max(axis=0) + 1).astype(np.float32)
    center = 0.5 * (bbox_min + bbox_max)
    extents = np.maximum(bbox_max - bbox_min, 1.0)
    axis_steps = target_extents / extents
    header = b"Generated by codex_for_cam_gear".ljust(80, b"\0")
    normals = {
        "x-": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        "x+": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "y-": np.array([0.0, -1.0, 0.0], dtype=np.float32),
        "y+": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "z-": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "z+": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }

    with path.open("wb") as handle:
        handle.write(header)
        handle.write(struct.pack("<I", facet_count))

        for face, mask in masks.items():
            for ix, iy, iz in np.argwhere(mask):
                x0 = (ix - center[0]) * axis_steps[0]
                x1 = x0 + axis_steps[0]
                y0 = (iy - center[1]) * axis_steps[1]
                y1 = y0 + axis_steps[1]
                z0 = (iz - center[2]) * axis_steps[2]
                z1 = z0 + axis_steps[2]
                v0, v1, v2, v3 = quad_vertices(face, x0, x1, y0, y1, z0, z1)
                write_triangle(handle, normals[face], (v0, v1, v2))
                write_triangle(handle, normals[face], (v0, v2, v3))

    return facet_count


def reconstruct(input_path: Path, output_path: Path, rows: int, cols: int, threshold: int, resolution: int, outer_radius: float) -> tuple[int, int, int]:
    atlas = load_atlas(input_path)
    cells = split_cells(atlas, rows=rows, cols=cols, threshold=threshold)
    if not cells:
        raise ValueError("no occupied cells were found in the atlas")

    scale_px = estimate_scale_px(cells)
    target_extents = estimate_target_extents(cells, outer_radius=outer_radius)
    views = build_views(cells, scale_px=scale_px)
    volume = carve_visual_hull(views, resolution=resolution)
    volume = keep_largest_component(volume)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    facets = write_binary_stl(output_path, volume=volume, target_extents=target_extents)
    return len(views), int(volume.sum()), facets


def main() -> None:
    args = parse_args()
    view_count, filled_voxels, facet_count = reconstruct(
        input_path=args.input,
        output_path=args.output,
        rows=args.rows,
        cols=args.cols,
        threshold=args.threshold,
        resolution=args.resolution,
        outer_radius=args.outer_radius,
    )
    print(f"views: {view_count}")
    print(f"filled_voxels: {filled_voxels}")
    print(f"facets: {facet_count}")
    print(f"stl: {args.output}")


if __name__ == "__main__":
    main()
