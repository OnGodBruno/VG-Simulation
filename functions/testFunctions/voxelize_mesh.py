"""
Voxelize an STL mesh at CT volume resolution using slice-by-slice rasterization.

Memory-efficient: only one 2D slice is in memory at a time, output is written
to a memory-mapped file. Post-processes with Gaussian smoothing to produce
anti-aliased grayscale boundaries (much faster than supersampling).

Usage:
    python voxelize_mesh.py \
        --stl_path <path.stl> \
        --output_path <output.raw> \
        --nx 1355 --ny 1256 --nz 1317 \
        --voxel_size 0.006248 \
        --origin_x -4.2259 --origin_y -3.9498 --origin_z -4.1140 \
        --smooth 0.7
"""
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
import trimesh
import argparse
from tqdm import tqdm
from scipy.ndimage import gaussian_filter


def voxelize_slice(mesh, z_phys, nx, ny, voxel_size, origin):
    """
    Voxelize a single Z-slice: section the mesh, get filled polygons,
    rasterize to a (ny, nx) uint8 array (binary: 0 or 255).
    """
    try:
        section = mesh.section(
            plane_origin=[0, 0, z_phys],
            plane_normal=[0, 0, 1]
        )
    except Exception:
        return np.zeros((ny, nx), dtype=np.uint8)

    if section is None:
        return np.zeros((ny, nx), dtype=np.uint8)

    try:
        slice_2d, to_3d = section.to_planar()
    except Exception:
        return np.zeros((ny, nx), dtype=np.uint8)

    try:
        polygons = slice_2d.polygons_full
    except Exception:
        return np.zeros((ny, nx), dtype=np.uint8)

    if len(polygons) == 0:
        return np.zeros((ny, nx), dtype=np.uint8)

    img = Image.new('L', (nx, ny), 0)
    draw = ImageDraw.Draw(img)

    for polygon in polygons:
        coords_2d = np.array(polygon.exterior.coords)
        coords_3d = trimesh.transformations.transform_points(
            np.column_stack((coords_2d, np.zeros(len(coords_2d)))),
            to_3d
        )
        px_x = (coords_3d[:, 0] - origin[0]) / voxel_size
        px_y = (coords_3d[:, 1] - origin[1]) / voxel_size
        pts = list(zip(px_x.astype(int), px_y.astype(int)))
        if len(pts) >= 3:
            draw.polygon(pts, fill=255)

        for interior in polygon.interiors:
            coords_2d = np.array(interior.coords)
            coords_3d = trimesh.transformations.transform_points(
                np.column_stack((coords_2d, np.zeros(len(coords_2d)))),
                to_3d
            )
            px_x = (coords_3d[:, 0] - origin[0]) / voxel_size
            px_y = (coords_3d[:, 1] - origin[1]) / voxel_size
            pts = list(zip(px_x.astype(int), px_y.astype(int)))
            if len(pts) >= 3:
                draw.polygon(pts, fill=0)

    return np.array(img)


def main():
    parser = argparse.ArgumentParser(
        description="Voxelize STL mesh at CT volume resolution (memory-efficient)"
    )
    parser.add_argument("--stl_path", required=True, help="Path to .stl mesh")
    parser.add_argument("--output_path", required=True, help="Output .raw file path")
    parser.add_argument("--nx", type=int, required=True, help="X dimension")
    parser.add_argument("--ny", type=int, required=True, help="Y dimension")
    parser.add_argument("--nz", type=int, required=True, help="Z dimension")
    parser.add_argument("--voxel_size", type=float, required=True, help="Voxel size (isotropic)")
    parser.add_argument("--origin_x", type=float, required=True, help="Origin X coordinate")
    parser.add_argument("--origin_y", type=float, required=True, help="Origin Y coordinate")
    parser.add_argument("--origin_z", type=float, required=True, help="Origin Z coordinate")
    parser.add_argument("--smooth", type=float, default=0.7,
                        help="Gaussian sigma for boundary smoothing (0 = binary, default: 0.7)")

    args = parser.parse_args()

    origin = np.array([args.origin_x, args.origin_y, args.origin_z])
    stl_path = Path(args.stl_path)
    output_path = Path(args.output_path)

    if not stl_path.exists():
        print(f"Error: STL file not found: {stl_path}")
        return 1

    print("=" * 60)
    print("Mesh Voxelization (slice-by-slice)")
    print("=" * 60)
    print(f"STL: {stl_path}")
    print(f"Output: {output_path}")
    print(f"Dimensions (XYZ): {args.nx} x {args.ny} x {args.nz}")
    print(f"Voxel size: {args.voxel_size}")
    print(f"Origin: [{origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}]")
    print(f"Smooth sigma: {args.smooth}")

    total_voxels = args.nx * args.ny * args.nz
    output_size_gb = total_voxels / 1e9
    print(f"Output size: {output_size_gb:.2f} GB")

    # Load mesh
    print("\nLoading STL mesh...")
    mesh = trimesh.load(str(stl_path), force='mesh', process=False)
    print(f"  {len(mesh.faces):,} faces, {len(mesh.vertices):,} vertices")

    # Determine Z-range where mesh exists
    stl_z_min, stl_z_max = mesh.bounds[0][2], mesh.bounds[1][2]
    z_start = max(0, int((stl_z_min - origin[2]) / args.voxel_size))
    z_end = min(args.nz, int((stl_z_max - origin[2]) / args.voxel_size) + 2)
    print(f"  Mesh Z-range: [{stl_z_min:.4f}, {stl_z_max:.4f}]")
    print(f"  Active Z-slices: {z_start} to {z_end - 1} ({z_end - z_start} of {args.nz})")

    # Create output memmap (initialized to zero)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.memmap(
        str(output_path), dtype=np.uint8, mode='w+',
        shape=(args.nz, args.ny, args.nx)
    )

    # Phase 1: Binary voxelization
    print(f"\nPhase 1: Voxelizing {z_end - z_start} Z-slices (binary)...")
    filled_voxels = 0

    for z_idx in tqdm(range(z_start, z_end), desc="Voxelizing"):
        z_phys = origin[2] + (z_idx + 0.5) * args.voxel_size

        slice_data = voxelize_slice(
            mesh, z_phys, args.nx, args.ny, args.voxel_size, origin
        )
        output[z_idx, :, :] = slice_data
        filled_voxels += np.sum(slice_data > 0)

    output.flush()

    fill_pct = 100.0 * filled_voxels / total_voxels
    print(f"  Filled voxels: {filled_voxels:,} ({fill_pct:.1f}%)")

    # Phase 2: Gaussian smoothing for anti-aliased boundaries
    if args.smooth > 0:
        print(f"\nPhase 2: Smoothing boundaries (sigma={args.smooth})...")
        sigma = args.smooth

        for z_idx in tqdm(range(args.nz), desc="Smoothing"):
            slice_f = output[z_idx, :, :].astype(np.float32)
            smoothed = gaussian_filter(slice_f, sigma=sigma)
            output[z_idx, :, :] = np.clip(smoothed, 0, 255).astype(np.uint8)

        output.flush()
        print("  Smoothing done.")

    del output

    print(f"\nDone!")
    print(f"  Output: {output_path} ({output_size_gb:.2f} GB)")
    return 0


if __name__ == "__main__":
    exit(main())
