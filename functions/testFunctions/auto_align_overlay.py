"""
Automatic CT-STL alignment and overlay generation.

Computes alignment parameters (voxel_size, origin) automatically by matching
the CT object's bounding box (via Otsu thresholding) to the STL mesh's
bounding box. Then generates overlay images with STL contours on CT slices.

Usage:
    python auto_align_overlay.py \
        --raw_path <path.raw> \
        --stl_path <path.stl> \
        --nx 1355 --ny 1256 --nz 1317 \
        --dtype uint16 \
        --output_dir <output_dir>
"""
import numpy as np
from scipy import ndimage
from pathlib import Path
from PIL import Image, ImageDraw
import trimesh
import argparse
from tqdm import tqdm


# --- Dtype helpers ---

DTYPE_MAP = {
    "uint8": "<u1",
    "uint16": "<u2",
    "float32": "<f4",
}


def np_dtype(dtype_str):
    return DTYPE_MAP.get(dtype_str, dtype_str)


# --- Background threshold detection ---

def compute_background_threshold(data):
    """
    Find the threshold that separates background (air) from any object material.

    CT volumes typically have a large background peak at low values and object
    material at higher values. This finds the first valley after the background
    peak, which is much more appropriate for bounding-box detection than Otsu
    (which tends to split within the object itself).
    """
    data_min = float(data.min())
    data_max = float(data.max())
    if data_max == data_min:
        return data_min

    # Use 512 bins for finer resolution in finding the valley
    hist, bin_edges = np.histogram(data.flatten(), bins=512, range=(data_min, data_max))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Smooth histogram to avoid noise-induced local minima
    from scipy.ndimage import uniform_filter1d
    hist_smooth = uniform_filter1d(hist.astype(float), size=7)

    # Find the background peak (should be in the first ~25% of bins)
    search_end = len(hist_smooth) // 4
    bg_peak_idx = np.argmax(hist_smooth[:search_end])

    # Find the first valley after the background peak
    # Walk forward from the peak until we find a local minimum
    min_val = hist_smooth[bg_peak_idx]
    min_idx = bg_peak_idx
    for i in range(bg_peak_idx + 1, len(hist_smooth) - 1):
        if hist_smooth[i] < min_val:
            min_val = hist_smooth[i]
            min_idx = i
        # Stop if we've gone past the valley (histogram starts rising again significantly)
        if hist_smooth[i] > min_val * 3 and i > min_idx + 5:
            break

    threshold = bin_centers[min_idx]
    return threshold


# --- Object bounding box detection ---

def find_object_bbox(raw_path, nz, ny, nx, dtype, threshold=None, step=4):
    """
    Find the object bounding box in voxel coordinates.

    Subsamples the volume, applies Otsu thresholding, morphological cleaning,
    and returns the bounding box of the largest connected component.

    Returns: dict with keys 'min' and 'max', each [x, y, z] in full-res voxels.
    """
    data = np.memmap(raw_path, dtype=dtype, mode='r', shape=(nz, ny, nx))

    # Subsample
    sub = np.array(data[::step, ::step, ::step])
    snz, sny, snx = sub.shape
    print(f"  Subsampled volume: {snx} x {sny} x {snz} (step={step})")

    # Threshold
    if threshold is None:
        threshold = compute_background_threshold(sub)
    print(f"  Background threshold: {threshold:.1f}")

    binary = sub > threshold
    frac = np.sum(binary) / binary.size
    print(f"  Thresholded: {frac * 100:.1f}% material")

    if frac < 0.01:
        print("  WARNING: Less than 1% material - threshold may be too high")
    elif frac > 0.90:
        print("  WARNING: More than 90% material - threshold may be too low")

    # Morphological opening to remove noise
    struct = ndimage.generate_binary_structure(3, 1)
    binary = ndimage.binary_opening(binary, structure=struct, iterations=2)

    # Find largest connected component
    labels, n_labels = ndimage.label(binary)
    if n_labels == 0:
        raise RuntimeError("No object found after thresholding!")

    component_sizes = ndimage.sum(binary, labels, range(1, n_labels + 1))
    largest = np.argmax(component_sizes) + 1
    print(f"  Found {n_labels} components, largest has {int(component_sizes[largest-1]):,} voxels")

    mask = labels == largest

    # Bounding box in subsampled coords
    coords = np.argwhere(mask)  # each row is (z, y, x)
    sub_min = coords.min(axis=0)  # (z_min, y_min, x_min)
    sub_max = coords.max(axis=0)

    # Scale back to full resolution, keeping ZYX order
    full_min_zyx = sub_min * step
    full_max_zyx = sub_max * step + (step - 1)  # inclusive upper bound

    # Clamp to volume bounds
    full_max_zyx = np.minimum(full_max_zyx, np.array([nz - 1, ny - 1, nx - 1]))

    # Convert ZYX -> XYZ
    bbox_min_xyz = np.array([full_min_zyx[2], full_min_zyx[1], full_min_zyx[0]])
    bbox_max_xyz = np.array([full_max_zyx[2], full_max_zyx[1], full_max_zyx[0]])

    # Check if bbox touches volume edges (clipped axes are unreliable for voxel_size)
    edge_labels = ['X', 'Y', 'Z']
    vol_dims = [nx, ny, nz]
    clipped = [False, False, False]
    for i in range(3):
        if bbox_min_xyz[i] <= step:
            print(f"  WARNING: Object touches {edge_labels[i]}-min edge (may be clipped)")
            clipped[i] = True
        if bbox_max_xyz[i] >= vol_dims[i] - step - 1:
            print(f"  WARNING: Object touches {edge_labels[i]}-max edge (may be clipped)")
            clipped[i] = True

    del data
    return {'min': bbox_min_xyz, 'max': bbox_max_xyz, 'clipped': clipped}


# --- Alignment computation ---

def compute_alignment(stl_bounds, ct_bbox, nx, ny, nz):
    """
    Compute voxel_size and origin from STL bounds and CT object bounding box.

    stl_bounds: (2, 3) array [[xmin,ymin,zmin], [xmax,ymax,zmax]]
    ct_bbox: dict with 'min' and 'max', each [x, y, z] in voxel coords
             plus 'clipped': [bool, bool, bool] for X, Y, Z

    Returns: (voxel_size, origin) where origin is [ox, oy, oz]
    """
    stl_min = stl_bounds[0]
    stl_max = stl_bounds[1]
    stl_extent = stl_max - stl_min

    ct_min = ct_bbox['min'].astype(float)
    ct_max = ct_bbox['max'].astype(float)
    ct_extent = ct_max - ct_min
    clipped = ct_bbox.get('clipped', [False, False, False])

    # Per-axis voxel size
    per_axis_vs = stl_extent / ct_extent
    labels = ['X', 'Y', 'Z']
    print(f"\n  Per-axis voxel sizes:")
    for i in range(3):
        marker = " (CLIPPED)" if clipped[i] else ""
        print(f"    {labels[i]}: {per_axis_vs[i]:.6f}{marker}")

    # Use only unclipped axes for voxel_size averaging
    unclipped = [i for i in range(3) if not clipped[i]]
    if len(unclipped) == 0:
        print("  WARNING: All axes clipped, using all for average")
        unclipped = [0, 1, 2]

    reliable_vs = per_axis_vs[unclipped]
    mean_vs = np.mean(reliable_vs)
    max_dev = np.max(np.abs(reliable_vs - mean_vs) / mean_vs)

    if len(unclipped) < 3:
        excluded = [labels[i] for i in range(3) if clipped[i]]
        print(f"  Excluding clipped axes ({', '.join(excluded)}) from voxel_size average")

    if max_dev > 0.05:
        print(f"  WARNING: Voxel sizes differ by up to {max_dev*100:.1f}% - may indicate anisotropy or bbox inaccuracy")
    else:
        print(f"  Isotropy check (unclipped axes): max deviation {max_dev*100:.1f}% (OK)")

    voxel_size = mean_vs

    # Origin: physical coordinate at voxel (0,0,0)
    # For clipped axes, use the STL center vs CT center to estimate origin
    origin = np.zeros(3)
    for i in range(3):
        if not clipped[i]:
            # Standard: origin = stl_min - ct_voxel_min * voxel_size
            origin[i] = stl_min[i] - ct_min[i] * voxel_size
        else:
            # Clipped: align centers instead
            stl_center = (stl_min[i] + stl_max[i]) / 2.0
            vol_dim = [nx, ny, nz][i]
            ct_center_voxel = vol_dim / 2.0
            origin[i] = stl_center - ct_center_voxel * voxel_size
            print(f"  {labels[i]}-axis clipped: using center alignment for origin")

    return voxel_size, origin


# --- Normalization ---

def compute_global_normalization(raw_path, nz, ny, nx, dtype='<u2', n_samples=9):
    """Compute global p1/p99 normalization range by sampling slices."""
    data = np.memmap(raw_path, dtype=dtype, mode='r', shape=(nz, ny, nx))

    samples = []
    for axis in range(3):
        dim = data.shape[axis]
        for pct in [0, 50, 90]:
            idx = min(int(dim * pct / 100), dim - 1)
            if axis == 0:
                sl = data[idx, :, :]
            elif axis == 1:
                sl = data[:, idx, :]
            else:
                sl = data[:, :, idx]

            flat = sl.flatten()
            if len(flat) > 100000:
                flat = np.random.choice(flat, 100000, replace=False)
            samples.extend(flat)

    samples = np.array(samples, dtype=np.float32)
    p1, p99 = np.percentile(samples, [1, 99])

    del data
    print(f"  Global normalization range: [{p1:.0f}, {p99:.0f}]")
    return p1, p99


# --- Slice extraction ---

def extract_slice_as_image(data, axis, idx, p1, p99):
    """Extract a 2D slice, normalize to uint8, return as RGB PIL Image."""
    if axis == 0:
        slice_2d = data[idx, :, :]
    elif axis == 1:
        slice_2d = data[:, idx, :]
    else:
        slice_2d = data[:, :, idx]

    slice_arr = np.array(slice_2d, dtype=np.float32)

    if p99 > p1:
        slice_arr = np.clip((slice_arr - p1) / (p99 - p1), 0, 1)
    else:
        slice_arr = np.zeros_like(slice_arr)

    img_arr = (slice_arr * 255).astype(np.uint8)
    return Image.fromarray(img_arr).convert('RGB')


# --- STL contour slicing ---

def slice_mesh_contours(mesh, axis, physical_coord, img_size, voxel_size, vol_origin):
    """Slice mesh at a physical coordinate and return RGBA contour overlay."""
    plane_origin = [0.0, 0.0, 0.0]
    plane_origin[axis] = physical_coord
    plane_normal = [0.0, 0.0, 0.0]
    plane_normal[axis] = 1.0

    try:
        section = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
    except Exception:
        return None
    if section is None:
        return None

    try:
        slice_2d, to_3d = section.to_planar()
    except Exception:
        return None
    if len(slice_2d.entities) == 0:
        return None

    if axis == 0:
        col_axis, row_axis = 1, 2
    elif axis == 1:
        col_axis, row_axis = 0, 2
    else:
        col_axis, row_axis = 0, 1

    img_w, img_h = img_size
    contour_img = Image.new('RGBA', (img_w, img_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(contour_img)

    for entity in slice_2d.entities:
        if not hasattr(entity, 'points'):
            continue
        try:
            discrete = entity.discrete(slice_2d.vertices)
        except Exception:
            continue
        if len(discrete) < 2:
            continue

        discrete_3d = trimesh.transformations.transform_points(
            np.column_stack((discrete, np.zeros(len(discrete)))),
            to_3d
        )

        cols_px = (discrete_3d[:, col_axis] - vol_origin[col_axis]) / voxel_size
        rows_px = (discrete_3d[:, row_axis] - vol_origin[row_axis]) / voxel_size

        cols_px = np.clip(cols_px.astype(int), 0, img_w - 1)
        rows_px = np.clip(rows_px.astype(int), 0, img_h - 1)

        pts = list(zip(cols_px, rows_px))
        if len(pts) >= 2:
            draw.line(pts, fill=(255, 0, 0, 255), width=2)

    return contour_img


# --- Overlay generation ---

def generate_overlays(raw_path, stl_path, nz, ny, nx, dtype, voxel_size, origin, output_dir):
    """Generate overlay images for all axes at 0%, 10%, ..., 90%."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nLoading STL mesh...")
    mesh = trimesh.load(stl_path, force='mesh', process=False)
    print(f"  {len(mesh.faces)} faces")

    print("Computing global normalization...")
    p1, p99 = compute_global_normalization(raw_path, nz, ny, nx, dtype)

    data = np.memmap(raw_path, dtype=dtype, mode='r', shape=(nz, ny, nx))

    vol_origin = np.array(origin)

    # axis_idx: 0=Z (memory axis 0), 1=Y (memory axis 1), 2=X (memory axis 2)
    # stl_axis: the physical axis index (X=0, Y=1, Z=2)
    axis_info = [
        ('Z', 0, 2, nz),  # (label, memory_axis, stl_axis, n_voxels)
        ('Y', 1, 1, ny),
        ('X', 2, 0, nx),
    ]

    percentages = list(range(0, 100, 10))
    total = len(axis_info) * len(percentages)

    print(f"\nGenerating {total} overlay images...")
    with tqdm(total=total, desc="Overlays") as pbar:
        for axis_name, mem_axis, stl_axis, n_voxels in axis_info:
            for pct in percentages:
                idx = min(int(n_voxels * pct / 100), n_voxels - 1)

                # Physical coordinate at this voxel index
                physical_coord = vol_origin[stl_axis] + (idx + 0.5) * voxel_size

                # Extract CT slice
                ct_img = extract_slice_as_image(data, mem_axis, idx, p1, p99)
                img_w, img_h = ct_img.size

                # Slice STL
                contour_img = slice_mesh_contours(
                    mesh, stl_axis, physical_coord, (img_w, img_h),
                    voxel_size, vol_origin
                )

                if contour_img is not None:
                    ct_img.paste(contour_img, (0, 0), contour_img)

                out_path = output_dir / f"overlay_axis{axis_name}_pct{pct:02d}.png"
                ct_img.save(out_path)
                pbar.update(1)

    del data
    print(f"Saved to {output_dir}")


# --- Parameter saving ---

def save_params(output_dir, voxel_size, origin, ct_bbox, stl_bounds):
    """Write computed alignment parameters to a text file."""
    path = Path(output_dir) / "auto_align_params.txt"
    stl_min, stl_max = stl_bounds[0], stl_bounds[1]
    stl_extent = stl_max - stl_min

    with open(path, 'w') as f:
        f.write("# Auto-computed CT-STL alignment parameters\n\n")
        f.write(f"voxel_size: {voxel_size:.6f}\n\n")
        f.write(f"origin_x: {origin[0]:.4f}\n")
        f.write(f"origin_y: {origin[1]:.4f}\n")
        f.write(f"origin_z: {origin[2]:.4f}\n\n")
        f.write("# STL bounding box\n")
        f.write(f"stl_min: [{stl_min[0]:.4f}, {stl_min[1]:.4f}, {stl_min[2]:.4f}]\n")
        f.write(f"stl_max: [{stl_max[0]:.4f}, {stl_max[1]:.4f}, {stl_max[2]:.4f}]\n")
        f.write(f"stl_extent: [{stl_extent[0]:.4f}, {stl_extent[1]:.4f}, {stl_extent[2]:.4f}]\n\n")
        f.write("# CT object bounding box (voxels, XYZ)\n")
        f.write(f"ct_bbox_min: [{ct_bbox['min'][0]}, {ct_bbox['min'][1]}, {ct_bbox['min'][2]}]\n")
        f.write(f"ct_bbox_max: [{ct_bbox['max'][0]}, {ct_bbox['max'][1]}, {ct_bbox['max'][2]}]\n")

    print(f"\nParameters saved to {path}")


# --- Main ---

def main():
    parser = argparse.ArgumentParser(
        description="Automatic CT-STL alignment and overlay generation"
    )
    parser.add_argument("--raw_path", required=True, help="Path to .raw CT volume")
    parser.add_argument("--stl_path", required=True, help="Path to .stl mesh")
    parser.add_argument("--nx", type=int, required=True, help="X dimension (fastest)")
    parser.add_argument("--ny", type=int, required=True, help="Y dimension")
    parser.add_argument("--nz", type=int, required=True, help="Z dimension (slowest)")
    parser.add_argument("--dtype", default="uint16", choices=["uint8", "uint16", "float32"])
    parser.add_argument("--output_dir", default="auto_align_output", help="Output directory")
    parser.add_argument("--threshold", type=float, default=None, help="Manual threshold override")
    parser.add_argument("--subsample_step", type=int, default=4, help="Subsample step for bbox detection")

    args = parser.parse_args()

    dtype = np_dtype(args.dtype)
    raw_path = Path(args.raw_path)
    stl_path = Path(args.stl_path)
    output_dir = Path(args.output_dir)

    # Validate inputs
    if not raw_path.exists():
        print(f"Error: Raw file not found: {raw_path}")
        return 1
    if not stl_path.exists():
        print(f"Error: STL file not found: {stl_path}")
        return 1

    expected_bytes = args.nx * args.ny * args.nz * np.dtype(dtype).itemsize
    actual_bytes = raw_path.stat().st_size
    if expected_bytes != actual_bytes:
        print(f"Error: File size mismatch!")
        print(f"  Expected: {expected_bytes:,} bytes ({args.nx} x {args.ny} x {args.nz} x {np.dtype(dtype).itemsize})")
        print(f"  Actual:   {actual_bytes:,} bytes")
        return 1

    print("=" * 60)
    print("Automatic CT-STL Alignment")
    print("=" * 60)
    print(f"Raw: {raw_path}")
    print(f"STL: {stl_path}")
    print(f"Dimensions (XYZ): {args.nx} x {args.ny} x {args.nz}")
    print(f"Dtype: {args.dtype}")

    # Step 1: Find object bounding box in CT
    print(f"\n--- Step 1: Finding object bounding box ---")
    ct_bbox = find_object_bbox(
        str(raw_path), args.nz, args.ny, args.nx, dtype,
        threshold=args.threshold, step=args.subsample_step
    )
    print(f"  CT object bbox (XYZ voxels):")
    print(f"    min: [{ct_bbox['min'][0]}, {ct_bbox['min'][1]}, {ct_bbox['min'][2]}]")
    print(f"    max: [{ct_bbox['max'][0]}, {ct_bbox['max'][1]}, {ct_bbox['max'][2]}]")
    ct_extent = ct_bbox['max'] - ct_bbox['min']
    print(f"    extent: [{ct_extent[0]}, {ct_extent[1]}, {ct_extent[2]}]")

    # Step 2: Get STL bounding box
    print(f"\n--- Step 2: Loading STL mesh ---")
    mesh = trimesh.load(str(stl_path), force='mesh', process=False)
    stl_bounds = mesh.bounds  # (2, 3): [[xmin,ymin,zmin], [xmax,ymax,zmax]]
    stl_extent = stl_bounds[1] - stl_bounds[0]
    print(f"  STL bounds (XYZ):")
    print(f"    min: [{stl_bounds[0][0]:.4f}, {stl_bounds[0][1]:.4f}, {stl_bounds[0][2]:.4f}]")
    print(f"    max: [{stl_bounds[1][0]:.4f}, {stl_bounds[1][1]:.4f}, {stl_bounds[1][2]:.4f}]")
    print(f"    extent: [{stl_extent[0]:.4f}, {stl_extent[1]:.4f}, {stl_extent[2]:.4f}]")
    del mesh  # will be reloaded by generate_overlays

    # Step 3: Compute alignment
    print(f"\n--- Step 3: Computing alignment parameters ---")
    voxel_size, origin = compute_alignment(stl_bounds, ct_bbox, args.nx, args.ny, args.nz)
    print(f"\n  RESULT:")
    print(f"    voxel_size = {voxel_size:.6f}")
    print(f"    origin     = [{origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}]")

    # Step 4: Generate overlays
    print(f"\n--- Step 4: Generating overlay images ---")
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_overlays(
        str(raw_path), str(stl_path), args.nz, args.ny, args.nx,
        dtype, voxel_size, origin, output_dir
    )

    # Step 5: Save parameters
    save_params(output_dir, voxel_size, origin, ct_bbox, stl_bounds)

    print("\n" + "=" * 60)
    print("Done!")
    print(f"  voxel_size = {voxel_size:.6f}")
    print(f"  origin     = [{origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}]")
    print(f"  Output     = {output_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    exit(main())
