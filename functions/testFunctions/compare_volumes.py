"""Compare CT volume slices with voxelized STL mesh slices side-by-side."""
import numpy as np
from PIL import Image
from pathlib import Path

# Paths (relative to this script's location)
script_dir = Path(__file__).parent
base_dir = script_dir / ".." / ".." / "Datapoints" / "stepCylinder"
ct_path = base_dir / "P00774_StepCylinder.raw"
stl_path = base_dir / "stl_voxels.raw"
output_dir = base_dir / "slices" / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

nx, ny, nz = 1355, 1256, 1317

# Memory-map both volumes
ct = np.memmap(ct_path, dtype=np.uint16, mode='r', shape=(nz, ny, nx))
stl = np.memmap(stl_path, dtype=np.uint8, mode='r', shape=(nz, ny, nx))

# Global normalization for CT (p1/p99)
sample_slices = ct[::50, ::4, ::4].flatten()
p1, p99 = np.percentile(sample_slices, [1, 99])
print(f"CT normalization: p1={p1:.0f}, p99={p99:.0f}")

def normalize_ct(slice_data):
    arr = np.clip((slice_data.astype(np.float32) - p1) / (p99 - p1) * 255, 0, 255).astype(np.uint8)
    return arr

axis_names = ['X', 'Y', 'Z']
axis_configs = [
    (0, nx, 'X'),  # axis=0 slices along X -> shape (nz, ny)
    (1, ny, 'Y'),  # axis=1 slices along Y -> shape (nz, nx)
    (2, nz, 'Z'),  # axis=2 slices along Z -> shape (ny, nx)
]

percentages = [10, 25, 50, 75, 90]

for axis, dim_size, name in axis_configs:
    for pct in percentages:
        idx = int(dim_size * pct / 100)

        # Extract slices
        if axis == 0:  # X slice
            ct_slice = ct[:, :, idx]
            stl_slice = stl[:, :, idx]
        elif axis == 1:  # Y slice
            ct_slice = ct[:, idx, :]
            stl_slice = stl[:, idx, :]
        else:  # Z slice
            ct_slice = ct[idx, :, :]
            stl_slice = stl[idx, :, :]

        # Normalize CT to uint8
        ct_img = normalize_ct(ct_slice)

        # Make CT grayscale -> RGB
        ct_rgb = np.stack([ct_img]*3, axis=-1)

        # Make STL grayscale -> RGB
        stl_rgb = np.stack([stl_slice]*3, axis=-1)

        # Side by side: CT | STL | Overlay
        # Overlay: CT with STL edges in red
        from scipy import ndimage
        stl_bool = stl_slice > 0
        # Edge detection: dilate - original
        dilated = ndimage.binary_dilation(stl_bool, iterations=1)
        edges = dilated & ~stl_bool

        overlay = ct_rgb.copy()
        overlay[edges, 0] = 255  # red
        overlay[edges, 1] = 0
        overlay[edges, 2] = 0

        # Combine: CT | STL | Overlay
        h, w = ct_img.shape
        gap = 4
        combined = np.zeros((h, w*3 + gap*2, 3), dtype=np.uint8)
        combined[:, :w] = ct_rgb
        combined[:, w+gap:2*w+gap] = stl_rgb
        combined[:, 2*w+2*gap:] = overlay

        img = Image.fromarray(combined)
        out_path = output_dir / f"{name}_slice_{pct}pct_idx{idx}.png"
        img.save(str(out_path))
        print(f"  Saved {out_path.name}")

print(f"\nAll comparisons saved to: {output_dir}")
