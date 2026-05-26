import os 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from PIL import Image
from scipy.ndimage import label, center_of_mass

def sobel_filter(mask_2d):
    Kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)
    Ky = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    h, w = mask_2d.shape 
    Gx = np.zeros((h - 2, w - 2), dtype=np.float32)
    Gy = np.zeros((h - 2, w - 2), dtype=np.float32)

    for i in range(3):
        for j in range(3):
            Gx += mask_2d[i : h - 2 + i, j : w - 2 + j] * Kx[i, j]
            Gy += mask_2d[i : h - 2 + i, j : w - 2 + j] * Ky[i, j]
    
    magnitude = np.sqrt(Gx**2 + Gy**2)
    if magnitude.max() > 0:
        magnitude = (magnitude / magnitude.max()) * 255
    return magnitude.astype(np.uint8)

img_path = '/Users/dayeven/Desktop/nbd.jpg'
img = Image.open(img_path).convert("RGB")
img_np = np.array(img)

binary_mask = ((img_np[:, :, 0] > 170) &
               (img_np[:, :, 1] > 170) &
               (img_np[:, :, 2] > 170)).astype(np.uint8)

labeled_mask, num_features = label(binary_mask)

if num_features > 0:
    areas = np.bincount(labeled_mask.ravel())
    min_area_px = 50
    noise_idx = np.where(areas < min_area_px)[0]

    binary_mask, num_features = label(binary_mask)

edges = sobel_filter(binary_mask)

cloud_status = []
if num_features > 0:
    final_areas = np.bincount(labeled_mask.ravel())
    centers = center_of_mass(binary_mask, labeled_mask, range(1, num_features+1))

    for idx in range(1, num_features + 1):
        cy, cx = centers[idx - 1]
        cloud_status.append({
            "cloud_id": idx,
            "area_px": final_areas,
            "center_x": int(cx),
            "center_y": int(cy)
        })

df_clouds = pd.DataFrame(cloud_status)

print(f"Banners found: {num_features}")
if not df_clouds.empty:
    print(df_clouds.to_string(index=False))

contour_visual = np.zeros_like(img_np)
if num_features > 0:
    colors = np.random.randint(50, 255, size=(num_features + 1, 3))
    colors[0] = [0, 0, 0]
    contour_visual = colors[labeled_mask]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(img)
axes[0].set_title("Original")
axes[0].axis("off")

axes[1].imshow(edges, cmap="gray")
axes[1].set_title("Contour lines")
axes[1].axis("off")

axes[2].imshow(contour_visual)
axes[2].set_title(f"Detected clouds: {num_features}")
axes[2].axis("off")

if not df_clouds.empty:
    for _, row in df_clouds.iterrows():
        axes[2].plot(row['center_x'], row['center_y'], 'ro', markersize=4)

plt.tight_layout()
plt.show()

               
               


