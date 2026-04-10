import os
import numpy as np
import pandas as pd
from skimage import io, color, filters, morphology, measure
from skimage.segmentation import clear_border
from scipy import ndimage
from PIL import Image

# ================== CONFIGURATION ==================
RAW_IMAGES_DIR = "dataset\\raw"
OUTPUT_DIR = "dataset\\processed_grains"
CSV_FILE = "data\\rice_grain_metadata.csv"

VARIETY_NAME = "Saila"
MM_PER_PIXEL = 0.02   # Fixed scale assumption
MIN_GRAIN_AREA = 1600   # noise filter
# ===================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_grain_data = []

image_files = sorted([
    f for f in os.listdir(RAW_IMAGES_DIR)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
])

print(f"Found {len(image_files)} images")

for img_index, img_name in enumerate(image_files, start=1):
    print(f"\nProcessing {img_name}")

    img_path = os.path.join(RAW_IMAGES_DIR, img_name)
    img = io.imread(img_path)

    if img.ndim == 2:
        img = color.gray2rgb(img)

    gray = color.rgb2gray(img)

    # ---- SEGMENTATION ----
    thresh = filters.threshold_otsu(gray)
    binary = gray > thresh

    binary = morphology.remove_small_objects(binary, MIN_GRAIN_AREA)
    binary = ndimage.binary_fill_holes(binary)
    binary = morphology.binary_opening(binary, morphology.disk(3))
    binary = morphology.binary_closing(binary, morphology.disk(3))

    labeled = measure.label(binary)
    regions = measure.regionprops(labeled, intensity_image=gray)

    grain_count = 0

    for region in regions:
        if region.area < MIN_GRAIN_AREA:
            continue

        grain_count += 1

        minr, minc, maxr, maxc = region.bbox
        grain_crop = img[minr:maxr, minc:maxc]

        # Orientation & rotation
        orientation_deg = np.degrees(region.orientation)
        rotation_angle = -orientation_deg
        if abs(rotation_angle) > 90:
            rotation_angle += 180

        grain_pil = Image.fromarray(grain_crop)
        rotated_grain = grain_pil.rotate(rotation_angle, expand=True, fillcolor=(255,255,255))

        # Dimensions (mm)
        height_mm = region.major_axis_length * MM_PER_PIXEL
        width_mm = region.minor_axis_length * MM_PER_PIXEL

        # Average color
        mask = region.image
        grain_pixels = grain_crop[:mask.shape[0], :mask.shape[1]][mask]
        avg_color = np.mean(grain_pixels, axis=0)

        # Save grain image
        grain_filename = f"Saila_Image_{img_index:03d}_Grain_{grain_count:03d}.jpg"
        grain_path = os.path.join(OUTPUT_DIR, grain_filename)
        rotated_grain.save(grain_path)

        # Save metadata
        all_grain_data.append({
            "Grain Image Name": grain_filename,
            "Variety Name": VARIETY_NAME,
            "Height (mm)": round(height_mm, 2),
            "Width (mm)": round(width_mm, 2),
            "Average R": round(avg_color[0], 2),
            "Average G": round(avg_color[1], 2),
            "Average B": round(avg_color[2], 2),
            "Area (pixels)": region.area,
            "Orientation (degrees)": round(orientation_deg, 2)
        })

    print(f"Extracted {grain_count} grains")

# ---- SAVE CSV ----
df = pd.DataFrame(all_grain_data)
df.to_csv(CSV_FILE, index=False)

print("\n============================")
print("PROCESSING COMPLETE")
print(f"Total grains: {len(all_grain_data)}")
print(f"CSV saved as {CSV_FILE}")
print("============================")
