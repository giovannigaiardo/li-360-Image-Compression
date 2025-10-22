import glob
import os
import subprocess
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

from metrics import WSPSNR

input_folder = "./original_images_resized_grayscale"  # folder with BMP images
output_folder = "./jxl_test"
Path(output_folder).mkdir(exist_ok=True)

qualities = [10, 30, 50, 70, 90, 110]  # Quality settings for JXL
results = []

for img_path in glob.glob(f"{input_folder}/*.bmp"):
    img_name = Path(img_path).stem
    original = iio.imread(img_path)
    if original.ndim == 2:  # grayscale image
        original = np.stack([original, original, original], axis=-1)
    original_size = os.path.getsize(img_path)

    for q in qualities:
        compressed = f"{output_folder}/{img_name}_q{q}.jxl"
        reconstructed = f"{output_folder}/{img_name}_q{q}.png"

        # Encode
        subprocess.run(["cjxl", img_path, compressed, "-q", str(q)], check=True)
        compressed_size = os.path.getsize(compressed)

        # Decode
        subprocess.run(["djxl", compressed, reconstructed], check=True)
        recon = iio.imread(reconstructed)

        # Compute PSNR
        psnr_val = WSPSNR(original, recon, data_range=255)

        bpp = (compressed_size * 8) / (original.shape[0] * original.shape[1])
        results.append((img_name, q, bpp, psnr_val))
        print(f"{img_name} Q={q}: BPP={bpp:.4f}, WS-PSNR={psnr_val:.2f} dB")

# Save results as CSV for later plotting
import pandas as pd

df = pd.DataFrame(results, columns=["image", "quality", "bpp", "ws-psnr"])
df.to_csv("rd_results_jxl.csv", index=False)
