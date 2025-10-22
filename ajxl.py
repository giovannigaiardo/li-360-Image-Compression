import glob
import os
import subprocess
import time
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
import pandas as pd

from metrics import WSPSNR, WSSSIM

# --- Setup ---
input_folder = (
    "/home/admpdi/Projects/edgeAI/LIC_compute_efficiency/E2E_inference/ctc_dataset"
)
tmp_path = "./tmp_rgb.png"
output_folder = "./jxl_test"
Path(output_folder).mkdir(exist_ok=True)

# <-- 1. Use geomspace for a non-linear distribution of test points.
# This creates a better-looking RD curve.
distances = np.geomspace(0.8, 15.0, 15)
results = []

# <-- 2. Initialize counters for total latency and image count.
total_encode_latency = 0.0
total_decode_latency = 0.0
image_count = 0


def check_img(img):
    h, w = img.shape[:2]
    if not (h == 512 and w == 1024):
        return cv2.resize(img, (1024, 512), interpolation=cv2.INTER_CUBIC)
    else:
        return img


image_paths = glob.glob(f"{input_folder}/*.bmp")
total_operations = len(image_paths) * len(distances)

for img_path in image_paths:
    image_count += 1
    img_name = Path(img_path).stem
    original = iio.imread(img_path)
    original = check_img(original)

    iio.imwrite(tmp_path, original)
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(float)

    for d in distances:
        compressed = f"{output_folder}/{img_name}_d{d:.2f}.jxl"
        reconstructed = f"{output_folder}/{img_name}_d{d:.2f}.png"

        # Measure encoding latency
        start_encode = time.perf_counter()
        subprocess.run(["cjxl", tmp_path, compressed, "--distance", str(d)], check=True)
        end_encode = time.perf_counter()
        encode_latency = end_encode - start_encode
        total_encode_latency += encode_latency  # <-- 3. Accumulate latency

        compressed_size = os.path.getsize(compressed)

        # Measure decoding latency
        start_decode = time.perf_counter()
        subprocess.run(["djxl", compressed, reconstructed], check=True)
        end_decode = time.perf_counter()
        decode_latency = end_decode - start_decode
        total_decode_latency += decode_latency  # <-- 3. Accumulate latency

        recon = iio.imread(reconstructed)
        recon_gray = cv2.cvtColor(recon, cv2.COLOR_BGR2GRAY).astype(float)

        psnr_val = WSPSNR(original_gray, recon_gray, max=255)
        ws_ssim_val = WSSSIM(original_gray, recon_gray, K1=0.01, K2=0.03, L=255)

        bpp = (compressed_size * 8) / (original_gray.shape[0] * original_gray.shape[1])

        # We still save individual results for detailed analysis
        results.append(
            (img_name, d, bpp, psnr_val, ws_ssim_val, encode_latency, decode_latency)
        )
        print(f"Processed {img_name} @ D={d:.2f}...")


# --- Final Calculations and Output ---

# Save detailed results to CSV
df = pd.DataFrame(
    results,
    columns=[
        "image",
        "distance",
        "bpp",
        "ws-psnr",
        "ws-ssim",
        "encode_latency_s",
        "decode_latency_s",
    ],
)
df.to_csv("rd_results_jxl_final.csv", index=False)
print("\nDetailed results saved to rd_results_jxl_final.csv")

# <-- 4. Calculate and print the average overall latencies
if total_operations > 0:
    avg_encode_latency = total_encode_latency / total_operations
    avg_decode_latency = total_decode_latency / total_operations

    print("\n--- Average Codec Latency ---")
    print(f"Total images processed: {image_count}")
    print(f"Total encoding/decoding operations: {total_operations}")
    print(f"Average Encode Time: {avg_encode_latency:.6f} seconds per image")
    print(f"Average Decode Time: {avg_decode_latency:.6f} seconds per image")
