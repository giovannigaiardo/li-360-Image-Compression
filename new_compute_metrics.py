from pathlib import Path
import re
import numpy as np

# Path to your text file
log_file = Path("/workspaces/E2E_inference/logs_li_grayscale_full_ctc.txt")

# regex to catch values
psnr_pattern = re.compile(r"WS-PSNR:([\d\.]+)")
bpp_pattern = re.compile(r"bpp nosso:([\d\.]+)")

psnr_values = []
bpp_values = []

# parse the file
for line in log_file.read_text().splitlines():
    if (m := psnr_pattern.search(line)):
        psnr_values.append(float(m.group(1)))
    if (m := bpp_pattern.search(line)):
        bpp_values.append(float(m.group(1)))

# sanity check
assert len(psnr_values) == len(bpp_values), "Mismatch in counts!"

# group every 30
averages = []
for i in range(0, len(psnr_values), 30):
    psnr_chunk = psnr_values[i:i+30]
    bpp_chunk = bpp_values[i:i+30]
    if len(psnr_chunk) == 30:  # only full sets
        avg_psnr = np.mean(psnr_chunk)
        avg_bpp = np.mean(bpp_chunk)
        averages.append((avg_psnr, avg_bpp))

# show results
for idx, (avg_psnr, avg_bpp) in enumerate(averages, start=1):
    print(f"Block {idx}: Avg WS-PSNR={avg_psnr:.4f}, Avg bpp={avg_bpp:.6f}")
