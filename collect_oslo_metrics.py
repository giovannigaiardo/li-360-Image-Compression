from pathlib import Path
import re

def parse_table(filename):
    with open(filename, "r") as f:
        for line in f:
            if line.strip().startswith("Average"):
                parts = line.split()
                wspsnr_gray = float(parts[2])  # WSPSNR Gray column
                actual_rate = float(parts[6])  # Actual Rate column
                normalized_rate = actual_rate / (1024 * 512)
                return wspsnr_gray, normalized_rate

if __name__ == "__main__":
    wspsnr_values = []
    rates = []

    for file in Path("/workspaces/E2E_inference/results/oslo2_data").rglob("*.txt"):
        if "rate_" in file.name:
            print(file)
            wspsnr, rate = parse_table(file.as_posix())
            if wspsnr and rate:
                wspsnr_values.append(wspsnr)
                rates.append(rate)
    wspsnr_values.sort()
    rates.sort()
    print(wspsnr_values)
    print(rates)