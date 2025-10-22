from pathlib import Path
from matplotlib import pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as PSNR
from skimage.transform import resize
import cv2 as cv

from numpy import *
from scipy import signal
from PIL import Image
import argparse
import sys

from metrics import WSPSNR, WSSSIM

import matplotlib
matplotlib.use('TkAgg')

compressed_images_path = Path("/workspaces/E2E_inference/results/li1gray")
raw_images_path = Path("/workspaces/E2E_inference/original_images_resized_grayscale")

wspsnr_values_per_model = []
wspsnr_values = []

folder_list = [folder for folder in compressed_images_path.iterdir()]

folder_list.sort()

for model_folder in folder_list:
    if not model_folder.is_dir():
        continue
    for compressed_image in model_folder.rglob("*.bmp"):
        for raw_image in raw_images_path.rglob("*.bmp"):
            if raw_image.stem == compressed_image.stem:
                try:
                    raw_image_data, compressed_image_data = cv.imread(raw_image.as_posix(), cv.IMREAD_GRAYSCALE), cv.imread(compressed_image.as_posix())
                    compressed_image_data = cv.cvtColor(compressed_image_data, cv.COLOR_RGB2GRAY)
                    # plt.imshow(raw_image_data, cmap="gray"); plt.show()
                    # breakpoint()
                    # print(f"Calculating PSNR for {raw_image} and {compressed_image}:")    
                    wspsnr = WSPSNR(raw_image_data, compressed_image_data)

                    wspsnr_values.append(wspsnr)

                except FileNotFoundError as e:
                    print(f"Error: Could not find the file - {e.filename}", file=sys.stderr)
                    sys.exit(1)
                except Exception as e:
                    print(f"An unexpected error occurred: {e}", file=sys.stderr)
                    sys.exit(1)
    average = sum(wspsnr_values)/len(wspsnr_values)
    wspsnr_values_per_model.append(average)
    # print(f"Average for model {model_folder.name}: {average}")
    wspsnr_values = []
print(wspsnr_values_per_model)
breakpoint()