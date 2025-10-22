from numpy import *
from scipy import signal
from PIL import Image
import argparse
import sys
import numpy as np

# Bits Per Pixel (as defined in the function)
def BPP(data):
    """
    Calculates a metric based on the proportion of non-zero pixels.
    Note: A standard BPP is (total bits for compressed file) / (total pixels).
    This function calculates 8 * (non-zero pixels) / (total pixels).
    """
    data = data.reshape(-1)
    zero = sum(isclose(around(data), 0)) # applies the around function for warranty
    sizeOriginal = len(data)
    sizeCompressed = sizeOriginal - zero
    return 8 * sizeCompressed / sizeOriginal

# Weighted Structural Similarity Index
def WSSSIM(img1, img2, K1=0.01, K2=0.03, L=255):
    """
    Computes the Weighted Structural Similarity Index (WS-SSIM) between two images.
    """
    def __fspecial_gauss(size, sigma):
        x, y = mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
        g = exp(-((x**2 + y**2) / (2.0 * sigma**2)))
        return g / g.sum()

    def __weights(height, width):
        deltaTheta = 2 * pi / width
        column = asarray([cos(deltaTheta * (j - height / 2. + 0.5)) for j in range(height)])
        return repeat(column[:, newaxis], width, 1)

    img1 = float64(img1)
    img2 = float64(img2)

    k = 11
    sigma = 1.5
    window = __fspecial_gauss(k, sigma)
    window2 = zeros_like(window)
    window2[k//2, k//2] = 1

    C1 = (K1 * L)**2
    C2 = (K2 * L)**2

    mu1 = signal.convolve2d(img1, window, 'valid')
    mu2 = signal.convolve2d(img2, window, 'valid')

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = signal.convolve2d(img1 * img1, window, 'valid') - mu1_sq
    sigma2_sq = signal.convolve2d(img2 * img2, window, 'valid') - mu2_sq
    sigma12 = signal.convolve2d(img1 * img2, window, 'valid') - mu1_mu2

    W = __weights(*img1.shape)
    Wi = signal.convolve2d(W, window2, 'valid')

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)) * Wi
    mssim = sum(ssim_map) / sum(Wi)

    return mssim

def WSPSNR(img1, img2, max = 255.): # img1 e img2 devem ter shape hx2h e ser em grayscale; max eh o maximo valor possivel em img1 e img2 (verificar se deve ser 1 ou 255)

   def __weights(height, width):
      phis = arange(height+1)*pi/height
      deltaTheta = 2*pi/width 
      column = asarray([deltaTheta * (-cos(phis[j+1])+cos(phis[j])) for j in range(height)])
      return repeat(column[:, newaxis], width, 1)

   w = __weights(*img1.shape)
   # from matplotlib import pyplot as plt; plt.imshow(w); plt.show()
   wmse = sum((img1-img2)**2*w)/(4*pi) # É ASSIM MESMO
   return 10*log10(max**2/wmse)

# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate image quality metrics (WS-PSNR, WS-SSIM, BPP).")
    parser.add_argument("image1_path", help="Path to the first image file (e.g., original).")
    parser.add_argument("image2_path", help="Path to the second image file (e.g., reconstructed).")
    args = parser.parse_args()

    try:
        # Load images
        print("Loading images...")
        img1_pil = Image.open(args.image1_path).convert('L')
        img2_pil = Image.open(args.image2_path).convert('L')

        # --- NEW: Check and resize if necessary ---
        if img1_pil.size != img2_pil.size:
            print(f"⚠️  Images have different resolutions. Upscaling second image from {img2_pil.size} to {img1_pil.size} using BICUBIC interpolation.")
            # The 'Image.Resampling.BICUBIC' is for modern Pillow versions. Older versions might use 'Image.BICUBIC'.
            img2_pil = img2_pil.resize(img1_pil.size, Image.Resampling.BICUBIC)
        
        # Convert to numpy arrays after ensuring they are the same size
        img1 = array(img1_pil)
        img2 = array(img2_pil)
            
        print("Calculating metrics...")
        
        # --- Calculate all metrics ---
        ws_psnr_result = WSPSNR(img1, img2)
        ws_ssim_result = WSSSIM(img1, img2)
        bpp_result = BPP(img2)
        
        # --- Print the results ---
        print("\n--- Image Quality Metrics ---")
        print(f"WS-PSNR: {ws_psnr_result:.4f} dB")
        print(f"WS-SSIM: {ws_ssim_result:.4f}")
        print(f"BPP:     {bpp_result:.4f}")
        print("-----------------------------")

    except FileNotFoundError as e:
        print(f"Error: Could not find the file - {e.filename}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
        sys.exit(1)