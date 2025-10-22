from pathlib import Path

import numpy as np
import healpy as hp
import imageio.v3 as iio

import cv2

import numpy as np
from numpy import *
from scipy import signal
from skimage.io import imread
from skimage.transform import resize
from skimage.measure import regionprops


''' Função de calculo de WSSIM para imagens em 360° '''
def WSSSIM(img1, img2, K1 = .01, K2 = .03, L = 255):

    def __fspecial_gauss(size, sigma):
        x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
        g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
        return g/g.sum()

    def __weights(height, width):
        deltaTheta = 2*np.pi/width 
        column = np.asarray([np.cos( deltaTheta * (j - height/2.+0.5)) for j in range(height)])
        return np.repeat(column[:, np.newaxis], width, 1)

    img1 = np.float64(img1)
    img2 = np.float64(img2)

    k = 11
    sigma = 1.5
    window = __fspecial_gauss(k, sigma)
    window2 = np.zeros_like(window); window2[k//2,k//2] = 1 
 
    C1 = (K1*L)**2
    C2 = (K2*L)**2

    mu1 = signal.convolve2d(img1, window, 'valid')
    mu2 = signal.convolve2d(img2, window, 'valid')
    
    mu1_sq = mu1*mu1
    mu2_sq = mu2*mu2
    mu1_mu2 = mu1*mu2
    
    sigma1_sq = signal.convolve2d(img1*img1, window, 'valid') - mu1_sq
    sigma2_sq = signal.convolve2d(img2*img2, window, 'valid') - mu2_sq
    sigma12 = signal.convolve2d(img1*img2, window, 'valid') - mu1_mu2
   
    W = __weights(*img1.shape)
    Wi = signal.convolve2d(W, window2, 'valid')

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2)) * Wi
    mssim = np.sum(ssim_map)/np.sum(Wi)

    return mssim

''' Função de calculo de WSPSNR para imagens em 360° '''
def WSPSNR(img1, img2, max = 255.): 
   # img1 e img2 devem ter shape hx2h e ser em grayscale; max eh o maximo valor possivel em img1 e img2 (verificar se deve ser 1 ou 255)

   def __weights(height, width):
      phis = np.arange(height+1)*np.pi/height
      deltaTheta = 2*np.pi/width 
      column = np.asarray([deltaTheta * (-np.cos(phis[j+1])+np.cos(phis[j])) for j in range(height)])
      return np.repeat(column[:, np.newaxis], width, 1)

   w = __weights(*img1.shape)
   # from matplotlib import pyplot as plt; plt.imshow(w); plt.show()
   wmse = np.sum((img1-img2)**2*w)/(4*np.pi) # É ASSIM MESMO
   
   return 10*np.log10(max**2/wmse)

def check_img(img):
    h, w = img.shape[:2]
    if not (h == 512 and w == 1024):
        return cv2.resize(img, (1024, 512), interpolation=cv2.INTER_CUBIC)
    else:
        return img

H, W = 512, 1024

original_images = Path("/workspaces/E2E_inference/ctc_dataset")

data_folder_list = [Path("/workspaces/E2E_inference/results/oslo1_data"), Path("/workspaces/E2E_inference/results/oslo2_data")]
folder_count = 0

all_avg_psnr = []
all_avg_wsssim = []

for folder in data_folder_list:
    for sub_folder in folder.iterdir():
        if "rior" in sub_folder.name:
            ws_psnr_list, ws_ssim_list = [], []
            for sphere_path in sub_folder.rglob("*.npy"):
                sphere_data = np.load(sphere_path)
                npix = sphere_data.shape[0]
                nside = hp.npix2nside(npix)
                theta_hp = np.linspace(0, np.pi, H)
                phi_hp = np.linspace(2 * np.pi, 0, W, endpoint=False)
                phi_hp_grid, theta_hp_grid = np.meshgrid(phi_hp, theta_hp)
                pixel_indices = hp.ang2pix(nside, theta_hp_grid, phi_hp_grid, nest=True)
                erp_image_bgr = sphere_data[pixel_indices]
                erp_image_bgr = check_img(erp_image_bgr)
                gray = cv2.cvtColor(erp_image_bgr, cv2.COLOR_BGR2GRAY).astype(float)
                for original_image in original_images.rglob("*.bmp"):
                    if sphere_path.name.split("_recon")[0].split("res_8_")[1] in original_image.name:
                        original = iio.imread(original_image)
                        original = check_img(original)
                        original_gray = cv2.cvtColor(np.clip(original, 0, 255), cv2.COLOR_BGR2GRAY).astype(float)
                        ws_ssim_val = WSSSIM(gray, original_gray, K1=.01, K2=.03, L=255)
                        ws_psnr_val = WSPSNR(gray, original_gray, max=255.)
                        print(f"PSNR: {ws_psnr_val}\n")
                        print(f"SSIM: {ws_ssim_val}\n")
                        ws_psnr_list.append(ws_psnr_val)
                        ws_ssim_list.append(ws_ssim_val)

            avg_ws_psnr, avg_ws_ssim = np.mean(ws_psnr_list), np.mean(ws_ssim_list)
            all_avg_psnr.append(avg_ws_psnr)
            all_avg_wsssim.append(avg_ws_ssim)

    print(f"Results for {folder.stem}: \nPSNR: {all_avg_psnr}\nSSIM: {all_avg_wsssim}")
    all_avg_psnr = []
    all_avg_wsssim = []
