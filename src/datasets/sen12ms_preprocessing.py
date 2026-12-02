"""Original JMC preprocessing for SEN12MS SAR and optical bands."""

import numpy as np


def rescale(img, oldMin=None, oldMax=None):
                 
    if oldMin is None:
        oldMin = np.min(img)
    if oldMax is None:
        oldMax = np.max(img)
    eps = 1e-6
    oldRange = oldMax - oldMin+eps
    img      = (img - oldMin) / oldRange
    return img


def normalize(img, bandwise=True, lower_percentile=1, upper_percentile=99,mean=None,std=None):
    """
    Normalize an image by each band using min-max scaling or by global min-max scaling.
    
    Args:
        img (np.ndarray): Input image, shape (C, H, W), where C is the number of bands.
        bandwise (bool): Whether to normalize each band individually (True) or globally (False).
        lower_percentile (float): Lower percentile (default: 1%).
        upper_percentile (float): Upper percentile (default: 99%).
    
    Returns:
        np.ndarray: Normalized image.
    """
    # Initialize the output image
    normalized_img = np.zeros_like(img, dtype=np.float32)
   
    if bandwise:
        # Normalize each band using its own 1% and 99% percentiles
        for b in range(img.shape[0]):
            band_vals = img[b].reshape(-1)  # Flatten the band to get the values for percentile calculation
            band_min = np.percentile(band_vals, lower_percentile)
            band_max = np.percentile(band_vals, upper_percentile)
            normalized_img[b] = np.clip(img[b], band_min, band_max)
           
            
    else:
        # Normalize using global 1% and 99% percentiles across all bands
        all_vals = img.reshape(-1)
        global_min = np.percentile(all_vals, lower_percentile)
        global_max = np.percentile(all_vals, upper_percentile)
        normalized_img = np.clip(img, global_min, global_max)

    # Clip to ensure values are in the range [0, 1]
    normalized_img = np.clip(normalized_img, 0.0, 1.0)

    return normalized_img


def process_s2(img_arr,transpose = True):
    """
    img_arr: numpy array, shape (C,H,W), float32
    return: numpy array, shape (H,W,C), float32, in [0,1]
    
    """
    intensity_min, intensity_max = 0, 10000            # define a reasonable range of MS intensities
    img_arr = np.clip(img_arr, intensity_min, intensity_max)   # intensity clipping to a global unified MS intensity range
    img_arr = rescale(img_arr,intensity_min, intensity_max)   # project to [0,1], preserve global intensities (across patches), gets mapped to [-1,+1] in wrapper
    img_arr = normalize(img_arr, bandwise=True)          # per-band normalization to [0,1] within the patch               
    img_arr = np.nan_to_num(img_arr)
    if transpose:
         # (C,H,W) -> (H,W,C)
        img_arr = img_arr.transpose(1,2,0)
    return img_arr


def process_s1_db2intensity(img_db):
    """
    将 S1 的 dB 值转换为线性强度值
    img_db: numpy array, 任意形状, float32/float64, in dB
    return: numpy array, 同形状, in linear intensity
    """
    img_intensity = 10.0 ** (img_db / 10.0)
    return img_intensity


def process_s1_intensity2db(img_intensity):
    """
    将 S1 的线性强度值转换为 dB 值
    img_intensity: numpy array, 任意形状, float32/float64, in linear intensity
    return: numpy array, 同形状, in dB
    """
    eps = 1e-12
    img_db = 10.0 * np.log10(img_intensity + eps)
    return img_db


def lee_filter(img, size=7, enl=4.0):
    """
    Lee speckle 滤波（乘性噪声模型版本）

    参数
    ----
    img : 2D numpy array
        SAR 图像，线性强度（不是 dB）
    size : int
        滤波窗口大小（奇数，典型 3、5、7）
    enl : float
        等效视数 ENL（Sentinel-1 GRD 可先用 4 左右做一个经验值）

    返回
    ----
    img_filtered : 2D numpy array
        滤波后的图像（线性强度）
    """
    img = img.astype(np.float32)
    eps = 1e-12

    # 局部均值 & 均方
    from scipy.ndimage import uniform_filter

    mean_local = uniform_filter(img, size=size)
    mean_sq_local = uniform_filter(img * img, size=size)

    # 局部方差
    var_local = mean_sq_local - mean_local * mean_local
    var_local = np.maximum(var_local, 0.0)

    # 局部变异系数 C
    C = np.sqrt(var_local) / (mean_local + eps)

    # 理论 speckle 变异系数 C_n
    Cn = 1.0 / np.sqrt(float(enl))

    # 初始化权重 W
    W = np.zeros_like(img, dtype=np.float32)

    # 在非均匀区域使用 W = 1 - Cn^2 / C^2
    mask = C > Cn
    W[mask] = 1.0 - (Cn**2 / (C[mask]**2 + eps))

    # 限制 W 在 [0,1] 范围内（理论上也应如此）
    W = np.clip(W, 0.0, 1.0)

    # 输出：均值 + 权重 * (原始 - 均值)
    img_filtered = mean_local + W * (img - mean_local)
    return img_filtered


def process_s1(img_arr, use_lee=False):
    """
    img_arr: numpy array, shape (C,H,W), float32, in dB
             默认假设 C=2: 0=VV, 1=VH
    return: numpy array, shape (H,W,C), float32, in [0,1]
    """
    # 可选：先做 Lee speckle 滤波
    if use_lee:
        # dB -> intensity (保持 shape (C,H,W))
        img_intensity = process_s1_db2intensity(img_arr)

        # 对每个通道做 Lee 滤波（逐通道 2D）
        for c in range(img_intensity.shape[0]):
            img_intensity[c] = lee_filter(img_intensity[c], size=7, enl=4.0)

        # intensity -> dB
        img_arr = process_s1_intensity2db(img_intensity)

    # project SAR to [0, 1] range
    dB_min = [-25.0, -32.5]
    dB_max = [  0.0,   0.0]

    vv_norm = (np.clip(img_arr[0], dB_min[0], dB_max[0]) - dB_min[0]) / (dB_max[0] - dB_min[0])
    vh_norm = (np.clip(img_arr[1], dB_min[1], dB_max[1]) - dB_min[1]) / (dB_max[1] - dB_min[1])

    img_arr_norm = np.stack([vv_norm, vh_norm], axis=0)
    img_arr_norm = np.nan_to_num(img_arr_norm)
    img_arr_norm = np.clip(img_arr_norm, 0.0, 1.0)

    # (C,H,W) -> (H,W,C)
    img_arr_norm = img_arr_norm.transpose(1, 2, 0)
    return img_arr_norm
