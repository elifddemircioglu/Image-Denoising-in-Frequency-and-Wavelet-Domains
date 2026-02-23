# Elif Duygu Demircioğlu 2580488
# Çağdaş Öztürk 2580884

import os
import cv2
import numpy as np
import pywt
import glob

# --- Configuration ---
INPUT_DIR = "the2_input_noisy"  # Folder with noisy images
OUTPUT_DIR = "the2_input_denoised" # Folder to save cleaned images
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Base names of the images to process
image_names = [
    "_G5I0905_hazy_noisy", "_G5I0959_hazy_noisy", "_G5I1024_hazy_noisy",
    "_G5I9529_hazy_noisy", "_G5I9541_hazy_noisy", "_G5I9938_hazy_noisy",
    "_G5I9967_hazy_noisy"
]


# -------------------------------------------------------------------
# --- Helper Functions ---
# -------------------------------------------------------------------

def decompose_rgb(img):
    """
    Split a BGR image into its three single-channel components.
    Returns: r, g, b (each a 2D numpy array)
    """
    b, g, r = cv2.split(img)
    return r, g, b


def compute_channel_ffts(r, g, b):
    """
    Compute 2D FFT for each channel and store them in a dictionary.
    """
    fft_r = np.fft.fft2(r.astype(np.float32))
    fft_g = np.fft.fft2(g.astype(np.float32))
    fft_b = np.fft.fft2(b.astype(np.float32))
    return {"r": fft_r, "g": fft_g, "b": fft_b}


def center_ffts(fft_dict):
    """
    Center the FFTs (move the zero-frequency component to the center)
    using np.fft.fftshift for each channel.
    """
    centered = {}
    for ch, F in fft_dict.items():
        centered[ch] = np.fft.fftshift(F)
    return centered


def compute_magnitude_spectra(centered_fft_dict):
    """
    Compute magnitude |F| for each centered FFT.
    """
    mag_dict = {}
    for ch, F in centered_fft_dict.items():
        mag = np.abs(F).astype(np.float32)
        mag_dict[ch] = mag
    return mag_dict


def reconstruct_channel_from_centered_fft(F_centered):
    """
    Inverse FFT from a centered spectrum back to spatial domain, returning
    a real-valued uint8 image.
    """
    F_ishift = np.fft.ifftshift(F_centered)
    img_back = np.fft.ifft2(F_ishift)
    img_back = np.real(img_back)
    img_back = np.clip(img_back, 0, 255).astype(np.uint8)
    return img_back


# -------------------------------------------------------------------
# --- Periodic Noise Detection Functions ---
# -------------------------------------------------------------------

def detect_periodic_noise_peaks(
    mag,
    window: int = 9,
    contrast_sigma: float = 3.0,
    global_sigma: float = 4.0,
    center_exclusion: float = 0.05,
    max_peaks: int = 50,
):
    """
    Detect periodic noise peaks in a 2D magnitude spectrum using local contrast
    against neighbours instead of a fixed top-k count.
    """
    H, W = mag.shape
    cy, cx = H // 2, W // 2

    # 1) Log magnitude
    logmag = np.log1p(mag.astype(np.float64))

    # 2) Exclude DC region
    yy, xx = np.ogrid[:H, :W]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r0 = center_exclusion * min(H, W)
    valid_mask = r > r0

    if not np.any(valid_mask):
        return []

    # Global robust stats on valid region
    vals = logmag[valid_mask]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med))
    sigma = mad / 0.6745 if mad > 0 else (np.std(vals) if vals.size > 1 else 1.0)
    if sigma <= 0:
        sigma = 1.0

    # 3) Local maxima via dilation (non-maximum suppression)
    k = max(3, window | 1)  # ensure odd and >=3
    kernel = np.ones((k, k), np.uint8)
    local_max = cv2.dilate(logmag, kernel)
    is_local_max = (logmag == local_max)

    # 4) Local background via blur
    local_bg = cv2.GaussianBlur(logmag, (k, k), 0)
    local_contrast = logmag - local_bg

    # Candidate mask: valid region, local max, strong globally, strong locally
    strong_global = (logmag - med) > (global_sigma * sigma)
    strong_local = local_contrast > (contrast_sigma * sigma)
    candidates = valid_mask & is_local_max & strong_global & strong_local

    ys, xs = np.where(candidates)
    if ys.size == 0:
        return []

    # Sort candidates by strength (log magnitude) descending
    strengths = logmag[ys, xs]
    order = np.argsort(strengths)[::-1]
    ys = ys[order]
    xs = xs[order]

    peaks = []
    min_dist2 = (window // 2) ** 2
    for v, u in zip(ys, xs):
        ok = True
        for pv, pu in peaks:
            if (v - pv) ** 2 + (u - pu) ** 2 < min_dist2:
                ok = False
                break
        if ok:
            peaks.append((int(v), int(u)))
            if len(peaks) >= max_peaks:
                break

    # Remove lonely peaks (keep only those with symmetric counterparts)
    tol = 1
    peak_set = set((int(v), int(u)) for (v, u) in peaks)

    good = []
    for (v, u) in peak_set:
        vs = H - 1 - v
        us = W - 1 - u

        # search for any peak near symmetric location
        found = False
        for dv in range(-tol, tol + 1):
            for du in range(-tol, tol + 1):
                candidate = (vs + dv, us + du)
                if candidate in peak_set:
                    found = True
                    break
            if found:
                break

        if found:
            good.append((v, u))

    return good


def notch_filter_patch(Fc, peaks, half_size=2):
    """
    Simple notch filter: zero out a small square patch around each detected
    peak (and its conjugate-symmetric counterpart).
    """
    H, W = Fc.shape
    out = Fc.copy()

    for (v, u) in peaks:
        # main peak
        v0 = max(0, v - half_size)
        v1 = min(H, v + half_size + 1)
        u0 = max(0, u - half_size)
        u1 = min(W, u + half_size + 1)
        out[v0:v1, u0:u1] = 0

        # conjugate-symmetric peak
        vs = H - v - 1
        us = W - u - 1
        v0 = max(0, vs - half_size)
        v1 = min(H, vs + half_size + 1)
        u0 = max(0, us - half_size)
        u1 = min(W, us + half_size + 1)
        out[v0:v1, u0:u1] = 0

    return out


# -------------------------------------------------------------------
# --- Band Noise Detection Functions ---
# -------------------------------------------------------------------

def create_clover_reject_filter(shape, radius_inner, radius_outer, axis_width_percent=0.05, smooth=True):
    """
    Clover-shaped elliptical band-reject filter.
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    
    # Grid
    x = np.linspace(-ccol, cols-ccol, cols)
    y = np.linspace(-crow, rows-crow, rows)
    X, Y = np.meshgrid(x, y)
    
    # Ellipticity adjustment
    aspect_ratio = cols / rows 
    R = np.sqrt(X**2 + (Y * aspect_ratio)**2)
    
    # 1. BAND REJECT FILTER
    if smooth:
        center_freq = (radius_inner + radius_outer) / 2
        bandwidth = (radius_outer - radius_inner) / 2
        band_filter = 1 - np.exp(-((R - center_freq)**2) / (2 * bandwidth**2))
    else:
        band_filter = np.ones((rows, cols))
        mask_ring = (R >= radius_inner) & (R <= radius_outer)
        band_filter[mask_ring] = 0

    # 2. AXIS PROTECTION
    axis_width_pix = min(rows, cols) * axis_width_percent
    
    if smooth:
        prot_x = np.exp(-(Y**2) / (2 * axis_width_pix**2))
        prot_y = np.exp(-(X**2) / (2 * axis_width_pix**2))
        axis_protection = np.maximum(prot_x, prot_y)
    else:
        axis_protection = np.zeros((rows, cols))
        axis_protection[int(crow-axis_width_pix):int(crow+axis_width_pix), :] = 1
        axis_protection[:, int(ccol-axis_width_pix):int(ccol+axis_width_pix)] = 1

    # 3. COMBINE
    inv_band = 1 - band_filter
    inv_axis = 1 - axis_protection
    
    clover_leaves = inv_band * inv_axis
    final_mask = 1 - clover_leaves
    
    return final_mask


def apply_clover_filter(F_centered, shape, radius_inner, radius_outer, axis_width_percent=0.05, smooth=True):
    """
    Apply the clover-shaped band-reject filter to a centered FFT.
    """
    mask = create_clover_reject_filter(shape, radius_inner, radius_outer, axis_width_percent, smooth)
    F_filtered = F_centered * mask
    return F_filtered, mask


def create_ring_mask(shape, radius_inner, radius_outer):
    """
    Create a binary ring mask for analyzing frequency band energy.
    """
    H, W = shape
    cy, cx = H // 2, W // 2
    
    yy, xx = np.ogrid[:H, :W]
    Y = yy - cy
    X = xx - cx
    R = np.sqrt(Y**2 + X**2)
    
    ring_mask = (R >= radius_inner) & (R <= radius_outer)
    return ring_mask


def compute_band_energy(mag, ring_mask):
    """
    Compute the mean log-magnitude energy within a ring region.
    """
    log_mag = np.log1p(mag)
    
    if np.any(ring_mask):
        return np.mean(log_mag[ring_mask])
    return 0.0


def detect_noisy_channel_cross_comparison(mag_dict, radius_inner, radius_outer, 
                                           threshold_ratio=1.15, z_score_threshold=1.5):
    """
    Detect which channel(s) have band noise using cross-channel energy comparison.
    """
    shape = mag_dict['r'].shape
    ring_mask = create_ring_mask(shape, radius_inner, radius_outer)
    
    band_energies = {}
    for ch in ('r', 'g', 'b'):
        band_energies[ch] = compute_band_energy(mag_dict[ch], ring_mask)
    
    energies = np.array([band_energies['r'], band_energies['g'], band_energies['b']])
    channels = ['r', 'g', 'b']
    
    mean_energy = np.mean(energies)
    std_energy = np.std(energies)
    
    noisy_channels = []
    
    for i, ch in enumerate(channels):
        ch_energy = energies[i]
        other_energies = np.delete(energies, i)
        avg_others = np.mean(other_energies)
        
        ratio_to_others = ch_energy / avg_others if avg_others > 0 else 0
        z_score = (ch_energy - mean_energy) / std_energy if std_energy > 0 else 0
        
        is_ratio_outlier = ratio_to_others > threshold_ratio
        is_zscore_outlier = z_score > z_score_threshold
        
        if is_ratio_outlier or is_zscore_outlier:
            noisy_channels.append(ch)
    
    return noisy_channels, band_energies


# -------------------------------------------------------------------
# --- Wavelet Noise Detection Functions ---
# -------------------------------------------------------------------

def two_level_dwt2(channel):
    """
    Perform 2-level Haar wavelet decomposition.
    """
    coeffs1 = pywt.dwt2(channel, 'haar')
    cA1, (cH1, cV1, cD1) = coeffs1
    coeffs2 = pywt.dwt2(cA1, 'haar')
    return coeffs1, coeffs2


def estimate_noise_sigma(coeffs):
    """
    Estimate noise standard deviation using Median Absolute Deviation (MAD).
    """
    abs_coeffs = np.abs(coeffs)
    median = np.median(abs_coeffs)
    mad = np.median(np.abs(abs_coeffs - median))
    sigma = mad / 0.6745
    return sigma


def compute_channel_statistics(channel):
    """
    Compute statistics for wavelet decomposition of a channel.
    """
    level1, level2 = two_level_dwt2(channel)
    cA1, (cH1, cV1, cD1) = level1
    cA2, (cH2, cV2, cD2) = level2
    
    stats = {
        'Level 1': {
            'LL (cA1)': {'std': np.std(cA1)},
            'LH (cH1)': {'std': np.std(cH1)},
            'HL (cV1)': {'std': np.std(cV1)},
            'HH (cD1)': {'std': np.std(cD1)}
        },
        'Level 2': {
            'LL (cA2)': {'std': np.std(cA2)},
            'LH (cH2)': {'std': np.std(cH2)},
            'HL (cV2)': {'std': np.std(cV2)},
            'HH (cD2)': {'std': np.std(cD2)}
        }
    }
    
    return stats


def detect_wavelet_noisy_channel(r, g, b):
    """
    Detect which channel contains wavelet domain noise using heuristics.
    """
    r_stats = compute_channel_statistics(r)
    g_stats = compute_channel_statistics(g)
    b_stats = compute_channel_statistics(b)
    
    # Get average of all Level 2 detail stds
    r_avg_l2 = np.mean([r_stats['Level 2'][b]['std'] for b in ['LH (cH2)', 'HL (cV2)', 'HH (cD2)']])
    g_avg_l2 = np.mean([g_stats['Level 2'][b]['std'] for b in ['LH (cH2)', 'HL (cV2)', 'HH (cD2)']])
    b_avg_l2 = np.mean([b_stats['Level 2'][b]['std'] for b in ['LH (cH2)', 'HL (cV2)', 'HH (cD2)']])
    
    # Also check Level 1 for additional confirmation
    r_avg_l1 = np.mean([r_stats['Level 1'][b]['std'] for b in ['LH (cH1)', 'HL (cV1)', 'HH (cD1)']])
    g_avg_l1 = np.mean([g_stats['Level 1'][b]['std'] for b in ['LH (cH1)', 'HL (cV1)', 'HH (cD1)']])
    b_avg_l1 = np.mean([b_stats['Level 1'][b]['std'] for b in ['LH (cH1)', 'HL (cV1)', 'HH (cD1)']])
    
    # Combined score: Level 2 weighted more heavily (80%) than Level 1 (20%)
    r_score = 0.8 * r_avg_l2 + 0.2 * r_avg_l1
    g_score = 0.8 * g_avg_l2 + 0.2 * g_avg_l1
    b_score = 0.8 * b_avg_l2 + 0.2 * b_avg_l1
    
    scores = {'r': r_score, 'g': g_score, 'b': b_score}
    
    # Find max and median
    max_score = max(scores.values())
    sorted_scores = sorted(scores.values())
    median_score = sorted_scores[1]
    
    ratio = max_score / median_score if median_score > 0 else 1.0
    
    DETECTION_THRESHOLD = 1.5
    
    if ratio > DETECTION_THRESHOLD:
        for ch, score in scores.items():
            if score == max_score:
                return ch, ratio
    
    return None, 0.0


def soft_threshold(coeffs, threshold):
    """
    Apply soft thresholding to wavelet coefficients.
    """
    return np.sign(coeffs) * np.maximum(np.abs(coeffs) - threshold, 0)


def adaptive_threshold_denoising(channel, threshold_scale=3.0, use_soft=True):
    """
    Denoise a channel using adaptive wavelet thresholding.
    """
    level1, level2 = two_level_dwt2(channel)
    cA1, (cH1, cV1, cD1) = level1
    cA2, (cH2, cV2, cD2) = level2
    
    # Estimate noise from Level 2 HH
    sigma = estimate_noise_sigma(cD2)
    
    # Calculate thresholds for each level
    threshold_l2 = threshold_scale * sigma
    threshold_l1 = threshold_scale * sigma * 0.7
    
    # Apply thresholding to Level 2 details
    if use_soft:
        cH2_denoised = soft_threshold(cH2, threshold_l2)
        cV2_denoised = soft_threshold(cV2, threshold_l2)
        cD2_denoised = soft_threshold(cD2, threshold_l2)
    else:
        cH2_denoised = cH2 * (np.abs(cH2) > threshold_l2)
        cV2_denoised = cV2 * (np.abs(cV2) > threshold_l2)
        cD2_denoised = cD2 * (np.abs(cD2) > threshold_l2)
    
    # Reconstruct Level 1 from denoised Level 2
    cA1_reconstructed = pywt.idwt2((cA2, (cH2_denoised, cV2_denoised, cD2_denoised)), 'haar')
    
    if cA1_reconstructed.shape != cA1.shape:
        cA1_reconstructed = cv2.resize(cA1_reconstructed, (cA1.shape[1], cA1.shape[0]))
    
    # Apply thresholding to Level 1 details
    if use_soft:
        cH1_denoised = soft_threshold(cH1, threshold_l1)
        cV1_denoised = soft_threshold(cV1, threshold_l1)
        cD1_denoised = soft_threshold(cD1, threshold_l1)
    else:
        cH1_denoised = cH1 * (np.abs(cH1) > threshold_l1)
        cV1_denoised = cV1 * (np.abs(cV1) > threshold_l1)
        cD1_denoised = cD1 * (np.abs(cD1) > threshold_l1)
    
    # Reconstruct final image
    denoised = pywt.idwt2((cA1_reconstructed, (cH1_denoised, cV1_denoised, cD1_denoised)), 'haar')
    
    if denoised.shape != channel.shape:
        denoised = cv2.resize(denoised, (channel.shape[1], channel.shape[0]))
    
    denoised = np.clip(denoised, 0, 255).astype(np.uint8)
    
    return denoised


# -------------------------------------------------------------------
# --- Main Filter Functions ---
# -------------------------------------------------------------------

def remove_periodic_line_noise(image=None, **kwargs):
    """
    Remove periodic line noise from an image using FFT-based notch filtering.
    
    Args:
        image: BGR image (numpy array)
        **kwargs: Additional parameters (half_size for notch filter)
    
    Returns:
        Denoised BGR image
    """
    if image is None:
        return None
    
    half_size = kwargs.get('half_size', 2)
    
    # Decompose into R, G, B components
    r, g, b = decompose_rgb(image)
    
    # Compute FFTs
    fft_dict = compute_channel_ffts(r, g, b)
    
    # Center the FFTs
    centered_fft_dict = center_ffts(fft_dict)
    
    # Compute magnitude spectra
    mag_dict = compute_magnitude_spectra(centered_fft_dict)
    
    # Process each channel
    denoised_channels = {}
    for ch in ("r", "g", "b"):
        mag = mag_dict[ch]
        
        # Detect periodic noise peaks
        peaks = detect_periodic_noise_peaks(mag)
        
        # Apply notch filter
        F_filtered = notch_filter_patch(centered_fft_dict[ch], peaks, half_size=half_size)
        
        # Reconstruct filtered spatial-domain channel
        denoised_channel = reconstruct_channel_from_centered_fft(F_filtered)
        denoised_channels[ch] = denoised_channel
    
    # Merge denoised channels back into a color image (BGR for OpenCV)
    out_bgr = cv2.merge([
        denoised_channels["b"],
        denoised_channels["g"],
        denoised_channels["r"],
    ])
    
    return out_bgr


def remove_frequency_band_noise(image=None, **kwargs):
    """
    Remove frequency band noise from an image using clover-shaped band-reject filtering.
    
    Args:
        image: BGR image (numpy array)
        **kwargs: Additional parameters for filter configuration
    
    Returns:
        Denoised BGR image
    """
    if image is None:
        return None
    
    # Filter parameters
    R_INNER = kwargs.get('radius_inner', 100)
    R_OUTER = kwargs.get('radius_outer', 550)
    AXIS_WIDTH = kwargs.get('axis_width', 0.0066)
    SMOOTH = kwargs.get('smooth', True)
    RATIO_THRESHOLD = kwargs.get('ratio_threshold', 1.10)
    ZSCORE_THRESHOLD = kwargs.get('zscore_threshold', 1.2)
    
    # Decompose into R, G, B components
    r, g, b = decompose_rgb(image)
    original_channels = {"r": r, "g": g, "b": b}
    
    # Compute FFTs
    fft_dict = compute_channel_ffts(r, g, b)
    
    # Center the FFTs
    centered_fft_dict = center_ffts(fft_dict)
    
    # Compute magnitude spectra
    mag_dict = compute_magnitude_spectra(centered_fft_dict)
    
    # Cross-channel comparison to detect noisy channel(s)
    channels_to_filter, band_energies = detect_noisy_channel_cross_comparison(
        mag_dict, R_INNER, R_OUTER, RATIO_THRESHOLD, ZSCORE_THRESHOLD
    )
    
    if not channels_to_filter:
        # No band noise detected, return original
        return image
    
    # Apply band-reject filter only to detected noisy channels
    denoised_channels = {}
    
    for ch in ("r", "g", "b"):
        if ch in channels_to_filter:
            # Apply filter to this noisy channel
            mag = mag_dict[ch]
            F_centered = centered_fft_dict[ch]
            shape = mag.shape
            
            # Apply clover filter
            F_filtered, mask = apply_clover_filter(
                F_centered, shape, R_INNER, R_OUTER, AXIS_WIDTH, SMOOTH
            )
            
            # Reconstruct filtered spatial-domain channel
            denoised_channel = reconstruct_channel_from_centered_fft(F_filtered)
            denoised_channels[ch] = denoised_channel
        else:
            # Keep original channel
            denoised_channels[ch] = original_channels[ch]
    
    # Merge channels back into a color image (BGR for OpenCV)
    out_bgr = cv2.merge([
        denoised_channels["b"],
        denoised_channels["g"],
        denoised_channels["r"],
    ])
    
    return out_bgr


def remove_wavelet_noise(image=None, **kwargs):
    """
    Remove wavelet domain noise from an image using adaptive thresholding.
    
    Args:
        image: BGR image (numpy array)
        **kwargs: Additional parameters (threshold_scale, use_soft)
    
    Returns:
        Denoised BGR image
    """
    if image is None:
        return None
    
    threshold_scale = kwargs.get('threshold_scale', 6.0)
    use_soft = kwargs.get('use_soft', True)
    
    # Decompose into R, G, B components
    r, g, b = decompose_rgb(image)
    
    # Detect noisy channel automatically
    noisy_channel, confidence = detect_wavelet_noisy_channel(r, g, b)
    
    if noisy_channel is None:
        # No significant wavelet noise detected
        return image
    
    # Denoise the noisy channel
    if noisy_channel == 'r':
        r_denoised = adaptive_threshold_denoising(r, threshold_scale, use_soft)
        denoised_img = cv2.merge([b, g, r_denoised])
    elif noisy_channel == 'g':
        g_denoised = adaptive_threshold_denoising(g, threshold_scale, use_soft)
        denoised_img = cv2.merge([b, g_denoised, r])
    else:  # 'b'
        b_denoised = adaptive_threshold_denoising(b, threshold_scale, use_soft)
        denoised_img = cv2.merge([b_denoised, g, r])
    
    return denoised_img




# -------------------------------------------------------------------
# --- Main Processing Loop ---
# -------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("IMAGE DENOISING PIPELINE")
    print("=" * 70)
    
    for name in image_names:
        input_path = os.path.join(INPUT_DIR, f"{name}.png")
        
        if not os.path.isfile(input_path):
            print(f"Warning: Image not found: {input_path}")
            continue
        
        print(f"\nProcessing: {name}")
        print("-" * 50)
        
        # Load image
        img = cv2.imread(input_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"Error: Could not read image: {input_path}")
            continue
        
        # Apply denoising pipeline: periodic -> band -> wavelet
        print("  Step 1: Removing periodic line noise...")
        img_denoised = remove_periodic_line_noise(img)
        
        print("  Step 2: Removing frequency band noise...")
        img_denoised = remove_frequency_band_noise(img_denoised)
        
        print("  Step 3: Removing wavelet domain noise...")
        img_denoised = remove_wavelet_noise(img_denoised)
        
        # Save the final denoised image
        output_path = os.path.join(OUTPUT_DIR, f"{name}_denoised.png")
        cv2.imwrite(output_path, img_denoised)
        print(f"  Saved: {output_path}")
    
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70)
