# Elif Duygu Demircioğlu 2580488
# Çağdaş Öztürk 2580884

import numpy as np
from skimage.metrics import structural_similarity as ssim
import cv2
import os
import glob


def psnr(img1, img2, data_range=255.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) between two images.
    img1, img2: numpy arrays with the same shape.
    data_range: 255 for 8-bit images, 1.0 for normalized float images.
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(data_range / np.sqrt(mse))

def ssim_index(img1, img2, multichannel=True, data_range=None):
    if data_range is None:
        if img1.dtype == np.uint8:
            data_range = 255
        else:
            data_range = img1.max() - img1.min()
    
    # Handle channel_axis parameter for newer scikit-image versions
    if multichannel and len(img1.shape) == 3:
        return ssim(img1, img2, data_range=data_range, channel_axis=2)
    else:
        return ssim(img1, img2, data_range=data_range)


def evaluate_image_pair(ground_truth_path, comparison_path):
    """
    Evaluate PSNR and SSIM between ground truth and comparison image.
    Returns: (psnr_value, ssim_value)
    """
    # Read images
    gt_img = cv2.imread(ground_truth_path)
    comp_img = cv2.imread(comparison_path)
    
    if gt_img is None:
        print(f"Error: Could not read {ground_truth_path}")
        return None, None
    if comp_img is None:
        print(f"Error: Could not read {comparison_path}")
        return None, None
    
    # Convert BGR to RGB for consistency
    gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
    comp_img = cv2.cvtColor(comp_img, cv2.COLOR_BGR2RGB)
    
    # Calculate metrics
    psnr_val = psnr(gt_img, comp_img)
    ssim_val = ssim_index(gt_img, comp_img)
    
    return psnr_val, ssim_val


def find_image_sets(directory, denoised_directory=None):
    """
    Find all image sets in the directory.
    Returns a dictionary with base names as keys and paths as values.
    
    Args:
        directory: Main directory containing hazy and noisy images
        denoised_directory: Directory containing denoised images (defaults to 'the2_input_denoised' subfolder)
    """
    image_sets = {}
    
    # Set default denoised directory
    if denoised_directory is None:
        denoised_directory = os.path.join(directory, "the2_input_denoised")
    
    # Find all hazy images (ground truth)
    hazy_pattern = os.path.join(directory, "*_hazy.png")
    hazy_files = glob.glob(hazy_pattern)
    
    for hazy_path in hazy_files:
        # Extract base name (e.g., "_G5I0905")
        filename = os.path.basename(hazy_path)
        base_name = filename.replace("_hazy.png", "")
        
        # Define expected paths
        noisy_path = os.path.join(directory, f"{base_name}_hazy_noisy.png")
        denoised_path = os.path.join(denoised_directory, f"{base_name}_hazy_noisy_denoised.png")
        denoised_band_path = os.path.join(denoised_directory, f"{base_name}_hazy_noisy_denoised_band.png")
        
        image_sets[base_name] = {
            'hazy': hazy_path,
            'noisy': noisy_path if os.path.exists(noisy_path) else None,
            'denoised': denoised_path if os.path.exists(denoised_path) else None,
            'denoised_band': denoised_band_path if os.path.exists(denoised_band_path) else None
        }
    
    return image_sets


def evaluate_all(directory=None, denoised_directory=None):
    """
    Evaluate all image sets in the directory and print a report.
    
    Args:
        directory: Main directory containing hazy and noisy images
        denoised_directory: Directory containing denoised images (defaults to 'the2_input_denoised' subfolder)
    """
    if directory is None:
        directory = os.path.dirname(os.path.abspath(__file__))
    
    if denoised_directory is None:
        denoised_directory = os.path.join(directory, "the2_input_denoised")
    
    image_sets = find_image_sets(directory, denoised_directory)
    
    print("=" * 100)
    print("IMAGE QUALITY EVALUATION REPORT")
    print("Comparing noisy and denoised images against original hazy images (ground truth)")
    print(f"Main directory: {directory}")
    print(f"Denoised directory: {denoised_directory}")
    print("=" * 100)
    print()
    
    results = []
    
    for base_name in sorted(image_sets.keys()):
        paths = image_sets[base_name]
        print(f"\n{'='*80}")
        print(f"Image Set: {base_name}")
        print(f"{'='*80}")
        
        result = {'name': base_name}
        
        # Evaluate noisy vs hazy (before denoising)
        if paths['noisy']:
            psnr_noisy, ssim_noisy = evaluate_image_pair(paths['hazy'], paths['noisy'])
            if psnr_noisy is not None:
                print(f"\n  BEFORE Denoising (Noisy vs Hazy):")
                print(f"    PSNR: {psnr_noisy:.4f} dB")
                print(f"    SSIM: {ssim_noisy:.4f}")
                result['noisy_psnr'] = psnr_noisy
                result['noisy_ssim'] = ssim_noisy
        else:
            print(f"\n  No noisy image found for {base_name}")
        
        # Evaluate denoised vs hazy (after denoising)
        if paths['denoised']:
            psnr_denoised, ssim_denoised = evaluate_image_pair(paths['hazy'], paths['denoised'])
            if psnr_denoised is not None:
                print(f"\n  AFTER Denoising (Denoised vs Hazy):")
                print(f"    PSNR: {psnr_denoised:.4f} dB")
                print(f"    SSIM: {ssim_denoised:.4f}")
                result['denoised_psnr'] = psnr_denoised
                result['denoised_ssim'] = ssim_denoised
                
                # Calculate improvement
                if 'noisy_psnr' in result:
                    psnr_improvement = psnr_denoised - result['noisy_psnr']
                    ssim_improvement = ssim_denoised - result['noisy_ssim']
                    print(f"\n  Improvement:")
                    print(f"    PSNR Improvement: {psnr_improvement:+.4f} dB")
                    print(f"    SSIM Improvement: {ssim_improvement:+.4f}")
                    result['psnr_improvement'] = psnr_improvement
                    result['ssim_improvement'] = ssim_improvement
        
        # Evaluate denoised_band vs hazy (after band denoising)
        if paths['denoised_band']:
            psnr_band, ssim_band = evaluate_image_pair(paths['hazy'], paths['denoised_band'])
            if psnr_band is not None:
                print(f"\n  AFTER Band Denoising (Denoised Band vs Hazy):")
                print(f"    PSNR: {psnr_band:.4f} dB")
                print(f"    SSIM: {ssim_band:.4f}")
                result['denoised_band_psnr'] = psnr_band
                result['denoised_band_ssim'] = ssim_band
                
                # Calculate improvement
                if 'noisy_psnr' in result:
                    psnr_improvement = psnr_band - result['noisy_psnr']
                    ssim_improvement = ssim_band - result['noisy_ssim']
                    print(f"\n  Band Denoising Improvement:")
                    print(f"    PSNR Improvement: {psnr_improvement:+.4f} dB")
                    print(f"    SSIM Improvement: {ssim_improvement:+.4f}")
        
        results.append(result)
    
    # Print summary table
    print("\n\n")
    print("=" * 100)
    print("SUMMARY TABLE")
    print("=" * 100)
    print()
    print(f"{'Image':<15} | {'Noisy PSNR':>12} | {'Noisy SSIM':>12} | {'Denoised PSNR':>14} | {'Denoised SSIM':>14} | {'PSNR Δ':>10} | {'SSIM Δ':>10}")
    print("-" * 100)
    
    for r in results:
        noisy_psnr = f"{r.get('noisy_psnr', 0):.2f}" if 'noisy_psnr' in r else "N/A"
        noisy_ssim = f"{r.get('noisy_ssim', 0):.4f}" if 'noisy_ssim' in r else "N/A"
        
        # Prefer regular denoised, fall back to band denoised
        if 'denoised_psnr' in r:
            denoised_psnr = f"{r['denoised_psnr']:.2f}"
            denoised_ssim = f"{r['denoised_ssim']:.4f}"
            psnr_delta = f"{r.get('psnr_improvement', 0):+.2f}" if 'psnr_improvement' in r else "N/A"
            ssim_delta = f"{r.get('ssim_improvement', 0):+.4f}" if 'ssim_improvement' in r else "N/A"
        elif 'denoised_band_psnr' in r:
            denoised_psnr = f"{r['denoised_band_psnr']:.2f}"
            denoised_ssim = f"{r['denoised_band_ssim']:.4f}"
            psnr_delta = f"{r['denoised_band_psnr'] - r.get('noisy_psnr', 0):+.2f}" if 'noisy_psnr' in r else "N/A"
            ssim_delta = f"{r['denoised_band_ssim'] - r.get('noisy_ssim', 0):+.4f}" if 'noisy_ssim' in r else "N/A"
        else:
            denoised_psnr = "N/A"
            denoised_ssim = "N/A"
            psnr_delta = "N/A"
            ssim_delta = "N/A"
        
        print(f"{r['name']:<15} | {noisy_psnr:>12} | {noisy_ssim:>12} | {denoised_psnr:>14} | {denoised_ssim:>14} | {psnr_delta:>10} | {ssim_delta:>10}")
    
    print("-" * 100)
    
    # Calculate averages
    noisy_psnrs = [r['noisy_psnr'] for r in results if 'noisy_psnr' in r]
    noisy_ssims = [r['noisy_ssim'] for r in results if 'noisy_ssim' in r]
    denoised_psnrs = [r.get('denoised_psnr', r.get('denoised_band_psnr')) for r in results if 'denoised_psnr' in r or 'denoised_band_psnr' in r]
    denoised_ssims = [r.get('denoised_ssim', r.get('denoised_band_ssim')) for r in results if 'denoised_ssim' in r or 'denoised_band_ssim' in r]
    
    if noisy_psnrs:
        avg_noisy_psnr = np.mean(noisy_psnrs)
        avg_noisy_ssim = np.mean(noisy_ssims)
        print(f"{'AVERAGE':<15} | {avg_noisy_psnr:>12.2f} | {avg_noisy_ssim:>12.4f}", end="")
        
        if denoised_psnrs:
            avg_denoised_psnr = np.mean(denoised_psnrs)
            avg_denoised_ssim = np.mean(denoised_ssims)
            psnr_imp = avg_denoised_psnr - avg_noisy_psnr
            ssim_imp = avg_denoised_ssim - avg_noisy_ssim
            print(f" | {avg_denoised_psnr:>14.2f} | {avg_denoised_ssim:>14.4f} | {psnr_imp:>+10.2f} | {ssim_imp:>+10.4f}")
        else:
            print()
    
    print("=" * 100)
    
    return results


if __name__ == "__main__":
    evaluate_all()
    
