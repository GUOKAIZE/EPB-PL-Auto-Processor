"""
Spectrum Analyzer - Peak Detection and Analysis Tool

This module provides functions for analyzing spectroscopic data including:
- Data smoothing (Savitzky-Golay, Moving Average, Gaussian)
- Peak detection using multiple methods
- Batch processing of multiple files
- Visualization and statistical analysis
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from typing import Tuple, Optional, Dict, List
import warnings


def gaussian(x: np.ndarray, amplitude: float, center: float, sigma: float, offset: float) -> np.ndarray:
    """
    Gaussian function: A * exp(-(x - μ)² / (2σ²)) + offset
    
    Parameters:
    -----------
    x : np.ndarray
        Wavelength values
    amplitude : float
        Peak amplitude
    center : float
        Peak center position
    sigma : float
        Standard deviation
    offset : float
        Baseline offset
        
    Returns:
    --------
    np.ndarray
        Gaussian function values
    """
    return amplitude * np.exp(-(x - center)**2 / (2 * sigma**2)) + offset


def read_spectrum(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read spectrum data from a tab-separated text file.
    
    Parameters:
    -----------
    file_path : str
        Path to the data file
        
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]
        Wavelength and intensity arrays
    """
    data = pd.read_csv(file_path, sep='\t', header=None, names=['Wavelength', 'Intensity'])
    return data['Wavelength'].values, data['Intensity'].values


def smooth_data(y: np.ndarray, method: str = 'savgol', 
                window_size: int = 21, poly_order: int = 3, 
                gaussian_sigma: float = 2.0) -> np.ndarray:
    """
    Apply smoothing to spectral data.
    
    Parameters:
    -----------
    y : np.ndarray
        Intensity values
    method : str
        Smoothing method: 'savgol', 'moving_average', or 'gaussian'
    window_size : int
        Window size for smoothing (must be odd for Savitzky-Golay)
    poly_order : int
        Polynomial order for Savitzky-Golay filter
    gaussian_sigma : float
        Standard deviation for Gaussian smoothing
        
    Returns:
    --------
    np.ndarray
        Smoothed intensity values
    """
    if method == 'savgol':
        window = window_size if window_size % 2 == 1 else window_size + 1
        return savgol_filter(y, window_length=window, polyorder=poly_order)
    elif method == 'moving_average':
        return pd.Series(y).rolling(window=window_size, center=True).mean().values
    elif method == 'gaussian':
        return gaussian_filter1d(y, sigma=gaussian_sigma)
    else:
        raise ValueError(f"Unknown smoothing method: {method}")


def detect_peak_direct_max(x: np.ndarray, y: np.ndarray) -> Dict:
    """
    Method 1: Direct maximum peak detection.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavelength values
    y : np.ndarray
        Intensity values (should be smoothed)
        
    Returns:
    --------
    Dict
        Dictionary containing peak position and intensity
    """
    max_idx = np.argmax(y)
    return {
        'position': x[max_idx],
        'intensity': y[max_idx],
        'method': 'Direct Maximum'
    }


def detect_peak_gaussian_full(x: np.ndarray, y: np.ndarray) -> Dict:
    """
    Method 2: Gaussian fit on full spectrum.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavelength values
    y : np.ndarray
        Intensity values (should be smoothed)
        
    Returns:
    --------
    Dict
        Dictionary containing peak parameters and fit quality
    """
    # Find approximate peak position
    peaks, properties = find_peaks(y, height=np.max(y) * 0.5, distance=50)
    if len(peaks) > 0:
        peak_idx = peaks[np.argmax(y[peaks])]
        initial_center = x[peak_idx]
        initial_amplitude = y[peak_idx] - np.min(y)
    else:
        peak_idx = np.argmax(y)
        initial_center = x[peak_idx]
        initial_amplitude = y[peak_idx] - np.min(y)
    
    initial_sigma = 1.0
    initial_offset = np.min(y)
    
    # Try fitting without bounds first
    try:
        popt, pcov = curve_fit(
            gaussian, x, y,
            p0=[initial_amplitude, initial_center, initial_sigma, initial_offset],
            maxfev=10000
        )
    except:
        # Try with bounds
        bounds = ([0, x.min(), 0.1, np.min(y) * 0.5],
                  [np.max(y) * 2, x.max(), 10, np.max(y)])
        try:
            popt, pcov = curve_fit(
                gaussian, x, y,
                p0=[initial_amplitude, initial_center, initial_sigma, initial_offset],
                bounds=bounds,
                maxfev=10000
            )
        except Exception as e:
            return {
                'position': np.nan,
                'intensity': np.nan,
                'fwhm': np.nan,
                'r_squared': 0.0,
                'method': 'Gaussian Full Spectrum',
                'success': False
            }
    
    fitted_amplitude, fitted_center, fitted_sigma, fitted_offset = popt
    peak_intensity = fitted_amplitude + fitted_offset
    fwhm = 2 * np.sqrt(2 * np.log(2)) * fitted_sigma
    
    # Calculate R-squared
    y_pred = gaussian(x, *popt)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {
        'position': fitted_center,
        'intensity': peak_intensity,
        'fwhm': fwhm,
        'r_squared': r_squared,
        'method': 'Gaussian Full Spectrum',
        'success': True,
        'fit_params': popt
    }


def detect_peak_gaussian_focused(x: np.ndarray, y: np.ndarray, 
                                  focus_min: float = 610.0, 
                                  focus_max: float = 618.0) -> Dict:
    """
    Method 3: Gaussian fit on focused region.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavelength values
    y : np.ndarray
        Intensity values (should be smoothed)
    focus_min : float
        Minimum wavelength for focused region
    focus_max : float
        Maximum wavelength for focused region
        
    Returns:
    --------
    Dict
        Dictionary containing peak parameters and fit quality
    """
    focus_mask = (x >= focus_min) & (x <= focus_max)
    
    if np.sum(focus_mask) < 10:
        return {
            'position': np.nan,
            'intensity': np.nan,
            'fwhm': np.nan,
            'r_squared': 0.0,
            'method': 'Gaussian Focused',
            'success': False
        }
    
    x_focus = x[focus_mask]
    y_focus = y[focus_mask]
    
    # Find peak in focused region
    focus_max_idx = np.argmax(y_focus)
    focus_initial_center = x_focus[focus_max_idx]
    focus_initial_amplitude = y_focus[focus_max_idx] - np.min(y_focus)
    focus_initial_sigma = 1.0
    focus_initial_offset = np.min(y_focus)
    
    # Try fitting without bounds first
    try:
        popt, pcov = curve_fit(
            gaussian, x_focus, y_focus,
            p0=[focus_initial_amplitude, focus_initial_center, 
                focus_initial_sigma, focus_initial_offset],
            maxfev=10000
        )
    except:
        # Try with bounds
        bounds = ([0, focus_min, 0.1, np.min(y_focus) * 0.5],
                  [np.max(y_focus) * 2, focus_max, 10, np.max(y_focus)])
        try:
            popt, pcov = curve_fit(
                gaussian, x_focus, y_focus,
                p0=[focus_initial_amplitude, focus_initial_center,
                    focus_initial_sigma, focus_initial_offset],
                bounds=bounds,
                maxfev=10000
            )
        except Exception as e:
            return {
                'position': np.nan,
                'intensity': np.nan,
                'fwhm': np.nan,
                'r_squared': 0.0,
                'method': 'Gaussian Focused',
                'success': False
            }
    
    fitted_amplitude, fitted_center, fitted_sigma, fitted_offset = popt
    peak_intensity = fitted_amplitude + fitted_offset
    fwhm = 2 * np.sqrt(2 * np.log(2)) * fitted_sigma
    
    # Calculate R-squared
    y_pred = gaussian(x_focus, *popt)
    ss_res = np.sum((y_focus - y_pred) ** 2)
    ss_tot = np.sum((y_focus - np.mean(y_focus)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {
        'position': fitted_center,
        'intensity': peak_intensity,
        'fwhm': fwhm,
        'r_squared': r_squared,
        'method': 'Gaussian Focused',
        'success': True,
        'fit_params': popt
    }


def analyze_single_file(file_path: str, smoothing_method: str = 'savgol',
                        window_size: int = 21, poly_order: int = 3,
                        focus_min: float = 610.0, focus_max: float = 618.0) -> Dict:
    """
    Analyze a single spectrum file using all three peak detection methods.
    
    Parameters:
    -----------
    file_path : str
        Path to the spectrum file
    smoothing_method : str
        Smoothing method to use
    window_size : int
        Window size for smoothing
    poly_order : int
        Polynomial order for Savitzky-Golay
    focus_min : float
        Minimum wavelength for focused region
    focus_max : float
        Maximum wavelength for focused region
        
    Returns:
    --------
    Dict
        Dictionary containing results from all three methods
    """
    x, y_raw = read_spectrum(file_path)
    y_smoothed = smooth_data(y_raw, method=smoothing_method, 
                             window_size=window_size, poly_order=poly_order)
    
    results = {
        'file_path': file_path,
        'method1': detect_peak_direct_max(x, y_smoothed),
        'method2': detect_peak_gaussian_full(x, y_smoothed),
        'method3': detect_peak_gaussian_focused(x, y_smoothed, focus_min, focus_max),
        'wavelength': x,
        'intensity_raw': y_raw,
        'intensity_smoothed': y_smoothed
    }
    
    return results


def batch_analyze(directory: str, file_range: Tuple[int, int] = (1, 50),
                  file_pattern: str = '{}.txt', smoothing_method: str = 'savgol',
                  window_size: int = 21, poly_order: int = 3,
                  focus_min: float = 610.0, focus_max: float = 618.0) -> pd.DataFrame:
    """
    Batch analyze multiple spectrum files.
    
    Parameters:
    -----------
    directory : str
        Directory containing the files
    file_range : Tuple[int, int]
        Range of file numbers to process (start, end inclusive)
    file_pattern : str
        Pattern for file names (use {} for file number)
    smoothing_method : str
        Smoothing method to use
    window_size : int
        Window size for smoothing
    poly_order : int
        Polynomial order for Savitzky-Golay
    focus_min : float
        Minimum wavelength for focused region
    focus_max : float
        Maximum wavelength for focused region
        
    Returns:
    --------
    pd.DataFrame
        DataFrame containing results from all files
    """
    results = []
    failed_files = []
    
    start, end = file_range
    for file_num in range(start, end + 1):
        file_path = os.path.join(directory, file_pattern.format(file_num))
        
        if not os.path.exists(file_path):
            failed_files.append(file_num)
            continue
        
        try:
            analysis = analyze_single_file(
                file_path, smoothing_method, window_size, 
                poly_order, focus_min, focus_max
            )
            
            results.append({
                'File': file_num,
                'Pos_Max': analysis['method1']['position'],
                'Int_Max': analysis['method1']['intensity'],
                'Pos_GaussFull': analysis['method2']['position'],
                'Int_GaussFull': analysis['method2']['intensity'],
                'R²_GaussFull': analysis['method2']['r_squared'],
                'Pos_GaussFocus': analysis['method3']['position'],
                'Int_GaussFocus': analysis['method3']['intensity'],
                'R²_GaussFocus': analysis['method3']['r_squared']
            })
        except Exception as e:
            print(f"Error processing file {file_num}: {e}")
            failed_files.append(file_num)
    
    if failed_files:
        print(f"Warning: Failed to process {len(failed_files)} files: {failed_files}")
    
    return pd.DataFrame(results)


def calculate_statistics(df: pd.DataFrame) -> Dict:
    """
    Calculate statistics for peak detection results.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with peak detection results
        
    Returns:
    --------
    Dict
        Dictionary containing statistics for each method
    """
    stats = {}
    
    for col in df.columns:
        if col == 'File':
            continue
        values = df[col].dropna()
        if len(values) > 0:
            stats[col] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'count': len(values)
            }
    
    return stats


def plot_smoothing_comparison(x: np.ndarray, y_raw: np.ndarray,
                              window_size: int = 21, poly_order: int = 3,
                              gaussian_sigma: float = 2.0) -> None:
    """
    Plot comparison of different smoothing methods.
    
    Parameters:
    -----------
    x : np.ndarray
        Wavelength values
    y_raw : np.ndarray
        Raw intensity values
    window_size : int
        Window size for smoothing
    poly_order : int
        Polynomial order for Savitzky-Golay
    gaussian_sigma : float
        Standard deviation for Gaussian smoothing
    """
    smoothed_savgol = smooth_data(y_raw, 'savgol', window_size, poly_order)
    smoothed_ma = smooth_data(y_raw, 'moving_average', window_size)
    smoothed_gaussian = smooth_data(y_raw, 'gaussian', gaussian_sigma=gaussian_sigma)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Full spectrum
    ax1.plot(x, y_raw, label='Original Data', linewidth=1.5, alpha=0.6, 
             color='black', linestyle='--')
    ax1.plot(x, smoothed_savgol, label=f'Savitzky-Golay (window={window_size}, poly={poly_order})',
             linewidth=2, color='red', alpha=0.8)
    ax1.plot(x, smoothed_ma, label=f'Moving Average (window={window_size})',
             linewidth=2, color='blue', alpha=0.8)
    ax1.plot(x, smoothed_gaussian, label=f'Gaussian (σ={gaussian_sigma})',
             linewidth=2, color='green', alpha=0.8)
    ax1.set_xlabel('Wavelength (nm)', fontsize=12)
    ax1.set_ylabel('Intensity', fontsize=12)
    ax1.set_title('Full Spectrum Comparison', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Zoomed view
    wavelength_mask = (x >= 612) & (x <= 616)
    ax2.plot(x[wavelength_mask], y_raw[wavelength_mask], 
             label='Original Data', linewidth=1.5, alpha=0.6, 
             color='black', linestyle='--')
    ax2.plot(x[wavelength_mask], smoothed_savgol[wavelength_mask],
             label=f'Savitzky-Golay', linewidth=2.5, color='red', alpha=0.9)
    ax2.plot(x[wavelength_mask], smoothed_ma[wavelength_mask],
             label=f'Moving Average', linewidth=2.5, color='blue', alpha=0.9)
    ax2.plot(x[wavelength_mask], smoothed_gaussian[wavelength_mask],
             label=f'Gaussian', linewidth=2.5, color='green', alpha=0.9)
    ax2.set_xlabel('Wavelength (nm)', fontsize=12)
    ax2.set_ylabel('Intensity', fontsize=12)
    ax2.set_title('Zoomed View: 613-616 nm Region', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(612, 616)
    
    plt.tight_layout()
    plt.show()


def plot_peak_comparison(results: Dict) -> None:
    """
    Plot comparison of all three peak detection methods.
    
    Parameters:
    -----------
    results : Dict
        Results dictionary from analyze_single_file
    """
    x = results['wavelength']
    y = results['intensity_smoothed']
    m1 = results['method1']
    m2 = results['method2']
    m3 = results['method3']
    
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Full spectrum
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x, y, 'b-', label='Smoothed Data', linewidth=2, alpha=0.7)
    ax1.axvline(m1['position'], color='blue', linestyle='--', linewidth=2,
                label=f"Method 1: Direct Max ({m1['position']:.4f} nm)")
    
    if m2['success']:
        x_fit = np.linspace(x.min(), x.max(), 1000)
        y_fit = gaussian(x_fit, *m2['fit_params'])
        ax1.plot(x_fit, y_fit, 'r--', label='Method 2: Gauss Full', 
                linewidth=2.5, alpha=0.8)
        ax1.axvline(m2['position'], color='red', linestyle=':', linewidth=2,
                   label=f"Peak: {m2['position']:.4f} nm")
    
    if m3['success']:
        x_fit = np.linspace(610, 618, 500)
        y_fit = gaussian(x_fit, *m3['fit_params'])
        ax1.plot(x_fit, y_fit, 'g--', label='Method 3: Gauss Focus',
                linewidth=2.5, alpha=0.8)
        ax1.axvline(m3['position'], color='green', linestyle=':', linewidth=2,
                   label=f"Peak: {m3['position']:.4f} nm")
    
    ax1.set_xlabel('Wavelength (nm)', fontsize=12)
    ax1.set_ylabel('Intensity', fontsize=12)
    ax1.set_title('Full Spectrum: All Three Methods', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Peak position comparison
    ax2 = fig.add_subplot(gs[1, 0])
    methods = ['Method 1\n(Direct Max)', 'Method 2\n(Gauss Full)', 'Method 3\n(Gauss Focus)']
    positions = [m1['position']]
    if m2['success']:
        positions.append(m2['position'])
    else:
        positions.append(None)
    if m3['success']:
        positions.append(m3['position'])
    else:
        positions.append(None)
    
    colors = ['blue', 'red', 'green']
    valid_positions = [p for p in positions if p is not None]
    valid_methods = [methods[i] for i, p in enumerate(positions) if p is not None]
    bars = ax2.bar(range(len(valid_positions)), valid_positions,
                   color=[colors[i] for i, p in enumerate(positions) if p is not None], alpha=0.7)
    ax2.set_xticks(range(len(valid_positions)))
    ax2.set_xticklabels(valid_methods, fontsize=10)
    ax2.set_ylabel('Peak Position (nm)', fontsize=12)
    ax2.set_title('Peak Position Comparison', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, pos in zip(bars, valid_positions):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{pos:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Peak intensity comparison
    ax3 = fig.add_subplot(gs[1, 1])
    intensities = [m1['intensity']]
    if m2['success']:
        intensities.append(m2['intensity'])
    else:
        intensities.append(None)
    if m3['success']:
        intensities.append(m3['intensity'])
    else:
        intensities.append(None)
    
    valid_intensities = [i for i in intensities if i is not None]
    bars = ax3.bar(range(len(valid_intensities)), valid_intensities,
                   color=[colors[i] for i, val in enumerate(intensities) if val is not None], alpha=0.7)
    ax3.set_xticks(range(len(valid_intensities)))
    ax3.set_xticklabels([methods[i] for i, val in enumerate(intensities) if val is not None], fontsize=10)
    ax3.set_ylabel('Peak Intensity', fontsize=12)
    ax3.set_title('Peak Intensity Comparison', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, intensity in zip(bars, valid_intensities):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{intensity:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Results summary
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    results_text = f"""
PEAK DETECTION RESULTS
{'='*50}

METHOD 1: Direct Maximum
  Position: {m1['position']:.6f} nm
  Intensity: {m1['intensity']:.2f}

METHOD 2: Gaussian Full Spectrum
"""
    if m2['success']:
        results_text += f"""  Position: {m2['position']:.6f} nm
  Intensity: {m2['intensity']:.2f}
  FWHM: {m2['fwhm']:.6f} nm
  R²: {m2['r_squared']:.6f}
"""
    else:
        results_text += "  Fitting failed\n"
    
    results_text += "\nMETHOD 3: Gaussian Focused (610-618 nm)\n"
    if m3['success']:
        results_text += f"""  Position: {m3['position']:.6f} nm
  Intensity: {m3['intensity']:.2f}
  FWHM: {m3['fwhm']:.6f} nm
  R²: {m3['r_squared']:.6f}
"""
    else:
        results_text += "  Fitting failed\n"
    
    ax4.text(0.05, 0.95, results_text, fontsize=10, family='monospace',
            verticalalignment='top', transform=ax4.transAxes)
    
    plt.suptitle('Peak Detection: Three Methods Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.show()


def plot_batch_results(df: pd.DataFrame, title: str = "") -> None:
    """
    Plot batch analysis results.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Results DataFrame from batch_analyze
    title : str
        Title for the plots
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    
    # Peak position comparison
    valid_max = ~np.isnan(df['Pos_Max'])
    valid_gauss_full = ~np.isnan(df['Pos_GaussFull'])
    valid_gauss_focus = ~np.isnan(df['Pos_GaussFocus'])
    
    ax1.scatter(df['File'][valid_max], df['Pos_Max'][valid_max],
               c=df['Int_Max'][valid_max], cmap='Blues', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 1: Direct Max', marker='o')
    ax1.scatter(df['File'][valid_gauss_full], df['Pos_GaussFull'][valid_gauss_full],
               c=df['Int_GaussFull'][valid_gauss_full], cmap='Reds', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 2: Gauss Full', marker='s')
    ax1.scatter(df['File'][valid_gauss_focus], df['Pos_GaussFocus'][valid_gauss_focus],
               c=df['Int_GaussFocus'][valid_gauss_focus], cmap='Greens', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 3: Gauss Focus', marker='^')
    ax1.set_xlabel('File Number', fontsize=12)
    ax1.set_ylabel('Peak Position (nm)', fontsize=12)
    ax1.set_title(f'{title}\nPeak Position: Method Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Peak intensity comparison
    ax2.scatter(df['File'][valid_max], df['Int_Max'][valid_max],
               c=df['Pos_Max'][valid_max], cmap='Blues', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 1: Direct Max', marker='o')
    ax2.scatter(df['File'][valid_gauss_full], df['Int_GaussFull'][valid_gauss_full],
               c=df['Pos_GaussFull'][valid_gauss_full], cmap='Reds', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 2: Gauss Full', marker='s')
    ax2.scatter(df['File'][valid_gauss_focus], df['Int_GaussFocus'][valid_gauss_focus],
               c=df['Pos_GaussFocus'][valid_gauss_focus], cmap='Greens', s=80, alpha=0.7,
               edgecolors='black', linewidth=0.5, label='Method 3: Gauss Focus', marker='^')
    ax2.set_xlabel('File Number', fontsize=12)
    ax2.set_ylabel('Peak Intensity (a.u.)', fontsize=12)
    ax2.set_title(f'{title}\nPeak Intensity: Method Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

