# Spectrum Analyzer - Peak Detection and Analysis Tool

A Python toolkit for analyzing spectroscopic data with multiple peak detection methods, data smoothing, and batch processing capabilities.

## Features

- **Multiple Smoothing Methods**: Savitzky-Golay, Moving Average, and Gaussian smoothing
- **Three Peak Detection Methods**:
  1. Direct Maximum - Simple peak finding
  2. Gaussian Full Spectrum - Gaussian fit on entire spectrum
  3. Gaussian Focused - Gaussian fit on a focused wavelength region
- **Batch Processing**: Analyze multiple files automatically
- **Visualization**: Comprehensive plotting tools for results comparison
- **Statistical Analysis**: Calculate statistics for peak positions and intensities

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd EPB_自动抓取
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Single File Analysis

```python
from spectrum_analyzer import analyze_single_file, plot_peak_comparison

# Analyze a single file
results = analyze_single_file('1.txt')

# Print results
print(f"Method 1 (Direct Max): {results['method1']['position']:.4f} nm")
print(f"Method 2 (Gauss Full): {results['method2']['position']:.4f} nm")
print(f"Method 3 (Gauss Focus): {results['method3']['position']:.4f} nm")

# Plot comparison
plot_peak_comparison(results)
```

### Batch Analysis

```python
from spectrum_analyzer import batch_analyze, plot_batch_results, calculate_statistics

# Analyze multiple files
df = batch_analyze(
    directory='source/Sample40/Blink Junction 0.5saq_1gain 5%_614',
    file_range=(1, 50),
    file_pattern='{}.txt'
)

# Calculate statistics
stats = calculate_statistics(df)
print(stats)

# Plot results
plot_batch_results(df, title='Sample Analysis')
```

### Smoothing Comparison

```python
from spectrum_analyzer import read_spectrum, plot_smoothing_comparison

# Read data
x, y = read_spectrum('1.txt')

# Compare smoothing methods
plot_smoothing_comparison(x, y, window_size=21, poly_order=3)
```

### Custom Parameters

```python
# Analyze with custom parameters
results = analyze_single_file(
    '1.txt',
    smoothing_method='savgol',  # 'savgol', 'moving_average', or 'gaussian'
    window_size=21,
    poly_order=3,
    focus_min=610.0,  # Focused region minimum wavelength
    focus_max=618.0   # Focused region maximum wavelength
)
```

## Data Format

Input files should be tab-separated text files with two columns:
- Column 1: Wavelength (nm)
- Column 2: Intensity (arbitrary units)

Example:
```
627.080	1048.44
627.034	1044.13
626.989	1067.67
...
```

## Peak Detection Methods

### Method 1: Direct Maximum
Finds the wavelength with the maximum intensity value. Fast and simple, but sensitive to noise.

### Method 2: Gaussian Full Spectrum
Fits a Gaussian function to the entire spectrum. Provides FWHM and fit quality metrics (R²).

### Method 3: Gaussian Focused
Fits a Gaussian function to a focused wavelength region (default: 610-618 nm). Most accurate for well-defined peaks in a specific region.

## Output

The analysis returns a dictionary with:
- `method1`: Direct maximum results (position, intensity)
- `method2`: Gaussian full spectrum results (position, intensity, FWHM, R², success flag)
- `method3`: Gaussian focused results (position, intensity, FWHM, R², success flag)
- `wavelength`: Wavelength array
- `intensity_raw`: Raw intensity values
- `intensity_smoothed`: Smoothed intensity values

## Testing

Run the test suite to verify the installation:

```bash
python test_spectrum_analyzer.py
```

## Examples

See `example_usage.py` for detailed usage examples:

```bash
python example_usage.py
```

## Requirements

- Python 3.7+
- numpy >= 1.21.0
- pandas >= 1.3.0
- matplotlib >= 3.4.0
- scipy >= 1.7.0
- seaborn >= 0.11.0

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use this tool in your research, please cite appropriately.

