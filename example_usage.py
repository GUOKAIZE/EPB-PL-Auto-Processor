"""
Example usage of the Spectrum Analyzer

This script demonstrates how to use the spectrum_analyzer module
for single file analysis, batch processing, and visualization.
"""

from spectrum_analyzer import (
    analyze_single_file,
    batch_analyze,
    plot_peak_comparison,
    plot_batch_results,
    plot_smoothing_comparison,
    calculate_statistics,
    read_spectrum
)

def example_single_file():
    """Example: Analyze a single spectrum file"""
    print("=" * 60)
    print("Example 1: Single File Analysis")
    print("=" * 60)
    
    # Analyze a single file
    results = analyze_single_file('1.txt')
    
    # Print results
    print("\nPeak Detection Results:")
    print(f"Method 1 (Direct Max):")
    print(f"  Position: {results['method1']['position']:.4f} nm")
    print(f"  Intensity: {results['method1']['intensity']:.2f}")
    
    print(f"\nMethod 2 (Gaussian Full Spectrum):")
    if results['method2']['success']:
        print(f"  Position: {results['method2']['position']:.4f} nm")
        print(f"  Intensity: {results['method2']['intensity']:.2f}")
        print(f"  FWHM: {results['method2']['fwhm']:.4f} nm")
        print(f"  R²: {results['method2']['r_squared']:.4f}")
    else:
        print("  Fitting failed")
    
    print(f"\nMethod 3 (Gaussian Focused):")
    if results['method3']['success']:
        print(f"  Position: {results['method3']['position']:.4f} nm")
        print(f"  Intensity: {results['method3']['intensity']:.2f}")
        print(f"  FWHM: {results['method3']['fwhm']:.4f} nm")
        print(f"  R²: {results['method3']['r_squared']:.4f}")
    else:
        print("  Fitting failed")
    
    # Plot comparison
    plot_peak_comparison(results)


def example_batch_analysis():
    """Example: Batch analyze multiple files"""
    print("\n" + "=" * 60)
    print("Example 2: Batch Analysis")
    print("=" * 60)
    
    # Analyze multiple files
    df = batch_analyze(
        directory='source/Sample40/Blink Junction 0.5saq_1gain 5%_614',
        file_range=(1, 50),
        file_pattern='{}.txt'
    )
    
    print(f"\nProcessed {len(df)} files")
    print("\nFirst few results:")
    print(df.head(10))
    
    # Calculate and print statistics
    stats = calculate_statistics(df)
    print("\n" + "=" * 60)
    print("Statistics Summary")
    print("=" * 60)
    
    for col, stat in stats.items():
        print(f"\n{col}:")
        print(f"  Mean: {stat['mean']:.4f}")
        print(f"  Std: {stat['std']:.4f}")
        print(f"  Min: {stat['min']:.4f}")
        print(f"  Max: {stat['max']:.4f}")
        print(f"  Count: {stat['count']}")
    
    # Plot results
    plot_batch_results(df, title='Blink Junction 0.5saq_1gain 5%_614')


def example_smoothing_comparison():
    """Example: Compare different smoothing methods"""
    print("\n" + "=" * 60)
    print("Example 3: Smoothing Comparison")
    print("=" * 60)
    
    # Read data
    x, y = read_spectrum('1.txt')
    
    # Compare smoothing methods
    plot_smoothing_comparison(x, y, window_size=21, poly_order=3)


def example_custom_parameters():
    """Example: Using custom parameters"""
    print("\n" + "=" * 60)
    print("Example 4: Custom Parameters")
    print("=" * 60)
    
    # Analyze with custom parameters
    results = analyze_single_file(
        '1.txt',
        smoothing_method='savgol',
        window_size=25,  # Larger window for more smoothing
        poly_order=3,
        focus_min=610.0,
        focus_max=618.0
    )
    
    print(f"Peak position (Method 3): {results['method3']['position']:.4f} nm")
    print(f"R² value: {results['method3']['r_squared']:.4f}")


if __name__ == '__main__':
    # Run examples
    try:
        example_single_file()
    except FileNotFoundError:
        print("Warning: '1.txt' not found. Skipping single file example.")
    
    try:
        example_batch_analysis()
    except FileNotFoundError:
        print("Warning: Data directory not found. Skipping batch analysis example.")
    
    try:
        example_smoothing_comparison()
    except FileNotFoundError:
        print("Warning: '1.txt' not found. Skipping smoothing comparison example.")
    
    try:
        example_custom_parameters()
    except FileNotFoundError:
        print("Warning: '1.txt' not found. Skipping custom parameters example.")

