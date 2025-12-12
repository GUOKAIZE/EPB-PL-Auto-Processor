"""
Simple tests for the spectrum_analyzer module

Run with: python test_spectrum_analyzer.py
"""

import numpy as np
from spectrum_analyzer import (
    gaussian,
    smooth_data,
    detect_peak_direct_max,
    detect_peak_gaussian_full,
    detect_peak_gaussian_focused
)


def test_gaussian():
    """Test Gaussian function"""
    x = np.linspace(600, 620, 100)
    y = gaussian(x, amplitude=1000, center=610, sigma=2, offset=100)
    
    # Check that peak is at center
    max_idx = np.argmax(y)
    assert abs(x[max_idx] - 610) < 0.1, "Peak should be at center"
    print("✓ Gaussian function test passed")


def test_smooth_data():
    """Test smoothing functions"""
    # Create test data with noise
    x = np.linspace(600, 620, 100)
    y = gaussian(x, amplitude=1000, center=610, sigma=2, offset=100) + np.random.normal(0, 10, 100)
    
    # Test all smoothing methods
    y_savgol = smooth_data(y, method='savgol', window_size=11)
    y_ma = smooth_data(y, method='moving_average', window_size=11)
    y_gauss = smooth_data(y, method='gaussian', gaussian_sigma=1.0)
    
    assert len(y_savgol) == len(y), "Savgol smoothing should preserve length"
    assert len(y_ma) == len(y), "Moving average should preserve length"
    assert len(y_gauss) == len(y), "Gaussian smoothing should preserve length"
    print("✓ Smoothing functions test passed")


def test_peak_detection():
    """Test peak detection methods"""
    # Create test data with a clear peak
    x = np.linspace(600, 620, 200)
    y = gaussian(x, amplitude=1000, center=610, sigma=2, offset=100)
    y_smooth = smooth_data(y, method='savgol', window_size=11)
    
    # Test direct max
    result1 = detect_peak_direct_max(x, y_smooth)
    assert abs(result1['position'] - 610) < 0.5, "Direct max should find peak near 610"
    
    # Test Gaussian full
    result2 = detect_peak_gaussian_full(x, y_smooth)
    if result2['success']:
        assert abs(result2['position'] - 610) < 1.0, "Gaussian full should find peak near 610"
    
    # Test Gaussian focused
    result3 = detect_peak_gaussian_focused(x, y_smooth, focus_min=608, focus_max=612)
    if result3['success']:
        assert abs(result3['position'] - 610) < 1.0, "Gaussian focused should find peak near 610"
    
    print("✓ Peak detection methods test passed")


def run_tests():
    """Run all tests"""
    print("Running tests...")
    print("-" * 40)
    
    try:
        test_gaussian()
        test_smooth_data()
        test_peak_detection()
        
        print("-" * 40)
        print("All tests passed! ✓")
        return True
    except AssertionError as e:
        print(f"Test failed: {e}")
        return False
    except Exception as e:
        print(f"Error during testing: {e}")
        return False


if __name__ == '__main__':
    run_tests()

