"""
Basic Usage Example - Demonstrating image processing operations
"""

import numpy as np
from numpy_vision import ImageProcessor, benchmark_operations
from numpy_vision.utils import create_test_image


def main():
    print("="*60)
    print("NUMPY VISION SUITE - Basic Usage Example")
    print("="*60)
    
    # Create a synthetic test image
    print("\n1. Creating test image...")
    image = create_test_image((256, 256), pattern='gradient')
    print(f"   Image shape: {image.shape}")
    print(f"   Image range: [{image.min():.3f}, {image.max():.3f}]")
    
    # Initialize processor
    processor = ImageProcessor(image)
    
    # Apply Gaussian blur
    print("\n2. Applying Gaussian blur...")
    blurred = processor.gaussian_blur(kernel_size=5, sigma=1.0)
    print(f"   Blurred image shape: {blurred.shape}")
    
    # Apply Sobel edge detection
    print("\n3. Applying Sobel edge detection...")
    magnitude, direction = processor.sobel_edge_detection()
    print(f"   Edge magnitude shape: {magnitude.shape}")
    print(f"   Edge direction shape: {direction.shape}")
    print(f"   Max edge strength: {magnitude.max():.3f}")
    
    # Reset and apply bilateral filter
    print("\n4. Applying bilateral filter...")
    processor.reset()
    filtered = processor.bilateral_filter(kernel_size=5)
    print(f"   Filtered image shape: {filtered.shape}")
    
    # Run benchmarks
    print("\n5. Running performance benchmarks...")
    benchmark_operations((256, 256))
    
    print("\n✓ Basic usage demonstration complete!")


if __name__ == "__main__":
    main()