"""
Utility functions for benchmarking and helper operations
"""

import numpy as np
import time
from typing import Tuple
from .image_processing import ImageProcessor
from .compression import PCACompressor


def benchmark_operations(image_size: Tuple[int, int] = (512, 512)):
    """
    Benchmark NumPy operations to demonstrate optimization.
    """
    print("\n" + "="*60)
    print("NUMPY PERFORMANCE BENCHMARKS")
    print("="*60)
    
    # Create test image
    image = np.random.rand(*image_size).astype(np.float32)
    processor = ImageProcessor(image)
    
    # Benchmark Gaussian blur
    start = time.time()
    processor.gaussian_blur(kernel_size=5)
    blur_time = time.time() - start
    print(f"Gaussian Blur (5x5):     {blur_time:.4f}s")
    
    # Benchmark Sobel
    start = time.time()
    processor.sobel_edge_detection()
    sobel_time = time.time() - start
    print(f"Sobel Edge Detection:    {sobel_time:.4f}s")
    
    # Benchmark PCA
    data = np.random.rand(1000, 256).astype(np.float32)
    pca = PCACompressor(n_components=32)
    
    start = time.time()
    pca.fit(data)
    fit_time = time.time() - start
    
    start = time.time()
    transformed = pca.transform(data)
    transform_time = time.time() - start
    
    print(f"PCA Fit (1000x256):      {fit_time:.4f}s")
    print(f"PCA Transform:           {transform_time:.4f}s")
    print(f"Compression Ratio:       {pca.compression_ratio():.2f}x")
    
    print("="*60 + "\n")
    
    
def create_test_image(size: Tuple[int, int] = (256, 256), 
                      pattern: str = 'gradient') -> np.ndarray:
    """
    Create synthetic test images.
    
    Args:
        size: (height, width) of the image
        pattern: 'gradient', 'checkerboard', or 'random'
        
    Returns:
        Test image as numpy array
    """
    h, w = size
    
    if pattern == 'gradient':
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        X, Y = np.meshgrid(x, y)
        return (X * Y).astype(np.float32)
    
    elif pattern == 'checkerboard':
        tile_size = 32
        rows = h // tile_size
        cols = w // tile_size
        checker = np.kron([[1, 0] * (cols//2 + 1)[:cols], 
                           [0, 1] * (cols//2 + 1)[:cols]] * (rows//2 + 1)[:rows], 
                          np.ones((tile_size, tile_size)))
        return checker[:h, :w].astype(np.float32)
    
    else:  # random
        return np.random.rand(h, w).astype(np.float32)


def calculate_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio between two images.
    
    Args:
        original: Original image array
        reconstructed: Reconstructed image array
        
    Returns:
        PSNR value in dB
    """
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 1.0 if original.max() <= 1.0 else 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr