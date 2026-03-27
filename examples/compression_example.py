"""
Image Compression Example - Demonstrating PCA-based image compression
"""

import numpy as np
from numpy_vision import ImageCompressor, PCACompressor
from numpy_vision.utils import create_test_image, calculate_psnr


def main():
    print("="*60)
    print("NUMPY VISION SUITE - Image Compression Example")
    print("="*60)
    
    # Create test image
    print("\n1. Creating test image...")
    image = create_test_image((256, 256), pattern='checkerboard')
    print(f"   Original image size: {image.nbytes / 1024:.2f} KB")
    
    # Initialize compressor
    print("\n2. Initializing image compressor...")
    compressor = ImageCompressor(patch_size=8, n_components=16)
    print(f"   Patch size: {compressor.patch_size}x{compressor.patch_size}")
    print(f"   Components per patch: {compressor.n_components}")
    
    # Compress image
    print("\n3. Compressing image...")
    compressed, metadata = compressor.compress(image)
    compressed_size = compressed.nbytes / 1024
    print(f"   Compressed data size: {compressed_size:.2f} KB")
    
    # Calculate compression ratio
    original_size = image.nbytes / 1024
    compression_ratio = original_size / compressed_size
    print(f"   Compression ratio: {compression_ratio:.2f}x")
    
    # Decompress image
    print("\n4. Decompressing image...")
    reconstructed = compressor.decompress(compressed, metadata)
    print(f"   Reconstructed image size: {reconstructed.nbytes / 1024:.2f} KB")
    
    # Calculate quality metrics
    print("\n5. Calculating quality metrics...")
    psnr = calculate_psnr(image, reconstructed)
    mse = np.mean((image - reconstructed) ** 2)
    print(f"   PSNR: {psnr:.2f} dB")
    print(f"   MSE: {mse:.6f}")
    
    # Demonstrate PCA on data
    print("\n6. Demonstrating PCA compression on data matrix...")
    data = np.random.rand(500, 128)
    pca = PCACompressor(variance_threshold=0.95)
    pca.fit(data)
    
    transformed = pca.transform(data)
    reconstructed_data = pca.inverse_transform(transformed)
    
    print(f"   Original data shape: {data.shape}")
    print(f"   Compressed data shape: {transformed.shape}")
    print(f"   Compression ratio: {pca.compression_ratio():.2f}x")
    print(f"   Explained variance: {pca.explained_variance_ratio[:5].sum():.3f}")
    
    print("\n✓ Compression demonstration complete!")


if __name__ == "__main__":
    main()