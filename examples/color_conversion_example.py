"""
Color Space Conversion Example - Demonstrating RGB to HSV conversion
"""

import numpy as np
from numpy_vision import ImageProcessor
from numpy_vision.utils import create_test_image


def main():
    print("="*60)
    print("NUMPY VISION SUITE - Color Space Conversion Example")
    print("="*60)
    
    # Create synthetic RGB image
    print("\n1. Creating synthetic RGB image...")
    h, w = 256, 256
    # Create a colorful gradient
    r = np.linspace(0, 1, w).reshape(1, -1)
    g = np.linspace(0, 1, h).reshape(-1, 1)
    b = np.linspace(0.2, 0.8, w).reshape(1, -1) * np.linspace(0.2, 0.8, h).reshape(-1, 1)
    
    rgb_image = np.stack([r * np.ones((h, w)), 
                          g * np.ones((h, w)), 
                          b], axis=2)
    rgb_image = (rgb_image * 255).astype(np.float32)
    
    print(f"   RGB image shape: {rgb_image.shape}")
    print(f"   RGB range: [{rgb_image.min():.1f}, {rgb_image.max():.1f}]")
    
    # Initialize processor
    processor = ImageProcessor(rgb_image)
    
    # Convert to HSV
    print("\n2. Converting RGB to HSV...")
    hsv_image = processor.rgb_to_hsv()
    print(f"   HSV image shape: {hsv_image.shape}")
    print(f"   Hue range: [{hsv_image[:,:,0].min():.1f}, {hsv_image[:,:,0].max():.1f}]")
    print(f"   Saturation range: [{hsv_image[:,:,1].min():.3f}, {hsv_image[:,:,1].max():.3f}]")
    print(f"   Value range: [{hsv_image[:,:,2].min():.3f}, {hsv_image[:,:,2].max():.3f}]")
    
    # Modify saturation to create artistic effect
    print("\n3. Modifying saturation (increase by 20%)...")
    hsv_modified = hsv_image.copy()
    hsv_modified[:,:,1] = np.clip(hsv_modified[:,:,1] * 1.2, 0, 1)
    
    # Convert back to RGB
    print("\n4. Converting HSV back to RGB...")
    rgb_reconstructed = processor.hsv_to_rgb(hsv_modified)
    print(f"   Reconstructed RGB shape: {rgb_reconstructed.shape}")
    print(f"   RGB range: [{rgb_reconstructed.min():.1f}, {rgb_reconstructed.max():.1f}]")
    
    # Demonstrate color manipulation
    print("\n5. Color manipulation examples...")
    
    # Create a new processor with the HSV image
    hsv_only = np.stack([hsv_image[:,:,0], 
                         np.ones_like(hsv_image[:,:,0]), 
                         np.ones_like(hsv_image[:,:,0])], axis=2)
    
    # Different hue variations
    print("   - Full saturation with varying hue")
    for hue_shift in [0, 60, 120, 180, 240, 300]:
        hsv_shifted = hsv_only.copy()
        hsv_shifted[:,:,0] = (hsv_shifted[:,:,0] + hue_shift) % 360
        rgb_variant = processor.hsv_to_rgb(hsv_shifted)
        print(f"     Hue {hue_shift}°: RGB values - "
              f"R:{rgb_variant[128,128,0]:.1f}, "
              f"G:{rgb_variant[128,128,1]:.1f}, "
              f"B:{rgb_variant[128,128,2]:.1f}")
    
    print("\n✓ Color space conversion demonstration complete!")


if __name__ == "__main__":
    main()