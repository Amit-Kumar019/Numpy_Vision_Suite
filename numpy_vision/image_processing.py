"""
Image Processing Module - Contains ImageProcessor class for image manipulation
"""

import numpy as np
from typing import Tuple


class ImageProcessor:
    """
    Advanced image processing with NumPy vectorization.
    """
    
    def __init__(self, image: np.ndarray):
        """
        Initialize with image array (H x W) for grayscale or (H x W x 3) for RGB.
        
        Args:
            image: NumPy array representing image pixel values (0-255)
        """
        if image.dtype != np.float32:
            self.image = image.astype(np.float32) / 255.0  # Normalize to [0, 1]
        else:
            self.image = image
        self.original = self.image.copy()
    
    def gaussian_blur(self, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian blur to the image."""
        # Create 1D Gaussian kernel
        x = np.arange(kernel_size) - kernel_size // 2
        gauss_1d = np.exp(-x**2 / (2 * sigma**2))
        gauss_1d /= gauss_1d.sum()
        
        # Create 2D kernel using outer product (broadcasting)
        kernel = np.outer(gauss_1d, gauss_1d)
        
        # Apply convolution
        return self._convolve2d(self.image, kernel)
    
    def sobel_edge_detection(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect edges using Sobel operators.
        
        Returns:
            Tuple of (magnitude, direction) edge maps
        """
        # Sobel kernels
        Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        Sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        
        # Convert to grayscale if RGB
        gray = self._to_grayscale(self.image)
        
        # Compute gradients
        Gx = self._convolve2d(gray, Sx)
        Gy = self._convolve2d(gray, Sy)
        
        # Magnitude and direction (vectorized)
        magnitude = np.sqrt(Gx**2 + Gy**2)
        direction = np.arctan2(Gy, Gx)
        
        return magnitude, direction
    
    def bilateral_filter(self, kernel_size: int = 5, sigma_spatial: float = 1.0,
                        sigma_intensity: float = 0.1) -> np.ndarray:
        """Apply bilateral filter for edge-preserving smoothing."""
        image = self.image.copy()
        radius = kernel_size // 2
        H, W = image.shape[:2]
        output = np.zeros_like(image)
        
        # Create coordinate grids for kernel
        x = np.arange(kernel_size) - radius
        y = np.arange(kernel_size) - radius
        X, Y = np.meshgrid(x, y)
        spatial_kernel = np.exp(-(X**2 + Y**2) / (2 * sigma_spatial**2))
        
        # Apply filter with advanced indexing
        for i in range(radius, H - radius):
            for j in range(radius, W - radius):
                # Extract patch
                patch = image[i-radius:i+radius+1, j-radius:j+radius+1]
                center = image[i, j]
                
                # Intensity kernel (vectorized)
                intensity_kernel = np.exp(-(patch - center)**2 / (2 * sigma_intensity**2))
                
                # Combined kernel
                kernel = spatial_kernel * intensity_kernel
                kernel /= kernel.sum()
                
                # Weighted average
                output[i, j] = (patch * kernel).sum()
        
        self.image = output
        return output
    
    def rgb_to_hsv(self) -> np.ndarray:
        """Convert RGB image to HSV color space."""
        if self.image.ndim == 2:
            raise ValueError("Image must be RGB (3 channels)")

        # Convert to float and normalize to 0-1 range
        R, G, B = self.image[:,:,0].astype(np.float32) / 255.0, \
                  self.image[:,:,1].astype(np.float32) / 255.0, \
                  self.image[:,:,2].astype(np.float32) / 255.0

        # Vectorized min and max
        V = np.maximum(R, np.maximum(G, B))
        Cmin = np.minimum(R, np.minimum(G, B))
        C = V - Cmin

        # Hue calculation (vectorized)
        H = np.zeros_like(V, dtype=np.float32)

        # When C is not zero
        mask_c = C > 0

        # Red is max
        mask_r = mask_c & (V == R)
        H[mask_r] = 60 * (((G[mask_r] - B[mask_r]) / C[mask_r]) % 6)

        # Green is max
        mask_g = mask_c & (V == G)
        H[mask_g] = 60 * (((B[mask_g] - R[mask_g]) / C[mask_g]) + 2)

        # Blue is max
        mask_b = mask_c & (V == B)
        H[mask_b] = 60 * (((R[mask_b] - G[mask_b]) / C[mask_b]) + 4)

        H = (H + 360) % 360

        # Saturation and Value
        S = np.where(V > 0, C / V, 0)

        return np.stack([H, S, V], axis=2)

    def hsv_to_rgb(self, hsv_image: np.ndarray) -> np.ndarray:
        """Convert HSV image back to RGB."""
        H, S, V = hsv_image[:,:,0], hsv_image[:,:,1], hsv_image[:,:,2]

        C = V * S
        X = C * (1 - np.abs((H / 60.0) % 2 - 1))
        m = V - C

        R_prime, G_prime, B_prime = np.zeros_like(H), np.zeros_like(H), np.zeros_like(H)

        # Cases for H
        idx0 = (0 <= H) & (H < 60)
        R_prime[idx0] = C[idx0]
        G_prime[idx0] = X[idx0]

        idx1 = (60 <= H) & (H < 120)
        R_prime[idx1] = X[idx1]
        G_prime[idx1] = C[idx1]

        idx2 = (120 <= H) & (H < 180)
        G_prime[idx2] = C[idx2]
        B_prime[idx2] = X[idx2]

        idx3 = (180 <= H) & (H < 240)
        G_prime[idx3] = X[idx3]
        B_prime[idx3] = C[idx3]

        idx4 = (240 <= H) & (H < 300)
        R_prime[idx4] = X[idx4]
        B_prime[idx4] = C[idx4]

        idx5 = (300 <= H) & (H < 360)
        R_prime[idx5] = C[idx5]
        B_prime[idx5] = X[idx5]

        R = (R_prime + m) * 255.0
        G = (G_prime + m) * 255.0
        B = (B_prime + m) * 255.0

        rgb_reconstructed = np.stack([R, G, B], axis=2)
        return np.clip(rgb_reconstructed, 0, 255).astype(np.uint8)
    
    def _convolve2d(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """2D convolution implementation."""
        k = kernel.shape[0]
        pad = k // 2
        
        # Pad image
        H, W = image.shape
        padded = np.pad(image, ((pad, pad), (pad, pad)), mode='reflect')
        
        output = np.zeros_like(image)
        
        # Vectorized convolution
        for i in range(H):
            for j in range(W):
                patch = padded[i:i+k, j:j+k]
                output[i, j] = np.sum(patch * kernel)
        
        return output
    
    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert RGB to grayscale using luminosity formula."""
        if image.ndim == 2:
            return image
        return 0.299 * image[:,:,0] + 0.587 * image[:,:,1] + 0.114 * image[:,:,2]
    
    def get_image(self) -> np.ndarray:
        """Get current image array."""
        return self.image
    
    def reset(self) -> None:
        """Reset to original image."""
        self.image = self.original.copy()
        