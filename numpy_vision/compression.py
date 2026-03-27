"""
Compression Module - PCA-based image compression
"""

import numpy as np
from typing import Optional, Tuple


class PCACompressor:
    """
    Principal Component Analysis for dimensionality reduction and compression.
    """
    
    def __init__(self, n_components: Optional[int] = None, 
                 variance_threshold: float = 0.95):
        """
        Args:
            n_components: Number of components (if None, use variance_threshold)
            variance_threshold: Fraction of variance to retain (0-1)
        """
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.U = None
        self.S = None
        self.V = None
        self.mean = None
        self.n_components_selected = None
        self.explained_variance_ratio = None
    
    def fit(self, X: np.ndarray) -> 'PCACompressor':
        """
        Fit PCA on data.
        
        Args:
            X: Data matrix (N_samples x N_features)
            
        Returns:
            Self for method chaining
        """
        # Center the data (vectorized subtraction with broadcasting)
        self.mean = X.mean(axis=0)
        X_centered = X - self.mean
        
        # SVD decomposition
        self.U, self.S, self.V = np.linalg.svd(X_centered, full_matrices=False)
        
        # Calculate explained variance ratio (vectorized division)
        variance = (self.S ** 2) / (X.shape[0] - 1)
        total_variance = variance.sum()
        self.explained_variance_ratio = variance / total_variance
        
        # Select number of components
        if self.n_components is None:
            cumsum_var = np.cumsum(self.explained_variance_ratio)
            self.n_components_selected = np.argmax(cumsum_var >= self.variance_threshold) + 1
        else:
            self.n_components_selected = self.n_components
        
        print(f"PCA: Selected {self.n_components_selected} components")
        print(f"Variance explained: {self.explained_variance_ratio[:self.n_components_selected].sum():.4f}")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to lower-dimensional space.
        
        Args:
            X: Data to transform (N_samples x N_features)
            
        Returns:
            Transformed data (N_samples x n_components)
        """
        if self.U is None:
            raise ValueError("Must fit PCA before transform")
        
        X_centered = X - self.mean
        return X_centered @ self.V[:self.n_components_selected, :].T
    
    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        """
        Reconstruct data from lower-dimensional representation.
        
        Args:
            X_transformed: Transformed data (N_samples x n_components)
            
        Returns:
            Reconstructed data (N_samples x N_features)
        """
        if self.V is None:
            raise ValueError("Must fit PCA before inverse_transform")
        
        X_reconstructed = X_transformed @ self.V[:self.n_components_selected, :]
        return X_reconstructed + self.mean
    
    def compression_ratio(self) -> float:
        """Calculate compression ratio achieved."""
        if self.V is None:
            raise ValueError("Must fit PCA first")
        original_features = self.V.shape[0]
        compressed_features = self.n_components_selected
        return original_features / compressed_features


class ImageCompressor:
    """
    Image compression using PCA on image patches.
    """
    
    def __init__(self, patch_size: int = 8, n_components: int = 32):
        """
        Initialize image compressor.
        
        Args:
            patch_size: Size of image patches (patch_size x patch_size)
            n_components: Number of PCA components per patch
        """
        self.patch_size = patch_size
        self.n_components = n_components
        self.pca = PCACompressor(n_components=n_components)
        self.original_shape = None
        self.pad_shape = None
    
    def compress(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Compress image using patch-based PCA.
        
        Args:
            image: Input image (H x W or H x W x 3)
            
        Returns:
            Tuple of (compressed_data, metadata)
        """
        self.original_shape = image.shape
        
        # Handle multi-channel images
        if image.ndim == 3:
            return self._compress_color(image)
        else:
            return self._compress_grayscale(image)
    
    def _compress_grayscale(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Compress grayscale image."""
        H, W = image.shape
        
        # Pad image to be divisible by patch_size
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        
        image_padded = np.pad(image, ((0, pad_h), (0, pad_w)), mode='edge')
        self.pad_shape = image_padded.shape
        
        # Extract patches and reshape
        patches = self._extract_patches(image_padded)
        
        # Fit PCA and transform
        self.pca.fit(patches)
        compressed = self.pca.transform(patches)
        
        metadata = {
            'original_shape': self.original_shape,
            'padded_shape': self.pad_shape,
            'patch_size': self.patch_size,
            'n_components': self.n_components
        }
        
        return compressed, metadata
    
    def _compress_color(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Compress color image by processing each channel separately."""
        H, W, C = image.shape
        compressed_channels = []
        
        for c in range(C):
            channel = image[:, :, c]
            comp, meta = self._compress_grayscale(channel)
            compressed_channels.append(comp)
        
        compressed = np.stack(compressed_channels, axis=-1)
        
        meta = {
            'original_shape': self.original_shape,
            'padded_shape': self.pad_shape,
            'patch_size': self.patch_size,
            'n_components': self.n_components,
            'channels': C
        }
        
        return compressed, meta
    
    def _extract_patches(self, image: np.ndarray) -> np.ndarray:
        """
        Extract patches from image.
        
        Args:
            image: Input image
            
        Returns:
            Patches array (N_patches x patch_size^2)
        """
        H, W = image.shape
        ps = self.patch_size
        
        # Reshape to separate patch dimensions
        image_reshaped = image.reshape(
            H // ps, ps, W // ps, ps
        ).transpose(0, 2, 1, 3).reshape(-1, ps * ps)
        
        return image_reshaped
    
    def decompress(self, compressed: np.ndarray, metadata: dict) -> np.ndarray:
        """
        Decompress image.
        
        Args:
            compressed: Compressed data
            metadata: Metadata from compression
            
        Returns:
            Reconstructed image
        """
        ps = metadata['patch_size']
        pad_h, pad_w = metadata['padded_shape']
        orig_h, orig_w = metadata['original_shape']
        
        if metadata.get('channels', 1) > 1:
            return self._decompress_color(compressed, metadata)
        
        # Reconstruct patches
        patches_reconstructed = self.pca.inverse_transform(compressed)
        
        # Reshape back to image
        n_patches_h = pad_h // ps
        n_patches_w = pad_w // ps
        
        image = patches_reconstructed.reshape(
            n_patches_h, n_patches_w, ps, ps
        ).transpose(0, 2, 1, 3).reshape(pad_h, pad_w)
        
        # Remove padding
        return image[:orig_h, :orig_w]
    
    def _decompress_color(self, compressed: np.ndarray, metadata: dict) -> np.ndarray:
        """Decompress color image."""
        channels = []
        for c in range(metadata['channels']):
            comp_channel = compressed[:, :, c] if compressed.ndim == 3 else compressed[..., c]
            
            # Save current PCA and create new one for this channel
            saved_pca = self.pca
            self.pca = PCACompressor(n_components=metadata['n_components'])
            
            # Reconstruct channel
            patches_reconstructed = self.pca.inverse_transform(comp_channel)
            
            ps = metadata['patch_size']
            pad_h, pad_w = metadata['padded_shape']
            orig_h, orig_w = metadata['original_shape']
            
            n_patches_h = pad_h // ps
            n_patches_w = pad_w // ps
            
            image = patches_reconstructed.reshape(
                n_patches_h, n_patches_w, ps, ps
            ).transpose(0, 2, 1, 3).reshape(pad_h, pad_w)
            
            channels.append(image[:orig_h, :orig_w])
            
            # Restore original PCA
            self.pca = saved_pca
        
        return np.stack(channels, axis=2)