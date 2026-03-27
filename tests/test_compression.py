"""
Unit tests for compression functionality
"""

import unittest
import numpy as np
from numpy_vision import PCACompressor, ImageCompressor


class TestPCACompressor(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures."""
        self.data = np.random.rand(200, 50).astype(np.float32)
        self.pca = PCACompressor(n_components=10)
    
    def test_fit_transform(self):
        """Test PCA fitting and transformation."""
        self.pca.fit(self.data)
        transformed = self.pca.transform(self.data)
        self.assertEqual(transformed.shape, (200, 10))
        self.assertIsNotNone(self.pca.explained_variance_ratio)
        self.assertEqual(len(self.pca.explained_variance_ratio), 50)
    
    def test_inverse_transform(self):
        """Test reconstruction after PCA."""
        self.pca.fit(self.data)
        transformed = self.pca.transform(self.data)
        reconstructed = self.pca.inverse_transform(transformed)
        self.assertEqual(reconstructed.shape, self.data.shape)
        
        # Reconstruction should be close to original
        mse = np.mean((self.data - reconstructed) ** 2)
        self.assertLess(mse, 0.1)
    
    def test_variance_threshold(self):
        """Test automatic component selection."""
        pca = PCACompressor(variance_threshold=0.95)
        pca.fit(self.data)
        cumsum_var = np.cumsum(pca.explained_variance_ratio)
        self.assertGreaterEqual(cumsum_var[pca.n_components_selected - 1], 0.95)
    
    def test_compression_ratio(self):
        """Test compression ratio calculation."""
        self.pca.fit(self.data)
        ratio = self.pca.compression_ratio