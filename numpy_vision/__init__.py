"""
NumPy Vision Suite - Advanced Image Processing & Dimensionality Reduction Library
"""

from .image_processing import ImageProcessor
from .compression import PCACompressor, ImageCompressor
from .utils import benchmark_operations

__version__ = "1.0.0"
__author__ = "Amit Kumar Verma"
__all__ = ["ImageProcessor", "PCACompressor", "ImageCompressor", "benchmark_operations"]