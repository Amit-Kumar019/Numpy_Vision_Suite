"""
NumPy Vision Suite - Advanced Image Processing Library
"""

from setuptools import setup, find_packages

setup(
    name="numpy-vision-suite",
    version="1.0.0",
    author="Amit Kumar Verma",
    description="Advanced Image Processing & Dimensionality Reduction using NumPy",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=["numpy>=1.19.0"],
    extras_require={
        "dev": ["pytest>=7.0.0", "black>=22.0.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)