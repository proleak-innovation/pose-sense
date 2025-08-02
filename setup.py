"""
Setup script for PoseSense library.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="pose-sense",
    version="1.0.0",
    author="Proleak Innovation",
    author_email="center@proleakinnovation.com",
    description="Human pose detection and activity classification library using MediaPipe",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/proleak-innovation/pose-sense",
    project_urls={
        "Bug Tracker": "https://github.com/proleak-innovation/pose-sense/issues",
        "Documentation": "https://github.com/proleak-innovation/pose-sense",
        "Homepage": "https://proleakinnovation.com",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
    },
    keywords="pose detection, human pose, mediapipe, computer vision, activity classification",
    include_package_data=True,
    zip_safe=False,
)