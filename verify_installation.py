#!/usr/bin/env python3
"""
Installation Verification Script for PPE Detection Project
Checks if all required packages are properly installed
"""

import sys
import importlib.util
from pathlib import Path

def check_package(package_name, import_name=None):
    """Check if a package is installed and importable"""
    if import_name is None:
        import_name = package_name
    
    try:
        if importlib.util.find_spec(import_name) is not None:
            module = __import__(import_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✅ {package_name}: {version}")
            return True
        else:
            print(f"❌ {package_name}: Not found")
            return False
    except ImportError:
        print(f"❌ {package_name}: Import error")
        return False

def check_gpu_support():
    """Check CUDA/GPU support"""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print("✅ CUDA: Available")
            print(f"   GPU Count: {gpu_count}")
            print(f"   GPU Name: {gpu_name}")
            return True
        else:
            print("⚠️  CUDA: Not available (CPU training only)")
            return False
    except ImportError:
        print("❌ PyTorch: Not installed")
        return False

def main():
    """Run installation verification"""
    print("🔍 PPE Detection Project - Installation Verification")
    print("=" * 55)
    
    # Required packages
    packages = [
        ('ultralytics', 'ultralytics'),
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('opencv-python', 'cv2'),
        ('PyYAML', 'yaml'),
        ('matplotlib', 'matplotlib'),
        ('numpy', 'numpy'),
        ('Pillow', 'PIL')
    ]
    
    # Check packages
    print("\n📦 Package Installation Status:")
    all_good = True
    for package_name, import_name in packages:
        if not check_package(package_name, import_name):
            all_good = False
    
    print("\n🔧 Hardware Support:")
    gpu_available = check_gpu_support()
    
    print("\n📋 Summary:")
    if all_good:
        print("✅ All required packages are installed!")
        if gpu_available:
            print("🚀 GPU acceleration is available - ready for fast training!")
        else:
            print("⚠️  CPU training only - training will be slower")
        print("\n🎯 You can now run the PPE detection training notebook!")
    else:
        print("❌ Some packages are missing. Please install them using:")
        print("   pip install -r requirements.txt")
    
    print("\n" + "=" * 55)

if __name__ == "__main__":
    main()
