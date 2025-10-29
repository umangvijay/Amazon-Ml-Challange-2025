#!/usr/bin/env python3
"""
Dependency Installation Script for ML Pricing Pipeline
This script helps resolve compatibility issues with sentence-transformers and huggingface-hub
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def fix_sentence_transformers_compatibility():
    """Fix sentence-transformers compatibility issues"""
    print("🚀 Fixing SentenceTransformers compatibility issues...")
    
    commands = [
        # Uninstall problematic packages
        ("pip uninstall -y sentence-transformers transformers huggingface-hub", "Removing conflicting packages"),
        
        # Install compatible versions
        ("pip install 'huggingface-hub>=0.15.0,<0.20.0'", "Installing compatible huggingface-hub"),
        ("pip install 'transformers>=4.21.0,<4.40.0'", "Installing compatible transformers"),
        ("pip install 'sentence-transformers>=2.2.0,<2.3.0'", "Installing compatible sentence-transformers"),
    ]
    
    success = True
    for command, description in commands:
        if not run_command(command, description):
            success = False
            break
    
    return success

def install_pytorch():
    """Install PyTorch with appropriate backend"""
    print("\n🔥 Installing PyTorch...")
    
    # Check if CUDA is available
    try:
        import torch
        if torch.cuda.is_available():
            print("✅ PyTorch with CUDA already available")
            return True
    except ImportError:
        pass
    
    # Install CPU version (safer for compatibility)
    success = run_command(
        "pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu",
        "Installing PyTorch (CPU version)"
    )
    
    if not success:
        # Fallback to regular pip install
        success = run_command("pip install torch torchvision", "Installing PyTorch (fallback)")
    
    return success

def install_requirements():
    """Install requirements from file"""
    requirements_file = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    
    if not os.path.exists(requirements_file):
        print("❌ requirements.txt not found")
        return False
    
    return run_command(f"pip install -r {requirements_file}", "Installing requirements")

def test_imports():
    """Test if critical imports work"""
    print("\n🧪 Testing imports...")
    
    tests = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
        ("xgboost", "xgboost"),
        ("lightgbm", "lightgbm"),
        ("catboost", "catboost"),
        ("torch", "PyTorch"),
        ("sentence_transformers", "SentenceTransformers"),
    ]
    
    results = {}
    for module, name in tests:
        try:
            __import__(module)
            print(f"✅ {name} - OK")
            results[name] = True
        except ImportError as e:
            print(f"❌ {name} - FAILED: {e}")
            results[name] = False
    
    return results

def main():
    print("="*60)
    print("🚀 ML Pricing Pipeline - Dependency Installer")
    print("="*60)
    
    # Step 1: Upgrade pip
    run_command("python -m pip install --upgrade pip", "Upgrading pip")
    
    # Step 2: Fix sentence-transformers compatibility
    if not fix_sentence_transformers_compatibility():
        print("\n⚠️  SentenceTransformers installation failed, but pipeline can still run without it")
    
    # Step 3: Install PyTorch
    if not install_pytorch():
        print("\n⚠️  PyTorch installation failed, but pipeline can still run without it")
    
    # Step 4: Install other requirements
    if not install_requirements():
        print("\n❌ Failed to install some requirements")
    
    # Step 5: Test imports
    results = test_imports()
    
    # Summary
    print("\n" + "="*60)
    print("📋 INSTALLATION SUMMARY")
    print("="*60)
    
    core_packages = ["pandas", "numpy", "scikit-learn", "xgboost", "lightgbm", "catboost"]
    optional_packages = ["PyTorch", "SentenceTransformers"]
    
    core_success = all(results.get(pkg, False) for pkg in core_packages)
    optional_success = sum(results.get(pkg, False) for pkg in optional_packages)
    
    if core_success:
        print("✅ Core packages installed successfully!")
        print("✅ Basic ML pipeline functionality available")
        
        if optional_success == 2:
            print("✅ All optional packages available - full deep learning features enabled")
        elif optional_success == 1:
            print("⚠️  Some deep learning packages missing - partial features available")
        else:
            print("⚠️  Deep learning packages missing - using lightweight mode only")
            
        print("\n🎉 Ready to run the ML pipeline!")
        print("\n📖 Usage examples:")
        print("   python run_optimized_pipeline.py --mode fast")
        print("   python run_optimized_pipeline.py --mode balanced")
        print("   python run_optimized_pipeline.py --mode accurate --deep-features")
        
    else:
        print("❌ Some core packages failed to install")
        print("Please check the error messages above and try manual installation")
        
    return core_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
