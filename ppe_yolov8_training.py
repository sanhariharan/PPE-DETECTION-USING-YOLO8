#!/usr/bin/env python3
"""
PPE YOLOv8 Training Script - RTX 4060 Optimized
===============================================
Clean, focused script with proper testing and logging.
Tests everything before committing to full training.
"""

import os
import sys
import time
import logging
import traceback
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('ppe_training.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class PPETrainer:
    def __init__(self):
        """Initialize PPE Training Pipeline"""
        self.workspace = Path.cwd()
        self.model = None
        self.config = self._get_training_config()
        self.class_names = [
            'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 
            'NO-Safety Vest', 'Person', 'Safety Cone', 
            'Safety Vest', 'machinery', 'vehicle'
        ]
        
    def _get_training_config(self):
        """Get optimized training configuration for RTX 4060 - Stable Performance"""
        return {
            'model_size': 'yolov8s',      # Small model for better accuracy
            'imgsz': 640,                 # Higher resolution for better accuracy
            'batch': 16,                  # Safe batch size for training (not just inference)
            'epochs': 5,                  # Quick test first
            'workers': 0,                 # Avoid multiprocessing memory issues
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'amp': True,                  # Enable mixed precision for speed
            'half': False,                # Keep FP32 for stability
            'cache': 'disk',              # Use disk caching to save RAM for gradients
            'close_mosaic': 0,            # Disable mosaic early stopping for better training
            'lr0': 0.01,                  # Optimized learning rate
            'lrf': 0.01,                  # Lower final LR for better convergence
            'momentum': 0.937,            # Standard momentum
            'weight_decay': 0.0005,       # L2 regularization
            'optimizer': 'AdamW',         # Better optimizer for accuracy
            'cos_lr': True,               # Cosine learning rate schedule
            'warmup_epochs': 3,           # Warmup for stability
            'warmup_momentum': 0.8,       # Warmup momentum
            'warmup_bias_lr': 0.1,        # Warmup bias learning rate
            'patience': 100,              # Higher patience for better results
            'save_period': 10,            # Save every 10 epochs
            'plots': True,                # Generate training plots
            'val': True,                  # Validation during training
            'seed': 42,                   # Reproducibility
            'project': 'ppe_runs',        # Output directory
            'name': 'test_run',           # Run name
        }
    
    def test_environment(self):
        """Test 1: Environment and Dependencies"""
        logger.info("[TEST 1] Environment Check")
        
        try:
            # Check Python version
            python_version = sys.version
            logger.info(f"[OK] Python: {python_version}")
            
            # Check PyTorch and CUDA
            torch_version = torch.__version__
            cuda_available = torch.cuda.is_available()
            logger.info(f"[OK] PyTorch: {torch_version}")
            logger.info(f"[OK] CUDA Available: {cuda_available}")
            
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                logger.info(f"[OK] GPU: {gpu_name}")
                logger.info(f"[OK] GPU Memory: {gpu_memory:.1f} GB")
            
            # Test YOLO import
            from ultralytics import YOLO
            logger.info("[OK] Ultralytics imported successfully")
            
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Environment test failed: {e}")
            return False
    
    def test_dataset(self):
        """Test 2: Dataset Validation"""
        logger.info("[TEST 2] Dataset Check")
        
        try:
            # Find data.yaml
            data_yaml_paths = [
                self.workspace / 'dataset_70_15_15' / 'data.yaml',
                self.workspace / 'data.yaml'
            ]
            
            data_yaml_path = None
            for path in data_yaml_paths:
                if path.exists():
                    data_yaml_path = path
                    break
            
            if not data_yaml_path:
                raise FileNotFoundError("data.yaml not found")
            
            logger.info(f"[OK] Found data.yaml: {data_yaml_path}")
            
            # Load and validate data.yaml
            with open(data_yaml_path, 'r', encoding='utf-8') as f:
                data_config = yaml.safe_load(f)
            
            logger.info(f"[OK] Classes: {data_config.get('nc', 'Unknown')} classes")
            logger.info(f"[OK] Names: {data_config.get('names', [])}")
            
            # Check dataset paths
            for split in ['train', 'val', 'test']:
                if split in data_config:
                    split_path = Path(data_config[split])
                    if not split_path.is_absolute():
                        split_path = data_yaml_path.parent / split_path
                    
                    if split_path.exists():
                        image_count = len(list(split_path.rglob('*.jpg'))) + len(list(split_path.rglob('*.png')))
                        logger.info(f"[OK] {split}: {image_count} images")
                    else:
                        logger.warning(f"[WARN] {split} path not found: {split_path}")
            
            self.data_yaml_path = str(data_yaml_path)
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Dataset test failed: {e}")
            return False
    
    def test_model_loading(self):
        """Test 3: Model Loading"""
        logger.info("[TEST 3] Model Loading")
        
        try:
            model_name = f"{self.config['model_size']}.pt"
            logger.info(f"Loading model: {model_name}")
            
            self.model = YOLO(model_name)
            logger.info("[OK] Model loaded successfully")
            logger.info(f"[OK] Model type: {type(self.model)}")
            
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Model loading failed: {e}")
            return False
    
    def test_gpu_memory(self):
        """Test 4: GPU Memory Test"""
        logger.info("[TEST 4] GPU Memory Test")
        
        if not torch.cuda.is_available():
            logger.info("[OK] Using CPU - skipping GPU test")
            return True
        
        try:
            # Clear GPU cache
            torch.cuda.empty_cache()
            
            # Test basic GPU operation
            test_tensor = torch.randn(100, 100).cuda()
            result = test_tensor.sum()
            logger.info(f"[OK] Basic GPU test passed: {result.item():.2f}")
            
            # Test batch processing simulation
            batch_size = self.config['batch']
            img_size = self.config['imgsz']
            test_batch = torch.randn(batch_size, 3, img_size, img_size).cuda()
            
            logger.info(f"[OK] Batch simulation passed: {test_batch.shape}")
            
            # Clean up
            del test_tensor, test_batch
            torch.cuda.empty_cache()
            
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] GPU memory test failed: {e}")
            logger.info("[INFO] Switching to CPU mode")
            self.config['device'] = 'cpu'
            return True  # Continue with CPU
    
    def test_training_dry_run(self):
        """Test 5: Training Dry Run (1 epoch)"""
        logger.info("[TEST 5] Training Dry Run")
        
        try:
            if not self.model:
                raise ValueError("Model not loaded")
            
            # Prepare training arguments
            train_args = {
                'data': self.data_yaml_path,
                'epochs': 1,  # Just 1 epoch for testing
                'batch': self.config['batch'],
                'imgsz': self.config['imgsz'],
                'device': self.config['device'],
                'workers': self.config['workers'],
                'amp': self.config['amp'],
                'cache': self.config['cache'],
                'close_mosaic': self.config.get('close_mosaic', 10),
                'lr0': self.config['lr0'],
                'lrf': self.config['lrf'],
                'momentum': self.config['momentum'],
                'weight_decay': self.config['weight_decay'],
                'optimizer': self.config['optimizer'],
                'cos_lr': self.config.get('cos_lr', False),
                'warmup_epochs': self.config.get('warmup_epochs', 3),
                'warmup_momentum': self.config.get('warmup_momentum', 0.8),
                'warmup_bias_lr': self.config.get('warmup_bias_lr', 0.1),
                'save_period': self.config.get('save_period', -1),
                'plots': self.config.get('plots', True),
                'val': self.config.get('val', True),
                'project': 'test_runs',
                'name': 'dry_run',
                'exist_ok': True,
                'verbose': True,
            }
            
            logger.info(f"Starting dry run with: {train_args}")
            
            # Run training for 1 epoch
            start_time = time.time()
            results = self.model.train(**train_args)
            end_time = time.time()
            
            duration = end_time - start_time
            logger.info(f"[OK] Dry run completed in {duration:.2f} seconds")
            logger.info(f"[OK] Results type: {type(results)}")
            
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Training dry run failed: {e}")
            logger.error(traceback.format_exc())
            return False
    
    def test_export(self):
        """Test 6: Model Export"""
        logger.info("[TEST 6] Export Test")
        
        try:
            if not self.model:
                raise ValueError("Model not loaded")
            
            # Test export to ONNX
            export_path = self.model.export(format='onnx', verbose=False)
            logger.info(f"[OK] ONNX export successful: {export_path}")
            
            # Clean up test export
            if Path(export_path).exists():
                Path(export_path).unlink()
                logger.info("[OK] Test export cleaned up")
            
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Export test failed: {e}")
            return False
    
    def run_all_tests(self):
        """Run all validation tests"""
        logger.info("🚀 Starting PPE YOLOv8 Validation Tests")
        logger.info("=" * 50)
        
        tests = [
            ("Environment", self.test_environment),
            ("Dataset", self.test_dataset),
            ("Model Loading", self.test_model_loading),
            ("GPU Memory", self.test_gpu_memory),
            ("Training Dry Run", self.test_training_dry_run),
            ("Export", self.test_export),
        ]
        
        results = {}
        for test_name, test_func in tests:
            try:
                results[test_name] = test_func()
            except Exception as e:
                logger.error(f"[FAIL] {test_name} test crashed: {e}")
                results[test_name] = False
            
            logger.info("-" * 30)
        
        # Summary
        logger.info("[SUMMARY] TEST RESULTS")
        logger.info("=" * 50)
        
        all_passed = True
        for test_name, passed in results.items():
            status = "PASS" if passed else "FAIL"
            logger.info(f"{test_name}: {status}")
            if not passed:
                all_passed = False
        
        if all_passed:
            logger.info("[SUCCESS] ALL TESTS PASSED! Ready for full training.")
            logger.info(f"Recommended config: {self.config}")
        else:
            logger.error("[WARN] Some tests failed. Fix issues before training.")
        
        return all_passed
    
    def train_full(self):
        """Run full training (only after all tests pass)"""
        logger.info("[TRAINING] Starting Full PPE Training")
        logger.info("=" * 50)
        
        try:
            # Update config for full training
            full_config = self.config.copy()
            full_config.update({
                'epochs': 80,              # Full training epochs
                'name': 'ppe_full_training',
                'project': 'ppe_production',
            })
            
            train_args = {
                'data': self.data_yaml_path,
                'epochs': full_config['epochs'],
                'batch': full_config['batch'],
                'imgsz': full_config['imgsz'],
                'device': full_config['device'],
                'workers': full_config['workers'],
                'amp': full_config['amp'],
                'cache': full_config['cache'],
                'close_mosaic': full_config.get('close_mosaic', 10),
                'lr0': full_config['lr0'],
                'lrf': full_config['lrf'],
                'momentum': full_config['momentum'],
                'weight_decay': full_config['weight_decay'],
                'optimizer': full_config['optimizer'],
                'cos_lr': full_config.get('cos_lr', False),
                'warmup_epochs': full_config.get('warmup_epochs', 3),
                'warmup_momentum': full_config.get('warmup_momentum', 0.8),
                'warmup_bias_lr': full_config.get('warmup_bias_lr', 0.1),
                'patience': full_config.get('patience', 50),
                'save_period': full_config.get('save_period', -1),
                'plots': full_config.get('plots', True),
                'val': full_config.get('val', True),
                'project': full_config['project'],
                'name': full_config['name'],
                'exist_ok': True,
                'verbose': True,
            }
            
            logger.info(f"Training config: {train_args}")
            
            start_time = time.time()
            results = self.model.train(**train_args)
            end_time = time.time()
            
            duration_hours = (end_time - start_time) / 3600
            logger.info(f"🎉 Training completed in {duration_hours:.2f} hours")
            
            # Export final model
            logger.info("[EXPORT] Exporting final model...")
            
            exports_dir = Path("exports")
            exports_dir.mkdir(exist_ok=True)
            
            # Export to different formats
            formats = ['onnx', 'torchscript', 'engine']
            for fmt in formats:
                try:
                    export_path = self.model.export(format=fmt)
                    logger.info(f"[OK] Exported {fmt}: {export_path}")
                except Exception as e:
                    logger.warning(f"[WARN] Failed to export {fmt}: {e}")
            
            logger.info("[SUCCESS] Full training pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"[FAIL] Full training failed: {e}")
            logger.error(traceback.format_exc())
            return False

def main():
    """Main execution function"""
    print("PPE YOLOv8 Training Pipeline")
    print("=" * 40)
    
    trainer = PPETrainer()
    
    # Run validation tests first
    if trainer.run_all_tests():
        print("\n" + "=" * 40)
        response = input("All tests passed! Run full training? (y/N): ").strip().lower()
        
        if response in ['y', 'yes']:
            trainer.train_full()
        else:
            print("Training skipped. Run this script again when ready.")
    else:
        print("\n[FAIL] Tests failed. Please fix issues before training.")
        print("Check the log file 'ppe_training.log' for details.")

if __name__ == "__main__":
    main()
