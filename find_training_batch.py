#!/usr/bin/env python3
"""
Find optimal batch size for actual YOLOv8 training (not just inference)
Tests the full training pipeline including gradients and optimizer states
"""

import torch
import logging
from ultralytics import YOLO
import gc

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_training_batch_size(start_batch=4, max_batch=20, step=2):
    """Test actual training memory usage with different batch sizes"""
    
    # Check GPU
    if not torch.cuda.is_available():
        logger.error("CUDA not available!")
        return
    
    device = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(device)
    total_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3
    
    logger.info(f"🔍 Finding optimal training batch size...")
    logger.info(f"GPU: {gpu_name}")
    logger.info(f"Total VRAM: {total_memory:.2f}GB")
    
    # Load model
    model = YOLO('yolov8s.pt')
    model.to('cuda')
    
    # Test data path
    data_path = 'dataset_70_15_15/data.yaml'
    
    max_working_batch = 0
    
    for batch_size in range(start_batch, max_batch + 1, step):
        try:
            # Clear cache
            torch.cuda.empty_cache()
            gc.collect()
            
            logger.info(f"Testing batch size {batch_size}...")
            
            # Try actual training step
            results = model.train(
                data=data_path,
                epochs=1,
                batch=batch_size,
                imgsz=640,
                device='cuda',
                workers=0,
                amp=True,
                cache=False,
                save=False,
                plots=False,
                verbose=False,
                exist_ok=True,
                project='temp_test',
                name='batch_test'
            )
            
            # Check memory usage
            memory_used = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            utilization = (memory_reserved / total_memory) * 100
            
            logger.info(f"✅ Batch {batch_size}: Used {memory_used:.2f}GB, Reserved {memory_reserved:.2f}GB ({utilization:.1f}%)")
            max_working_batch = batch_size
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                logger.error(f"❌ Batch {batch_size}: Out of memory")
                break
            else:
                logger.error(f"❌ Batch {batch_size}: Error - {e}")
                break
        except Exception as e:
            logger.error(f"❌ Batch {batch_size}: Unexpected error - {e}")
            break
        finally:
            # Cleanup
            torch.cuda.empty_cache()
            gc.collect()
    
    # Recommendations
    logger.info(f"\n🎯 Maximum training batch size: {max_working_batch}")
    
    if max_working_batch > 0:
        conservative = max(4, max_working_batch - 2)
        aggressive = max_working_batch
        
        logger.info(f"\n🚀 TRAINING RECOMMENDATIONS:")
        logger.info(f"• Conservative batch: {conservative}")
        logger.info(f"• Optimal batch: {aggressive}")
        logger.info(f"• Use workers=0 to avoid memory conflicts")
        logger.info(f"• Use amp=True for efficiency")
        logger.info(f"• Use cache='disk' to save RAM for training")
        
    return max_working_batch

if __name__ == "__main__":
    max_batch = test_training_batch_size(start_batch=4, max_batch=20, step=2)
    print(f"\nRecommended batch size for training: {max(4, max_batch-2) if max_batch > 0 else 4}")
