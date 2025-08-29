#!/usr/bin/env python3
"""
Find Maximum Batch Size for RTX 4060
Tests different batch sizes to find the maximum that fits in VRAM
"""

import torch
import gc
from ultralytics import YOLO
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_batch_size(batch_size, imgsz=640):
    """Test if a specific batch size works"""
    try:
        # Clear GPU memory
        torch.cuda.empty_cache()
        gc.collect()
        
        # Create dummy data
        dummy_images = torch.randn(batch_size, 3, imgsz, imgsz).cuda()
        
        # Load model
        model = YOLO('yolov8s.pt').cuda()
        
        # Test forward pass
        with torch.cuda.amp.autocast():
            results = model.model(dummy_images)
        
        # Get memory usage
        memory_used = torch.cuda.max_memory_allocated() / 1024**3  # GB
        memory_reserved = torch.cuda.max_memory_reserved() / 1024**3  # GB
        
        logger.info(f"✅ Batch {batch_size}: Used {memory_used:.2f}GB, Reserved {memory_reserved:.2f}GB")
        
        # Cleanup
        del dummy_images, model, results
        torch.cuda.empty_cache()
        gc.collect()
        
        return True, memory_used, memory_reserved
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            logger.error(f"❌ Batch {batch_size}: Out of memory")
            torch.cuda.empty_cache()
            gc.collect()
            return False, 0, 0
        else:
            raise e

def find_max_batch():
    """Binary search to find maximum batch size"""
    logger.info("🔍 Finding maximum batch size for RTX 4060...")
    logger.info(f"GPU: {torch.cuda.get_device_name()}")
    logger.info(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB")
    
    low, high = 1, 32
    max_working_batch = 1
    
    # Binary search
    while low <= high:
        mid = (low + high) // 2
        success, mem_used, mem_reserved = test_batch_size(mid)
        
        if success:
            max_working_batch = mid
            low = mid + 1
        else:
            high = mid - 1
    
    logger.info(f"🎯 Maximum stable batch size: {max_working_batch}")
    
    # Test a few sizes around the maximum
    logger.info("\n📊 Testing batch sizes around maximum:")
    for batch in range(max(1, max_working_batch - 2), max_working_batch + 3):
        success, mem_used, mem_reserved = test_batch_size(batch)
        if success:
            utilization = (mem_used / 8.6) * 100  # RTX 4060 has ~8.6GB
            logger.info(f"Batch {batch}: {utilization:.1f}% VRAM utilization")
    
    return max_working_batch

if __name__ == "__main__":
    if not torch.cuda.is_available():
        logger.error("CUDA not available!")
        exit(1)
    
    max_batch = find_max_batch()
    
    logger.info(f"\n🚀 RECOMMENDATIONS:")
    logger.info(f"• Max batch size: {max_batch}")
    logger.info(f"• Conservative batch: {max(1, max_batch - 1)}")
    logger.info(f"• Aggressive batch: {max_batch}")
    
    # Additional GPU optimization tips
    logger.info(f"\n⚡ GPU OPTIMIZATION TIPS:")
    logger.info(f"• Use batch size {max_batch} for maximum GPU utilization")
    logger.info(f"• Enable AMP (amp=True) for faster training")
    logger.info(f"• Use workers=0 to avoid CPU bottlenecks")
    logger.info(f"• Monitor GPU utilization with nvidia-smi or Task Manager")
