"""
Test hardware monitoring functionality.
Run this to verify GPU monitoring is working correctly.
"""

from ndi_bias_correction.hardware_monitor import HardwareMonitor


def main():
    print("=" * 60)
    print("Hardware Monitor Test")
    print("=" * 60)
    print()
    
    monitor = HardwareMonitor()
    
    if not monitor.cuda_available:
        print("❌ CUDA not available - no GPUs detected")
        return
    
    print(f"✓ CUDA available: {monitor.gpu_count} GPU(s) detected")
    
    if not monitor.nvml_available:
        print("❌ NVML not available - GPU monitoring disabled")
        print("   Install pynvml: conda install -c conda-forge pynvml")
        return
    
    print("✓ NVML available - GPU monitoring enabled")
    print()
    
    # Get current metrics
    metrics = monitor.get_metrics()
    
    if not metrics:
        print("❌ Failed to read GPU metrics")
        return
    
    # Group metrics by GPU
    print("Current GPU Metrics:")
    print("-" * 60)
    
    for gpu_id in range(monitor.gpu_count):
        print(f"\nGPU {gpu_id}:")
        
        # Temperature
        temp = metrics.get(f'gpu{gpu_id}_temperature_C')
        if temp is not None:
            print(f"  🌡️  Temperature: {temp:.1f}°C")
        
        # Utilization
        util = metrics.get(f'gpu{gpu_id}_utilization_%')
        mem_util = metrics.get(f'gpu{gpu_id}_memory_utilization_%')
        if util is not None and mem_util is not None:
            print(f"  📊 Utilization: {util:.1f}% (Memory: {mem_util:.1f}%)")
        
        # Memory
        mem_used = metrics.get(f'gpu{gpu_id}_memory_used_MB')
        mem_total = metrics.get(f'gpu{gpu_id}_memory_total_MB')
        if mem_used is not None and mem_total is not None:
            mem_percent = (mem_used / mem_total) * 100
            print(f"  💾 Memory: {mem_used:.0f}MB / {mem_total:.0f}MB ({mem_percent:.1f}%)")
        
        # Power
        power = metrics.get(f'gpu{gpu_id}_power_W')
        if power is not None:
            print(f"  ⚡ Power: {power:.1f}W")
        
        # Clocks
        sm_clock = metrics.get(f'gpu{gpu_id}_clock_sm_MHz')
        mem_clock = metrics.get(f'gpu{gpu_id}_clock_memory_MHz')
        if sm_clock is not None and mem_clock is not None:
            print(f"  🕐 Clocks: SM {sm_clock}MHz, Memory {mem_clock}MHz")
    
    print()
    print("-" * 60)
    print(f"✅ Hardware monitoring working correctly!")
    print(f"   All {len(metrics)} metrics collected successfully")
    print()
    
    # Cleanup
    monitor.shutdown()


if __name__ == "__main__":
    main()
