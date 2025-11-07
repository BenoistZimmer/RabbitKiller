"""
Hardware monitoring for TensorBoard logging.
Tracks GPU temperature, utilization, memory usage, etc.
"""

import torch
from typing import Dict, Optional


class HardwareMonitor:
    """Monitor hardware metrics for logging to TensorBoard."""
    
    def __init__(self):
        """Initialize hardware monitor. Checks if CUDA and monitoring available."""
        self.cuda_available = torch.cuda.is_available()
        self.nvml_available = False
        
        if self.cuda_available:
            try:
                # Try new package name first, fall back to old for compatibility
                try:
                    import pynvml  # nvidia-ml-py package
                except ImportError:
                    import pynvml  # Old package name
                
                pynvml.nvmlInit()
                self.nvml_available = True
                self.pynvml = pynvml
                
                # Get handles for all GPUs
                self.gpu_count = torch.cuda.device_count()
                self.gpu_handles = []
                for i in range(self.gpu_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    self.gpu_handles.append(handle)
                    
            except (ImportError, Exception) as e:
                print(f"⚠️  NVML not available for hardware monitoring: {e}")
                print("   Install nvidia-ml-py: pip install nvidia-ml-py")
                self.nvml_available = False
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Get current hardware metrics.
        
        Returns:
            Dictionary of metric_name -> value suitable for TensorBoard logging.
            Returns empty dict if monitoring not available.
        """
        if not self.cuda_available or not self.nvml_available:
            return {}
        
        metrics = {}
        
        try:
            for gpu_id, handle in enumerate(self.gpu_handles):
                # Temperature (Celsius)
                temp = self.pynvml.nvmlDeviceGetTemperature(
                    handle, self.pynvml.NVML_TEMPERATURE_GPU
                )
                metrics[f"gpu{gpu_id}_temperature_C"] = temp
                
                # Utilization (percentage)
                util = self.pynvml.nvmlDeviceGetUtilizationRates(handle)
                metrics[f"gpu{gpu_id}_utilization_%"] = util.gpu
                metrics[f"gpu{gpu_id}_memory_utilization_%"] = util.memory
                
                # Memory usage (MB)
                mem_info = self.pynvml.nvmlDeviceGetMemoryInfo(handle)
                metrics[f"gpu{gpu_id}_memory_used_MB"] = mem_info.used / (1024**2)
                metrics[f"gpu{gpu_id}_memory_total_MB"] = mem_info.total / (1024**2)
                metrics[f"gpu{gpu_id}_memory_free_MB"] = mem_info.free / (1024**2)
                
                # Power usage (Watts)
                try:
                    power = self.pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW -> W
                    metrics[f"gpu{gpu_id}_power_W"] = power
                except:
                    pass  # Some GPUs don't support power monitoring
                
                # Clock speeds (MHz)
                try:
                    sm_clock = self.pynvml.nvmlDeviceGetClockInfo(
                        handle, self.pynvml.NVML_CLOCK_SM
                    )
                    mem_clock = self.pynvml.nvmlDeviceGetClockInfo(
                        handle, self.pynvml.NVML_CLOCK_MEM
                    )
                    metrics[f"gpu{gpu_id}_clock_sm_MHz"] = sm_clock
                    metrics[f"gpu{gpu_id}_clock_memory_MHz"] = mem_clock
                except:
                    pass  # Some GPUs don't support clock monitoring
                
        except Exception as e:
            print(f"⚠️  Error reading hardware metrics: {e}")
            return {}
        
        return metrics
    
    def shutdown(self):
        """Cleanup NVML resources."""
        if self.nvml_available:
            try:
                self.pynvml.nvmlShutdown()
            except:
                pass


def log_hardware_metrics(writer, step: int, monitor: Optional[HardwareMonitor] = None):
    """
    Log hardware metrics to TensorBoard.
    
    Args:
        writer: TensorBoard SummaryWriter
        step: Current training step/epoch
        monitor: HardwareMonitor instance (creates new one if None)
    """
    if monitor is None:
        monitor = HardwareMonitor()
    
    metrics = monitor.get_metrics()
    
    for metric_name, value in metrics.items():
        writer.add_scalar(f"Hardware/{metric_name}", value, step)
