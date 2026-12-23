#!/usr/bin/env python3
"""
VeloGuard-Sim Benchmarking Suite

Comprehensive performance benchmarking for edge deployment readiness:
- Inference Latency (ms) per frame
- Frames Per Second (FPS)
- GFLOPs (Giga Floating Point Operations)
- Model Parameters
- Memory footprint

Usage:
    python benchmark.py                     # Quick benchmark
    python benchmark.py --iterations 500    # Extended benchmark
    python benchmark.py --device cuda       # Force GPU
    python benchmark.py --export-json       # Export results to JSON
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    sys.exit("Error: PyTorch not installed. Run: pip install torch")

try:
    from thop import profile, clever_format
except ImportError:
    sys.exit("Error: thop not installed. Run: pip install thop")

try:
    import psutil
except ImportError:
    psutil = None  # Optional


@dataclass
class BenchmarkResult:
    """Container for benchmark metrics."""

    # Model info
    model_name: str
    input_shape: Tuple[int, ...]
    device: str
    precision: str

    # Efficiency metrics
    parameters: int
    parameters_human: str
    gflops: float
    gflops_human: str
    model_size_mb: float

    # Latency metrics (all in milliseconds)
    warmup_iterations: int
    benchmark_iterations: int
    latency_mean_ms: float
    latency_std_ms: float
    latency_min_ms: float
    latency_max_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

    # Throughput
    fps_mean: float
    fps_theoretical_max: float

    # System info
    cpu_name: str
    gpu_name: Optional[str]
    memory_total_gb: float
    memory_model_mb: float

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "",
            "=" * 60,
            "       VELOGUARD-SIM BENCHMARK RESULTS",
            "=" * 60,
            "",
            "MODEL CONFIGURATION",
            "-" * 40,
            f"  Model:          {self.model_name}",
            f"  Input Shape:    {self.input_shape}",
            f"  Device:         {self.device}",
            f"  Precision:      {self.precision}",
            "",
            "EFFICIENCY METRICS",
            "-" * 40,
            f"  Parameters:     {self.parameters_human} ({self.parameters:,})",
            f"  GFLOPs:         {self.gflops_human} ({self.gflops:.3f})",
            f"  Model Size:     {self.model_size_mb:.2f} MB",
            "",
            "LATENCY METRICS",
            "-" * 40,
            f"  Iterations:     {self.benchmark_iterations}",
            f"  Mean Latency:   {self.latency_mean_ms:.2f} ms",
            f"  Std Dev:        {self.latency_std_ms:.2f} ms",
            f"  Min Latency:    {self.latency_min_ms:.2f} ms",
            f"  Max Latency:    {self.latency_max_ms:.2f} ms",
            f"  P50 (Median):   {self.latency_p50_ms:.2f} ms",
            f"  P95:            {self.latency_p95_ms:.2f} ms",
            f"  P99:            {self.latency_p99_ms:.2f} ms",
            "",
            "THROUGHPUT",
            "-" * 40,
            f"  Mean FPS:       {self.fps_mean:.1f}",
            f"  Max FPS:        {self.fps_theoretical_max:.1f}",
            "",
            "SYSTEM INFO",
            "-" * 40,
            f"  CPU:            {self.cpu_name}",
            f"  GPU:            {self.gpu_name or 'N/A'}",
            f"  System Memory:  {self.memory_total_gb:.1f} GB",
            f"  Model Memory:   {self.memory_model_mb:.1f} MB",
            "",
            "=" * 60,
            "  DEPLOYMENT READINESS ASSESSMENT",
            "=" * 60,
        ]

        # Add deployment readiness assessment
        if self.fps_mean >= 30:
            lines.append("  [PASS] Real-time capable (>=30 FPS)")
        else:
            lines.append(f"  [WARN] Below real-time ({self.fps_mean:.1f} FPS < 30 FPS)")

        if self.gflops < 10:
            lines.append("  [PASS] Edge-friendly GFLOPs (<10)")
        elif self.gflops < 50:
            lines.append("  [WARN] Moderate compute requirements")
        else:
            lines.append("  [FAIL] High compute - not edge-suitable")

        if self.parameters < 5_000_000:
            lines.append("  [PASS] Lightweight model (<5M params)")
        elif self.parameters < 20_000_000:
            lines.append("  [WARN] Medium-sized model")
        else:
            lines.append("  [FAIL] Large model - consider pruning")

        if self.latency_p99_ms < 100:
            lines.append("  [PASS] Consistent latency (P99 < 100ms)")
        else:
            lines.append("  [WARN] High tail latency - may cause jitter")

        lines.extend(["", "=" * 60])
        return "\n".join(lines)


class VeloGuardBenchmark:
    """Benchmarking suite for VeloGuard models."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        input_size: Tuple[int, int] = (640, 640),
        half_precision: bool = False,
        warmup_iterations: int = 50,
        benchmark_iterations: int = 200,
    ):
        """
        Initialize benchmarking suite.

        Args:
            model_path: Path to model weights (None for auto-select)
            device: Target device ('auto', 'cuda', 'cpu')
            input_size: Input resolution (width, height)
            half_precision: Use FP16 inference
            warmup_iterations: Number of warmup runs
            benchmark_iterations: Number of timed runs
        """
        self.model_path = model_path
        self.input_size = input_size
        self.half_precision = half_precision
        self.warmup_iterations = warmup_iterations
        self.benchmark_iterations = benchmark_iterations

        # Resolve device
        self.device = self._resolve_device(device)
        self.precision = "FP16" if half_precision else "FP32"

        print(f"[Benchmark] Initializing on {self.device} ({self.precision})")

    def _resolve_device(self, device: str) -> str:
        """Resolve 'auto' to actual device."""
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _get_system_info(self) -> dict:
        """Gather system information."""
        info = {
            "cpu_name": "Unknown CPU",
            "gpu_name": None,
            "memory_total_gb": 8.0,
        }

        # CPU info
        if psutil:
            try:
                import platform
                info["cpu_name"] = platform.processor() or "Unknown CPU"
            except Exception:
                pass

            try:
                info["memory_total_gb"] = psutil.virtual_memory().total / (1024**3)
            except Exception:
                pass

        # GPU info
        if torch.cuda.is_available():
            try:
                info["gpu_name"] = torch.cuda.get_device_name(0)
            except Exception:
                info["gpu_name"] = "CUDA Device"

        return info

    def _load_yolo_model(self):
        """Load YOLO model for benchmarking."""
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("Error: ultralytics not installed. Run: pip install ultralytics")

        model_options = ["yolo11n.pt", "yolov8n.pt"]

        if self.model_path:
            model = YOLO(self.model_path, verbose=False)
            return model, self.model_path

        for model_name in model_options:
            try:
                model = YOLO(model_name, verbose=False)
                print(f"[Benchmark] Loaded {model_name}")
                return model, model_name
            except Exception:
                continue

        sys.exit("Error: Could not load any YOLO model")

    def _get_torch_model(self, yolo_model) -> torch.nn.Module:
        """Extract PyTorch model from YOLO wrapper."""
        return yolo_model.model

    def _compute_flops(
        self, model: torch.nn.Module, input_tensor: torch.Tensor
    ) -> Tuple[float, int]:
        """
        Compute GFLOPs and parameters using thop.

        Returns:
            (gflops, parameters)
        """
        model.eval()

        try:
            macs, params = profile(model, inputs=(input_tensor,), verbose=False)
            gflops = macs / 1e9  # MACs to GFLOPs (roughly 2x MACs = FLOPs)
            return gflops, params
        except Exception as e:
            print(f"[Warning] thop profiling failed: {e}")
            # Fallback: count parameters manually
            params = sum(p.numel() for p in model.parameters())
            return 0.0, params

    def _measure_latency(
        self, model: torch.nn.Module, input_tensor: torch.Tensor
    ) -> List[float]:
        """
        Measure inference latency over multiple iterations.

        Returns:
            List of latencies in milliseconds
        """
        model.eval()
        latencies = []

        # Warmup
        print(f"[Benchmark] Warming up ({self.warmup_iterations} iterations)...")
        with torch.no_grad():
            for _ in range(self.warmup_iterations):
                _ = model(input_tensor)
                if self.device == "cuda":
                    torch.cuda.synchronize()

        # Benchmark
        print(f"[Benchmark] Running benchmark ({self.benchmark_iterations} iterations)...")
        with torch.no_grad():
            for _ in range(self.benchmark_iterations):
                if self.device == "cuda":
                    torch.cuda.synchronize()

                start = time.perf_counter()
                _ = model(input_tensor)

                if self.device == "cuda":
                    torch.cuda.synchronize()

                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # Convert to ms

        return latencies

    def _compute_model_memory(self, model: torch.nn.Module) -> float:
        """Compute model memory footprint in MB."""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / (1024 * 1024)

    def run(self) -> BenchmarkResult:
        """
        Execute full benchmark suite.

        Returns:
            BenchmarkResult with all metrics
        """
        print("\n" + "=" * 60)
        print("     VELOGUARD-SIM BENCHMARK SUITE")
        print("=" * 60 + "\n")

        # Load model
        yolo_model, model_name = self._load_yolo_model()
        torch_model = self._get_torch_model(yolo_model)

        # Move to device
        torch_model = torch_model.to(self.device)
        if self.half_precision and self.device == "cuda":
            torch_model = torch_model.half()

        # Create input tensor
        dtype = torch.float16 if (self.half_precision and self.device == "cuda") else torch.float32
        input_tensor = torch.randn(
            1, 3, self.input_size[1], self.input_size[0],
            device=self.device,
            dtype=dtype,
        )

        print(f"[Benchmark] Input shape: {tuple(input_tensor.shape)}")

        # Compute FLOPs and parameters
        print("[Benchmark] Computing FLOPs and parameters...")
        # Use FP32 for thop profiling (more compatible)
        profile_input = input_tensor.float() if self.half_precision else input_tensor
        profile_model = torch_model.float() if self.half_precision else torch_model
        gflops, parameters = self._compute_flops(profile_model, profile_input)
        params_human, flops_human = clever_format([parameters, gflops * 1e9], "%.2f")

        # Restore half precision if needed
        if self.half_precision and self.device == "cuda":
            torch_model = torch_model.half()

        # Measure latency
        latencies = self._measure_latency(torch_model, input_tensor)
        latencies_np = np.array(latencies)

        # Compute statistics
        latency_mean = float(np.mean(latencies_np))
        latency_std = float(np.std(latencies_np))
        latency_min = float(np.min(latencies_np))
        latency_max = float(np.max(latencies_np))
        latency_p50 = float(np.percentile(latencies_np, 50))
        latency_p95 = float(np.percentile(latencies_np, 95))
        latency_p99 = float(np.percentile(latencies_np, 99))

        # FPS metrics
        fps_mean = 1000.0 / latency_mean if latency_mean > 0 else 0
        fps_max = 1000.0 / latency_min if latency_min > 0 else 0

        # System info
        sys_info = self._get_system_info()

        # Model memory
        model_memory = self._compute_model_memory(torch_model)

        # Model size on disk
        model_size_mb = sum(
            p.numel() * (2 if self.half_precision else 4)
            for p in torch_model.parameters()
        ) / (1024 * 1024)

        result = BenchmarkResult(
            model_name=model_name,
            input_shape=(1, 3, self.input_size[1], self.input_size[0]),
            device=self.device,
            precision=self.precision,
            parameters=parameters,
            parameters_human=params_human,
            gflops=gflops,
            gflops_human=flops_human,
            model_size_mb=model_size_mb,
            warmup_iterations=self.warmup_iterations,
            benchmark_iterations=self.benchmark_iterations,
            latency_mean_ms=latency_mean,
            latency_std_ms=latency_std,
            latency_min_ms=latency_min,
            latency_max_ms=latency_max,
            latency_p50_ms=latency_p50,
            latency_p95_ms=latency_p95,
            latency_p99_ms=latency_p99,
            fps_mean=fps_mean,
            fps_theoretical_max=fps_max,
            cpu_name=sys_info["cpu_name"],
            gpu_name=sys_info["gpu_name"],
            memory_total_gb=sys_info["memory_total_gb"],
            memory_model_mb=model_memory,
        )

        return result


def main():
    parser = argparse.ArgumentParser(
        description="VeloGuard-Sim Benchmarking Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark.py                           # Quick benchmark
  python benchmark.py --iterations 500          # Extended benchmark
  python benchmark.py --device cuda --fp16      # GPU with FP16
  python benchmark.py --input-size 416 416      # Custom resolution
  python benchmark.py --export-json results.json
        """,
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to model weights (default: auto-select yolo11n/yolov8n)",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: auto)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        default=[640, 640],
        metavar=("W", "H"),
        help="Input resolution (default: 640 640)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 half precision (CUDA only)",
    )
    parser.add_argument(
        "--warmup", "-w",
        type=int,
        default=50,
        help="Warmup iterations (default: 50)",
    )
    parser.add_argument(
        "--iterations", "-n",
        type=int,
        default=200,
        help="Benchmark iterations (default: 200)",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default=None,
        metavar="FILE",
        help="Export results to JSON file (default: benchmark_results.json)",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Do not write a results JSON file",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Minimal output (only summary)",
    )

    args = parser.parse_args()

    # Validate FP16
    if args.fp16 and args.device == "cpu":
        print("[Warning] FP16 not supported on CPU, using FP32")
        args.fp16 = False

    # Run benchmark
    benchmark = VeloGuardBenchmark(
        model_path=args.model,
        device=args.device,
        input_size=tuple(args.input_size),
        half_precision=args.fp16,
        warmup_iterations=args.warmup,
        benchmark_iterations=args.iterations,
    )

    result = benchmark.run()

    # Print summary
    print(result.summary())

    # Export JSON. Defaults to benchmark_results.json so that a plain
    # `python benchmark.py` leaves results on disk, as the README describes.
    if not args.no_export:
        output_path = Path(args.export_json or "benchmark_results.json")
        with open(output_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"\n[Benchmark] Results exported to: {output_path}")


if __name__ == "__main__":
    main()
