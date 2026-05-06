#!/usr/bin/env python3
"""
ONNX Export Pipeline for VeloGuard-Sim

Converts PyTorch YOLO models to ONNX format with FP16 quantization
for efficient GPU inference on edge devices.

Supported export formats:
- ONNX FP32: Full precision baseline
- ONNX FP16: Half precision for GPU acceleration (2x smaller, faster)

Usage:
    python export_onnx.py                           # Export FP16 ONNX
    python export_onnx.py --fp32                    # Export FP32 ONNX
    python export_onnx.py --model yolo11n.pt        # Specific model
    python export_onnx.py --validate                # Validate exported model
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    sys.exit("Error: PyTorch not installed. Run: pip install torch")

try:
    import onnx
    from onnx import numpy_helper
except ImportError:
    sys.exit("Error: ONNX not installed. Run: pip install onnx")


class ONNXExporter:
    """ONNX export pipeline with FP16 quantization support."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        output_dir: str = "exports",
        input_size: Tuple[int, int] = (640, 640),
        opset_version: int = 17,
        simplify: bool = True,
        dynamic_batch: bool = False,
    ):
        """
        Initialize ONNX exporter.

        Args:
            model_path: Path to PyTorch model weights
            output_dir: Directory for exported models
            input_size: Model input size (width, height)
            opset_version: ONNX opset version (17 recommended for 2024+)
            simplify: Run onnx-simplifier after export
            dynamic_batch: Enable dynamic batch dimension
        """
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.input_size = input_size
        self.opset_version = opset_version
        self.simplify = simplify
        self.dynamic_batch = dynamic_batch

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_yolo_model(self) -> Tuple:
        """Load YOLO model."""
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("Error: ultralytics not installed. Run: pip install ultralytics")

        model_options = ["yolo11n.pt", "yolov8n.pt"]

        if self.model_path:
            model = YOLO(self.model_path, verbose=False)
            return model, Path(self.model_path).stem

        for model_name in model_options:
            try:
                model = YOLO(model_name, verbose=False)
                print(f"[Export] Loaded {model_name}")
                return model, model_name.replace(".pt", "")
            except Exception:
                continue

        sys.exit("Error: Could not load any YOLO model")

    def export_fp16(
        self,
        output_name: Optional[str] = None,
        validate: bool = True,
    ) -> Path:
        """
        Export model to ONNX FP16 format.

        FP16 provides:
        - 2x smaller model size
        - Faster inference on GPUs with Tensor Cores
        - Minimal accuracy loss for most CV tasks

        Args:
            output_name: Custom output filename (without extension)
            validate: Validate exported model

        Returns:
            Path to exported ONNX model
        """
        print("\n" + "=" * 60)
        print("     ONNX FP16 EXPORT PIPELINE")
        print("=" * 60 + "\n")

        # Load model
        yolo_model, model_stem = self._load_yolo_model()

        # Export using Ultralytics built-in exporter (most reliable)
        output_name = output_name or f"{model_stem}_fp16"
        temp_output = self.output_dir / f"{output_name}_temp.onnx"
        final_output = self.output_dir / f"{output_name}.onnx"

        print(f"[Export] Input size: {self.input_size}")
        print(f"[Export] Output: {final_output}")
        print(f"[Export] Opset version: {self.opset_version}")

        # Step 1: Export to ONNX FP32 first
        print("\n[Step 1/3] Exporting to ONNX FP32...")
        start_time = time.perf_counter()

        try:
            # Use Ultralytics export
            export_path = yolo_model.export(
                format="onnx",
                imgsz=self.input_size,
                half=False,  # Export FP32 first, convert to FP16 manually
                simplify=self.simplify,
                opset=self.opset_version,
                dynamic=self.dynamic_batch,
            )

            # Move to our output directory with temp name
            import shutil
            shutil.move(export_path, temp_output)

        except Exception as e:
            print(f"[Export] Ultralytics export failed: {e}")
            print("[Export] Falling back to manual export...")
            self._manual_export(yolo_model, temp_output)

        export_time = time.perf_counter() - start_time
        print(f"[Step 1/3] FP32 export complete ({export_time:.2f}s)")

        # Step 2: Convert to FP16
        print("\n[Step 2/3] Converting to FP16...")
        start_time = time.perf_counter()

        self._convert_to_fp16(temp_output, final_output)

        fp16_time = time.perf_counter() - start_time
        print(f"[Step 2/3] FP16 conversion complete ({fp16_time:.2f}s)")

        # Cleanup temp file
        if temp_output.exists():
            temp_output.unlink()

        # Step 3: Validate
        if validate:
            print("\n[Step 3/3] Validating exported model...")
            self._validate_onnx(final_output)
        else:
            print("\n[Step 3/3] Validation skipped")

        # Print summary
        self._print_export_summary(final_output)

        return final_output

    def export_fp32(
        self,
        output_name: Optional[str] = None,
        validate: bool = True,
    ) -> Path:
        """
        Export model to ONNX FP32 format.

        FP32 provides:
        - Maximum precision
        - Broader compatibility
        - Baseline for accuracy comparison

        Args:
            output_name: Custom output filename
            validate: Validate exported model

        Returns:
            Path to exported ONNX model
        """
        print("\n" + "=" * 60)
        print("     ONNX FP32 EXPORT PIPELINE")
        print("=" * 60 + "\n")

        yolo_model, model_stem = self._load_yolo_model()
        output_name = output_name or f"{model_stem}_fp32"
        output_path = self.output_dir / f"{output_name}.onnx"

        print(f"[Export] Input size: {self.input_size}")
        print(f"[Export] Output: {output_path}")

        # Export
        print("\n[Step 1/2] Exporting to ONNX FP32...")
        start_time = time.perf_counter()

        try:
            export_path = yolo_model.export(
                format="onnx",
                imgsz=self.input_size,
                half=False,
                simplify=self.simplify,
                opset=self.opset_version,
                dynamic=self.dynamic_batch,
            )
            import shutil
            shutil.move(export_path, output_path)

        except Exception as e:
            print(f"[Export] Ultralytics export failed: {e}")
            self._manual_export(yolo_model, output_path)

        export_time = time.perf_counter() - start_time
        print(f"[Step 1/2] Export complete ({export_time:.2f}s)")

        # Validate
        if validate:
            print("\n[Step 2/2] Validating exported model...")
            self._validate_onnx(output_path)
        else:
            print("\n[Step 2/2] Validation skipped")

        self._print_export_summary(output_path)
        return output_path

    def _manual_export(self, yolo_model, output_path: Path):
        """Manual PyTorch to ONNX export fallback."""
        torch_model = yolo_model.model.eval()

        # Create dummy input
        dummy_input = torch.randn(1, 3, self.input_size[1], self.input_size[0])

        # Dynamic axes
        dynamic_axes = None
        if self.dynamic_batch:
            dynamic_axes = {
                "images": {0: "batch"},
                "output": {0: "batch"},
            }

        torch.onnx.export(
            torch_model,
            dummy_input,
            str(output_path),
            opset_version=self.opset_version,
            input_names=["images"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
        )

    def _convert_to_fp16(self, input_path: Path, output_path: Path):
        """
        Convert ONNX model from FP32 to FP16.

        Converts all float32 tensors (weights, biases) to float16
        while preserving model structure.
        """
        model = onnx.load(str(input_path))

        # Convert initializers (weights) to FP16
        for initializer in model.graph.initializer:
            if initializer.data_type == onnx.TensorProto.FLOAT:
                # Convert to numpy, then to FP16
                np_array = numpy_helper.to_array(initializer)
                np_array_fp16 = np_array.astype(np.float16)

                # Create new FP16 initializer
                new_initializer = numpy_helper.from_array(
                    np_array_fp16, initializer.name
                )
                initializer.CopyFrom(new_initializer)

        # Update value info for intermediate tensors
        for value_info in model.graph.value_info:
            if value_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
                value_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16

        # Update inputs
        for input_info in model.graph.input:
            if input_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
                input_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16

        # Update outputs
        for output_info in model.graph.output:
            if output_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
                output_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16

        # Save FP16 model
        onnx.save(model, str(output_path))

    def _validate_onnx(self, model_path: Path) -> bool:
        """Validate ONNX model structure."""
        try:
            model = onnx.load(str(model_path))
            onnx.checker.check_model(model)
            print(f"  [PASS] Model structure valid")

            # Check inputs/outputs
            print(f"  [INFO] Inputs: {[i.name for i in model.graph.input]}")
            print(f"  [INFO] Outputs: {[o.name for o in model.graph.output]}")

            # Try inference validation with ONNX Runtime
            try:
                import onnxruntime as ort

                # Create session
                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )

                session = ort.InferenceSession(
                    str(model_path),
                    sess_options,
                    providers=["CPUExecutionProvider"],
                )

                # Get input info
                input_info = session.get_inputs()[0]
                input_shape = input_info.shape
                input_dtype = input_info.type

                # Create dummy input
                if "float16" in input_dtype.lower():
                    dummy = np.random.randn(*[
                        s if isinstance(s, int) else 1 for s in input_shape
                    ]).astype(np.float16)
                else:
                    dummy = np.random.randn(*[
                        s if isinstance(s, int) else 1 for s in input_shape
                    ]).astype(np.float32)

                # Run inference
                outputs = session.run(None, {input_info.name: dummy})
                print(f"  [PASS] Inference validation successful")
                print(f"  [INFO] Output shapes: {[o.shape for o in outputs]}")

            except ImportError:
                print("  [SKIP] onnxruntime not installed, skipping inference test")
            except Exception as e:
                print(f"  [WARN] Inference test failed: {e}")

            return True

        except Exception as e:
            print(f"  [FAIL] Validation failed: {e}")
            return False

    def _print_export_summary(self, model_path: Path):
        """Print export summary with file sizes."""
        file_size_mb = model_path.stat().st_size / (1024 * 1024)

        print("\n" + "=" * 60)
        print("     EXPORT SUMMARY")
        print("=" * 60)
        print(f"  Output:      {model_path}")
        print(f"  File size:   {file_size_mb:.2f} MB")
        print("=" * 60)

        # Deployment recommendations
        print("\nDEPLOYMENT RECOMMENDATIONS:")
        print("-" * 40)
        print("  NVIDIA GPU:    Use TensorRT or ONNX Runtime GPU")
        print("  Intel CPU:     Use OpenVINO or ONNX Runtime")
        print("  Edge devices:  Consider INT8 quantization")
        print("  Web/Browser:   Use ONNX Runtime Web")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="ONNX Export Pipeline for VeloGuard-Sim",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python export_onnx.py                      # Export FP16 ONNX (default)
  python export_onnx.py --fp32               # Export FP32 ONNX
  python export_onnx.py --model yolo11n.pt   # Specific model
  python export_onnx.py --input-size 416 416 # Custom resolution
  python export_onnx.py --output-dir models  # Custom output dir
        """,
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Path to model weights (default: auto-select)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="exports",
        help="Output directory (default: exports)",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Output filename without extension",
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
        "--fp32",
        action="store_true",
        help="Export FP32 instead of FP16",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip ONNX simplification",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Enable dynamic batch dimension",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip model validation",
    )

    args = parser.parse_args()

    exporter = ONNXExporter(
        model_path=args.model,
        output_dir=args.output_dir,
        input_size=tuple(args.input_size),
        opset_version=args.opset,
        simplify=not args.no_simplify,
        dynamic_batch=args.dynamic_batch,
    )

    if args.fp32:
        exporter.export_fp32(
            output_name=args.output_name,
            validate=not args.no_validate,
        )
    else:
        exporter.export_fp16(
            output_name=args.output_name,
            validate=not args.no_validate,
        )


if __name__ == "__main__":
    main()
