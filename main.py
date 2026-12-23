#!/usr/bin/env python3
"""
VeloGuard-Sim: Advanced Edge-Optimized Perception System

Complete perception pipeline demonstration featuring:
1. YOLOv11n/YOLOv8n object detection
2. Multi-Object Tracking (MOT) with Kalman filtering
3. Monocular depth estimation via pinhole camera model
4. Time-to-Collision (TTC) calculation
5. Advanced threat assessment with risk scoring
6. Bird's Eye View (BEV) projection
7. Real-time visualization with combined views

Usage:
    python main.py                              # Demo mode
    python main.py --image path/to/img.jpg      # Process image
    python main.py --video path/to/vid.mp4      # Process video
    python main.py --camera 0                   # Live webcam
    python main.py --config config.yaml         # Custom config
    python main.py --video input.mp4 --bev      # Show BEV side-by-side
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from veloguard import (
    PerceptionPipeline,
    PipelineConfig,
    create_side_by_side,
)

# Set once the first time a window fails to open, so the warning is not
# reprinted for every frame of a video.
_GUI_UNAVAILABLE = False


def _show_window(title: str, image) -> bool:
    """
    Show an image, degrading gracefully when OpenCV has no GUI backend.

    Headless builds of opencv-python raise cv2.error from imshow. Returns
    False once that has happened so callers can skip display entirely.
    """
    global _GUI_UNAVAILABLE

    if _GUI_UNAVAILABLE:
        return False

    try:
        cv2.imshow(title, image)
        return True
    except cv2.error:
        _GUI_UNAVAILABLE = True
        print(
            "\n[VeloGuard] OpenCV has no GUI backend, so no window can be shown.\n"
            "            Results above are still valid; use --save to write output.\n"
            "            Fix with: pip uninstall opencv-python-headless\n"
        )
        return False


def print_banner():
    """Print startup banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   ██╗   ██╗███████╗██╗      ██████╗  ██████╗ ██╗   ██╗       ║
║   ██║   ██║██╔════╝██║     ██╔═══██╗██╔════╝ ██║   ██║       ║
║   ██║   ██║█████╗  ██║     ██║   ██║██║  ███╗██║   ██║       ║
║   ╚██╗ ██╔╝██╔══╝  ██║     ██║   ██║██║   ██║██║   ██║       ║
║    ╚████╔╝ ███████╗███████╗╚██████╔╝╚██████╔╝╚██████╔╝       ║
║     ╚═══╝  ╚══════╝╚══════╝ ╚═════╝  ╚═════╝  ╚═════╝        ║
║                      GUARD-SIM v0.3.0                        ║
║                                                              ║
║        Edge-Optimized Perception System                      ║
║        Multi-Object Tracking | TTC | BEV                     ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def print_result_summary(result, detailed: bool = False):
    """Print frame result summary to console."""
    scene = result.scene_summary
    timing = result.timing

    # Compact summary
    threat_level = scene.get('scene_threat_level', 'CLEAR')
    obj_count = len(result.tracks)
    fps = timing.get('fps', 0)

    threat_colors = {
        'CRITICAL': '\033[91m',  # Red
        'HIGH': '\033[93m',      # Yellow
        'MEDIUM': '\033[33m',    # Orange
        'LOW': '\033[92m',       # Green
        'CLEAR': '\033[94m',     # Blue
    }
    reset = '\033[0m'
    color = threat_colors.get(threat_level, '')

    print(f"\r[Frame {result.frame_id:04d}] "
          f"Objects: {obj_count:2d} | "
          f"Threat: {color}{threat_level:8s}{reset} | "
          f"FPS: {fps:5.1f}", end='')

    if detailed and result.threat_assessments:
        print()
        for threat in result.threat_assessments[:3]:  # Top 3 threats
            ttc = threat.ttc.ttc_seconds
            ttc_str = f"{ttc:.1f}s" if ttc < 100 else "---"
            print(f"    #{threat.track_id} {threat.class_name}: "
                  f"{threat.distance_m:.1f}m | TTC: {ttc_str} | "
                  f"Risk: {threat.risk_score:.0f}")


def process_image(
    image_path: str,
    config_path: Optional[str] = None,
    show_bev: bool = True,
    save_output: bool = False,
):
    """Process a single image with full pipeline."""
    path = Path(image_path)
    if not path.exists():
        sys.exit(f"Error: Image not found: {path}")

    image = cv2.imread(str(path))
    if image is None:
        sys.exit(f"Error: Could not read image: {path}")

    print(f"\nProcessing: {path}")
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    # Initialize pipeline
    if config_path:
        config = PipelineConfig.from_yaml(config_path)
    else:
        config = PipelineConfig()

    # A single frame can never satisfy min_hits > 1, which would leave every
    # track unconfirmed and report an empty scene regardless of image content.
    if config.tracker_enabled and config.tracker_min_hits > 1:
        config.tracker_min_hits = 1

    pipeline = PerceptionPipeline(config=config)

    # Process
    result = pipeline.process_frame(image)

    # Print detailed results
    print("\n" + "=" * 60)
    print("DETECTION & TRACKING RESULTS")
    print("=" * 60)

    if result.tracks:
        for track in result.tracks:
            depth = result.depth_estimates.get(track.track_id)
            threat = next(
                (t for t in result.threat_assessments if t.track_id == track.track_id),
                None
            )

            print(f"\n  Track #{track.track_id} [{track.class_name}]")
            print(f"    Confidence:  {track.confidence:.1%}")
            if depth:
                print(f"    Distance:    {depth.distance_m:.2f}m ({depth.distance_ft:.1f}ft)")
            if threat:
                ttc = threat.ttc.ttc_seconds
                ttc_str = f"{ttc:.2f}s" if ttc < 100 else "N/A (receding)"
                print(f"    TTC:         {ttc_str}")
                print(f"    Risk Score:  {threat.risk_score:.1f}/100")
                print(f"    Threat:      {threat.threat_level.name}")
                print(f"    Action:      {threat.recommended_action}")
    else:
        print("\n  No objects detected.")

    # Scene summary
    print("\n" + "=" * 60)
    print("SCENE THREAT ASSESSMENT")
    print("=" * 60)
    scene = result.scene_summary
    print(f"\n  Overall Threat:    {scene['scene_threat_level']}")
    print(f"  Total Objects:     {scene['total_objects']}")
    print(f"  Critical Threats:  {scene.get('critical_count', 0)}")
    print(f"  High Threats:      {scene.get('high_count', 0)}")

    if scene.get('nearest_object'):
        nearest = scene['nearest_object']
        print(f"\n  Nearest Object:    {nearest['class']} at {nearest['distance_m']:.1f}m")

    if scene.get('fastest_approaching'):
        fastest = scene['fastest_approaching']
        print(f"  Fastest Approach:  {fastest['class']} (TTC: {fastest['ttc_seconds']:.1f}s)")

    # Timing
    print("\n" + "=" * 60)
    print("PERFORMANCE METRICS")
    print("=" * 60)
    timing = result.timing
    print(f"\n  Detection:      {timing.get('detection_ms', 0):.2f}ms")
    print(f"  Tracking:       {timing.get('tracking_ms', 0):.2f}ms")
    print(f"  Depth Est:      {timing.get('depth_ms', 0):.2f}ms")
    print(f"  Threat Eval:    {timing.get('threat_ms', 0):.2f}ms")
    print(f"  Visualization:  {timing.get('visualization_ms', 0):.2f}ms")
    print(f"  Total:          {timing.get('total_ms', 0):.2f}ms")
    print(f"  FPS:            {timing.get('fps', 0):.1f}")

    # Build the display image once and reuse it for saving
    if show_bev and result.bev_frame is not None:
        display = pipeline.get_combined_view(result)
    else:
        display = result.annotated_frame

    # Save first, so output is never lost to a display failure
    if save_output:
        output_path = path.with_suffix('.output.jpg')
        cv2.imwrite(str(output_path), display)
        print(f"\nSaved to: {output_path}")

    # Visualization
    print("\n" + "=" * 60)
    print("Displaying results... (Press any key to exit)")
    print("=" * 60)

    if not _show_window("VeloGuard-Sim", display):
        return

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(
    video_path: str,
    config_path: Optional[str] = None,
    show_bev: bool = True,
    save_output: bool = False,
):
    """Process video with full pipeline and tracking."""
    path = Path(video_path)
    if not path.exists():
        sys.exit(f"Error: Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Error: Could not open video: {path}")

    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\nProcessing: {path}")
    print(f"Resolution: {width}x{height} @ {video_fps:.1f}fps")
    print(f"Total frames: {total_frames}")

    # Initialize pipeline
    if config_path:
        config = PipelineConfig.from_yaml(config_path)
        config.fps = video_fps
        pipeline = PerceptionPipeline(config=config)
    else:
        pipeline = PerceptionPipeline()

    # Video writer for output
    writer = None
    if save_output:
        output_path = path.with_suffix('.output.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        # BEV is appended to the right, so take its configured width
        bev_width = pipeline.bev_projector.config.width if (
            show_bev and pipeline.bev_projector is not None
        ) else 0
        out_width = width + bev_width
        writer = cv2.VideoWriter(str(output_path), fourcc, video_fps, (out_width, height))
        print(f"Saving to: {output_path}")

    print("\nProcessing... Press 'q' to quit, 'p' to pause, 'b' to toggle BEV\n")

    fps_history = []
    paused = False
    shown = True

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            result = pipeline.process_frame(frame)
            fps_history.append(result.timing['fps'])

            # Display
            if show_bev and result.bev_frame is not None:
                display = pipeline.get_combined_view(result)
            else:
                display = result.annotated_frame

            # Save frame
            if writer:
                writer.write(display)

            print_result_summary(result)
            shown = _show_window("VeloGuard-Sim", display)

        # Without a window there are no key events; keep processing frames
        # so that --save still produces a complete output video.
        if not shown:
            continue

        key = cv2.waitKey(1 if not paused else 0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("\n[PAUSED]" if paused else "\n[RESUMED]")
        elif key == ord('b'):
            show_bev = not show_bev
            print(f"\n[BEV {'ON' if show_bev else 'OFF'}]")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Summary
    print("\n\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Frames processed: {len(fps_history)}")
    print(f"  Average FPS:      {np.mean(fps_history):.1f}")
    print(f"  Min FPS:          {np.min(fps_history):.1f}")
    print(f"  Max FPS:          {np.max(fps_history):.1f}")


def process_camera(
    camera_id,
    config_path: Optional[str] = None,
    show_bev: bool = True,
):
    """
    Process a live camera feed.

    Args:
        camera_id: Local device index (int or digit string), or a stream URL
            such as an RTSP/HTTP feed from a phone IP-camera app.
    """
    # A digit string is a local device; anything else is treated as a URL.
    source = int(camera_id) if str(camera_id).isdigit() else str(camera_id)
    is_stream = isinstance(source, str)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(
            f"Error: Could not open camera source: {source}\n"
            + ("Check the URL is reachable from this machine and that the\n"
               "phone app is streaming (open the URL in a browser to test).\n"
               if is_stream else
               "No camera at that index. Try --camera 0, or pass a stream URL\n"
               "from a phone IP-camera app instead.\n")
        )

    # Resolution hints only apply to real capture devices; setting them on a
    # network stream is ignored at best and can stall some backends.
    if not is_stream:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

    print(f"\nStreaming from camera {source}")
    print("Press 'q' to quit, 'b' to toggle BEV, 'r' to reset tracking\n")

    # Initialize pipeline
    pipeline = PerceptionPipeline(config_path=config_path)

    fps_window = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = pipeline.process_frame(frame)
        fps_window.append(result.timing['fps'])
        if len(fps_window) > 30:
            fps_window.pop(0)

        # Display
        if show_bev and result.bev_frame is not None:
            display = pipeline.get_combined_view(result)
        else:
            display = result.annotated_frame

        print_result_summary(result)
        if not _show_window("VeloGuard-Sim Live", display):
            # Live mode is interactive by nature; without a window there is
            # no way to quit, so stop rather than spin forever.
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            show_bev = not show_bev
        elif key == ord('r'):
            pipeline.reset()
            print("\n[Tracking Reset]")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n\nAverage FPS: {np.mean(fps_window):.1f}")


def demo_mode(config_path: Optional[str] = None):
    """Run interactive demo with test images or synthetic scene."""
    print_banner()
    print("VeloGuard-Sim Demo Mode")
    print("-" * 40)
    print("\nNo input specified. Options:")
    print("  1. Process an image:  python main.py --image path/to/image.jpg")
    print("  2. Process a video:   python main.py --video path/to/video.mp4")
    print("  3. Use webcam:        python main.py --camera 0")
    print("\nStarting with synthetic test scene...\n")

    # Create test scene
    img = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(400):
        blue = int(180 - y * 0.3)
        img[y, :] = [blue + 20, blue, 80]

    # Road
    img[400:, :] = [50, 50, 50]

    # Lane markings
    for x in range(0, 1280, 40):
        cv2.line(img, (x, 550), (x + 20, 550), (200, 200, 200), 3)

    # Add "VeloGuard Test Scene" text
    cv2.putText(
        img,
        "VELOGUARD-SIM TEST SCENE",
        (400, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        img,
        "Use --image, --video, or --camera for real input",
        (350, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 200, 200),
        1,
    )

    # Initialize pipeline
    pipeline = PerceptionPipeline(config_path=config_path)

    # Process the synthetic scene
    result = pipeline.process_frame(img)

    # Display
    combined = pipeline.get_combined_view(result)
    shown = _show_window("VeloGuard-Sim Demo", combined)

    print("Pipeline initialized successfully!")
    print(f"Detection: {len(result.detections)} objects")
    print(f"Processing time: {result.timing['total_ms']:.1f}ms")
    if not shown:
        return
    print("\nPress any key to exit...")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="VeloGuard-Sim: Advanced Perception System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --image road.jpg              # Process single image
  python main.py --video dashcam.mp4 --bev     # Video with BEV
  python main.py --camera 0                    # Live webcam
  python main.py --config config.yaml          # Custom configuration
  python main.py --video input.mp4 --save      # Save output video
        """,
    )

    parser.add_argument(
        "--image", "-i",
        type=str,
        help="Path to input image",
    )
    parser.add_argument(
        "--video", "-v",
        type=str,
        help="Path to input video",
    )
    parser.add_argument(
        "--camera", "-c",
        type=str,
        default=None,
        help="Camera device ID (e.g. 0) or a stream URL "
             "(e.g. http://192.168.1.5:8080/video for a phone IP-camera app)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--bev",
        action="store_true",
        default=True,
        help="Show Bird's Eye View (default: True)",
    )
    parser.add_argument(
        "--no-bev",
        action="store_true",
        help="Disable Bird's Eye View",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save output to file",
    )

    args = parser.parse_args()

    show_bev = args.bev and not args.no_bev

    try:
        if args.image:
            process_image(
                args.image,
                config_path=args.config,
                show_bev=show_bev,
                save_output=args.save,
            )
        elif args.video:
            process_video(
                args.video,
                config_path=args.config,
                show_bev=show_bev,
                save_output=args.save,
            )
        elif args.camera is not None:
            process_camera(
                args.camera,
                config_path=args.config,
                show_bev=show_bev,
            )
        else:
            demo_mode(config_path=args.config)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
