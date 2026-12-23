#!/usr/bin/env python3
"""
VeloGuard traversability: where can the robot safely drive?

Two modes.

**Calibrate** - solve the camera's intrinsics from chessboard views, then
measure how high it sits and how far it is tilted down. Everything geometric
depends on this, so do it first::

    python traverse.py calibrate --camera http://192.168.4.1/Test
    python traverse.py calibrate --video calib.mp4 --height 0.08 --pitch 20

**Run** - stream frames through the traversability stack and show the camera
view beside the costmap::

    python traverse.py run --video drive.mp4 --calib calibration.yaml
    python traverse.py run --camera http://192.168.4.1/Test --calib calibration.yaml

With no calibration file the run mode falls back to an approximate one derived
from a stated field of view. That is enough to see the system work, but the
distances will be wrong until you calibrate properly.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from veloguard.traversability import (
    CameraCalibration,
    ChessboardCalibrator,
    CostmapConfig,
    GroundPlane,
    ProximityReading,
    TraversabilityPipeline,
)
from veloguard.traversability.floor_model import FloorModelConfig


def open_source(spec: str) -> cv2.VideoCapture:
    """Open a device index, a file path or a stream URL."""
    source = int(spec) if spec.isdigit() else spec
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(
            f"Error: could not open source: {spec}\n"
            f"For a stream URL, check it loads in a browser first."
        )
    return cap


def show(title: str, image) -> bool:
    """Display a frame, returning False if there is no GUI available."""
    try:
        cv2.imshow(title, image)
        return True
    except cv2.error:
        print(
            "\n[VeloGuard] OpenCV has no GUI backend, so no window can be shown.\n"
            "            Fix with: pip uninstall opencv-python-headless\n"
        )
        return False


# ----------------------------------------------------------------------
# Calibrate
# ----------------------------------------------------------------------

def cmd_calibrate(args) -> None:
    """Capture chessboard views and solve the camera geometry."""
    cap = open_source(args.camera or args.video)
    calibrator = ChessboardCalibrator(
        pattern_size=(args.cols, args.rows),
        square_size_m=args.square,
    )

    print(
        f"\nChessboard calibration\n"
        f"  Pattern: {args.cols}x{args.rows} interior corners, "
        f"{args.square * 1000:.0f} mm squares\n"
        f"  Hold the board at different angles and distances.\n"
        f"  SPACE captures a view, C calibrates, Q quits.\n"
        f"  Aim for at least 10 views filling different parts of the frame.\n"
    )

    gui = True
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        corners = calibrator.find_corners(frame)
        preview = frame.copy()

        if corners is not None:
            cv2.drawChessboardCorners(
                preview, (args.cols, args.rows), corners, True
            )

        status = f"captured: {calibrator.num_captured}"
        colour = (0, 220, 0) if corners is not None else (0, 0, 220)
        cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.putText(
            preview,
            "board visible" if corners is not None else "no board",
            (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
        )

        gui = show("Calibration", preview)
        if not gui:
            # Without a window there is no way to trigger a capture, so grab
            # every frame in which the board is visible and stop at the target.
            if corners is not None:
                calibrator.add_image(frame)
                print(f"  captured {calibrator.num_captured}")
            if calibrator.num_captured >= args.target:
                break
            continue

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if calibrator.add_image(frame):
                print(f"  captured {calibrator.num_captured}")
            else:
                print("  no board found in that frame")
        elif key in (ord("c"), ord("C")):
            break
        elif key in (ord("q"), ord("Q")):
            cap.release()
            cv2.destroyAllWindows()
            sys.exit("Cancelled.")

    cap.release()
    cv2.destroyAllWindows()

    if calibrator.num_captured < 3:
        sys.exit(
            f"Only {calibrator.num_captured} usable views; need at least 3 "
            f"(10+ gives a much better solve)."
        )

    print("\nSolving intrinsics...")
    calib = calibrator.calibrate(height_m=args.height, pitch_deg=args.pitch)

    print(
        f"  fx={calib.fx:.1f} fy={calib.fy:.1f} "
        f"cx={calib.cx:.1f} cy={calib.cy:.1f}\n"
        f"  distortion: {[round(c, 4) for c in calib.dist_coeffs]}\n"
        f"  reprojection error: {calib.rms_reproj_error:.3f} px "
        f"({'good' if calib.rms_reproj_error < 1 else 'high - recapture'})\n"
        f"  views used: {calib.num_images}"
    )

    path = calib.save(args.out)
    print(f"\nSaved to {path}")
    print(
        f"\nHeight ({args.height} m) and pitch ({args.pitch} deg) were taken "
        f"from the command line.\nMeasure them properly, or place the "
        f"chessboard flat on the floor and use solve_ground_pose()."
    )


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------

def load_calibration(args, frame_shape) -> CameraCalibration:
    """Load a calibration file, or build an approximate one."""
    h, w = frame_shape[:2]

    if args.calib:
        calib = CameraCalibration.load(args.calib)
        print(f"Loaded calibration from {args.calib}")
        return calib.scaled_to(w, h)

    print(
        f"No --calib given: using an approximate calibration from a "
        f"{args.fov} deg field of view.\n"
        f"Distances will be rough. Run 'traverse.py calibrate' for real numbers."
    )
    return CameraCalibration.from_fov(
        w, h, horizontal_fov_deg=args.fov,
        height_m=args.height, pitch_deg=args.pitch,
    )


def cmd_run(args) -> None:
    """Stream frames through the traversability pipeline."""
    cap = open_source(args.camera or args.video)

    ok, frame = cap.read()
    if not ok:
        sys.exit("Could not read a first frame from the source.")

    calib = load_calibration(args, frame.shape)
    ground = GroundPlane(calib, image_size=(frame.shape[1], frame.shape[0]))

    # Start the costmap where the camera can actually see a corridor as wide as
    # the robot; nearer than that the view is a narrow wedge and every cell
    # reads as unknown.
    y_min = ground.min_distance_for_width(args.robot_radius + 0.05)
    if y_min is None:
        sys.exit(
            "This camera never sees a corridor as wide as the robot. Check the "
            "height and pitch in the calibration - is it tilted downward?"
        )

    costmap_config = CostmapConfig(
        x_min=-args.range_x, x_max=args.range_x,
        y_min=round(y_min, 2), y_max=args.range_y,
        resolution=args.resolution,
        robot_radius=args.robot_radius,
    )

    pipeline = TraversabilityPipeline(
        calib,
        costmap_config=costmap_config,
        floor_config=FloorModelConfig.for_camera(ground),
        image_size=(frame.shape[1], frame.shape[0]),
    )

    print(
        f"\nTraversability\n"
        f"  Frame: {frame.shape[1]}x{frame.shape[0]}\n"
        f"  Camera: {calib.height_m:.3f} m up, {calib.pitch_deg:.1f} deg down\n"
        f"  Visible ground: {ground.distance_for_row(frame.shape[0] - 1):.2f} m "
        f"to {ground.distance_for_row(max(0, ground.horizon_v()) + 1) or 0:.2f} m\n"
        f"  Costmap: x +/-{args.range_x} m, y {y_min:.2f}-{args.range_y} m "
        f"@ {args.resolution * 100:.0f} cm\n"
        f"  Q quits, R resets the floor model.\n"
    )

    writer = None
    if args.save:
        out_path = Path(args.save)
        combined = pipeline.combined_view(frame, pipeline.process_frame(frame))
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
            cap.get(cv2.CAP_PROP_FPS) or 15.0,
            (combined.shape[1], combined.shape[0]),
        )
        print(f"  Saving to {out_path}")

    gui = True
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = pipeline.process_frame(
                frame,
                reading=ProximityReading(),  # no hardware sensors wired in yet
                learn=not args.no_learn,
            )
            frames += 1

            if args.verbose or frames % 10 == 0:
                print(result.summary())

            combined = pipeline.combined_view(frame, result)
            if writer:
                writer.write(combined)

            if gui:
                gui = show("VeloGuard traversability", combined)
                if gui:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        break
                    if key in (ord("r"), ord("R")):
                        pipeline.reset()
                        print("[floor model reset]")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    print(f"\nProcessed {frames} frames.")


# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="VeloGuard traversability estimation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python traverse.py calibrate --camera 0 --height 0.08 --pitch 20
  python traverse.py run --video drive.mp4 --calib calibration.yaml
  python traverse.py run --camera http://192.168.4.1/Test --calib calibration.yaml
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared source arguments
    def add_source(p):
        src = p.add_mutually_exclusive_group(required=True)
        src.add_argument("--camera", "-c", help="Device index or stream URL")
        src.add_argument("--video", "-v", help="Path to a video file")

    cal = sub.add_parser("calibrate", help="Solve camera intrinsics")
    add_source(cal)
    cal.add_argument("--cols", type=int, default=9, help="Interior corners across")
    cal.add_argument("--rows", type=int, default=6, help="Interior corners down")
    cal.add_argument("--square", type=float, default=0.025, help="Square size, metres")
    cal.add_argument("--height", type=float, default=0.08, help="Camera height, metres")
    cal.add_argument("--pitch", type=float, default=20.0, help="Downward tilt, degrees")
    cal.add_argument("--target", type=int, default=15, help="Views to auto-capture headless")
    cal.add_argument("--out", default="calibration.yaml", help="Output path")
    cal.set_defaults(func=cmd_calibrate)

    run = sub.add_parser("run", help="Run traversability estimation")
    add_source(run)
    run.add_argument("--calib", help="Calibration YAML from 'calibrate'")
    run.add_argument("--fov", type=float, default=70.0,
                     help="Horizontal FOV, used only without --calib")
    run.add_argument("--height", type=float, default=0.08,
                     help="Camera height, used only without --calib")
    run.add_argument("--pitch", type=float, default=20.0,
                     help="Downward tilt, used only without --calib")
    run.add_argument("--robot-radius", type=float, default=0.09, help="Metres")
    run.add_argument("--range-x", type=float, default=1.2, help="Costmap half-width, m")
    run.add_argument("--range-y", type=float, default=2.5, help="Costmap depth, m")
    run.add_argument("--resolution", type=float, default=0.05, help="Cell size, m")
    run.add_argument("--no-learn", action="store_true",
                     help="Do not update the floor model (for replaying footage)")
    run.add_argument("--save", help="Write the combined view to this video file")
    run.add_argument("--verbose", action="store_true", help="Print every frame")
    run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
