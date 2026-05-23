"""
Debug/verification tool for split_hands.py

Saves annotated frames to debug/ folder showing:
  - Detected keyboard region and key grid
  - Note's key X position (orange line)
  - Hand centers (left=blue, right=red vertical lines)
  - Boundary midpoint between hands (green dashed line)
  - MediaPipe hand landmarks
  - Assigned hand decision info

Usage:
    uv run python debug_verify.py a.mkv a.mid [options]

Options:
    --every N        Annotate every N-th note (default: 10)
    --note-index N   Annotate a single note by index
    --time-range S E Annotate all notes between S and E seconds
    --offset F       Manual sync offset (seconds). If omitted, auto-detected.
    --output-dir D   Where to save images (default: debug/)
"""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from split_hands import (
    FINGERTIP_IDS,
    SEARCH_WINDOW,
    _make_hand_detector,
    build_key_map,
    detect_keyboard_region,
    estimate_offset,
    get_raw_hand_detections,
    load_midi_notes,
)


# ─── Drawing helpers ──────────────────────────────────────────────────────────

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(n: int) -> str:
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}"


def draw_keyboard_region(img, x_left, x_right, y_top, y_bottom):
    cv2.rectangle(img, (x_left, y_top), (x_right, y_bottom), (0, 255, 255), 2)
    cv2.putText(img, "keyboard", (x_left + 4, y_top - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def draw_key_grid(img, note_to_x, y_top, y_bottom, highlight_note=None):
    WHITE_IN_OCTAVE = {0, 2, 4, 5, 7, 9, 11}
    for note, x in note_to_x.items():
        ix = int(x)
        is_target = (note == highlight_note)
        if is_target:
            color, thickness = (0, 80, 255), 3
        elif (note % 12) in WHITE_IN_OCTAVE:
            color, thickness = (180, 180, 180), 1
        else:
            color, thickness = (100, 100, 100), 1
        cv2.line(img, (ix, y_top), (ix, y_bottom), color, thickness)
        if is_target:
            cv2.putText(img, note_name(note), (ix - 10, y_top - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 2)


def draw_hand_landmarks(img, frame_for_detection, detector):
    """Draw hand landmarks on img. Returns raw detections list (sorted by center_x)."""
    CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
    ]
    h, w = frame_for_detection.shape[:2]
    rgb = cv2.cvtColor(frame_for_detection, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    PALETTE = [(255, 80, 80), (80, 80, 255), (80, 200, 80)]  # BGR per hand
    raw_dets = []

    if not result.hand_landmarks:
        return raw_dets

    for idx, (landmarks, handedness_list) in enumerate(
            zip(result.hand_landmarks, result.handedness)):
        color = PALETTE[idx % len(PALETTE)]
        mp_label = handedness_list[0].category_name
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        for a, b in CONNECTIONS:
            cv2.line(img, pts[a], pts[b], color, 1)
        for i, pt in enumerate(pts):
            r = 5 if i in FINGERTIP_IDS else 3
            cv2.circle(img, pt, r, color, -1)

        all_xs = [lm.x * w for lm in landmarks]
        center_x = sum(all_xs) / len(all_xs)
        tip_xs = [pts[i][0] for i in FINGERTIP_IDS]

        # Show MediaPipe's raw label near wrist (for reference only)
        cv2.putText(img, f"MP:{mp_label}", (pts[0][0] - 30, pts[0][1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        raw_dets.append({"center_x": center_x, "tip_xs": tip_xs})

    raw_dets.sort(key=lambda d: d["center_x"])
    return raw_dets


def draw_hand_state(img, left_x, right_x, y_top, y_bottom):
    """Draw vertical lines for left/right hand centers and the boundary."""
    h = img.shape[0]
    if left_x is not None:
        ix = int(left_x)
        cv2.line(img, (ix, 0), (ix, h), (255, 100, 100), 2)  # blue = left hand center
        cv2.putText(img, "L-center", (ix + 3, y_top - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 100), 1)
    if right_x is not None:
        ix = int(right_x)
        cv2.line(img, (ix, 0), (ix, h), (100, 100, 255), 2)  # red = right hand center
        cv2.putText(img, "R-center", (ix + 3, y_top - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1)
    if left_x is not None and right_x is not None:
        bx = int((left_x + right_x) / 2)
        # Dashed green line for boundary
        dash_len = 15
        for y in range(0, h, dash_len * 2):
            cv2.line(img, (bx, y), (bx, min(y + dash_len, h)), (0, 200, 0), 2)
        cv2.putText(img, "boundary", (bx + 3, y_top - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)


def draw_info_box(img, note, left_x, right_x, frame_idx, fps):
    key_x = note.get("debug_key_x")
    boundary = (left_x + right_x) / 2 if (left_x and right_x) else None

    lines = [
        f"Note #{note.get('_idx', '?')}  {note_name(note['note'])} (MIDI {note['note']})",
        f"  MIDI time: {note['start_sec']:.3f}s",
        f"  Video frame: {frame_idx} ({frame_idx / fps:.3f}s)",
        f"  Key X: {key_x:.1f}px" if key_x is not None else "  Key X: N/A",
        f"  Left center X:  {left_x:.1f}px" if left_x is not None else "  Left center X: (unknown)",
        f"  Right center X: {right_x:.1f}px" if right_x is not None else "  Right center X: (unknown)",
        f"  Boundary: {boundary:.1f}px" if boundary is not None else "  Boundary: N/A",
        "",
        f"  => Assigned: {note.get('hand', '?')}  [{note.get('hand_source', '?')}]",
    ]

    pad, line_h = 8, 22
    box_h = pad * 2 + line_h * len(lines)
    box_w = 380
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (box_w, box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    for i, line in enumerate(lines):
        y = pad + (i + 1) * line_h - 4
        color = (120, 255, 120) if line.startswith("  =>") else (240, 240, 240)
        cv2.putText(img, line, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)


# ─── Main annotation loop ─────────────────────────────────────────────────────

def annotate_notes(notes_to_debug: list[dict], all_notes: list[dict],
                   video_path: str, offset: float,
                   note_to_x: dict, kb_region: tuple,
                   output_dir: Path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x_left, x_right, y_top, y_bottom = kb_region

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build index of notes sorted by time (to replay state up to each target)
    note_by_idx = {n["_idx"]: n for n in all_notes}

    with _make_hand_detector() as detector:
        # Replay state up to each target note, in chronological order
        target_set = {n["_idx"] for n in notes_to_debug}
        left_x: float | None = None
        right_x: float | None = None
        saved = set()

        for note in all_notes:
            video_time = note["start_sec"] + offset
            target_frame = int(video_time * fps)
            target_frame = max(0, min(target_frame, total_frames - 1))

            # Search for frame with 2 hands to update state
            best_dets: list[dict] = []
            for df in range(-SEARCH_WINDOW, SEARCH_WINDOW + 1):
                fidx = target_frame + df
                if fidx < 0 or fidx >= total_frames:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame_tmp = cap.read()
                if not ret:
                    continue
                dets = get_raw_hand_detections(frame_tmp, detector)
                if len(dets) >= 2:
                    best_dets = dets
                    break

            if len(best_dets) >= 2:
                left_x = best_dets[0]["center_x"]
                right_x = best_dets[-1]["center_x"]

            # Assign hand for this note (same logic as split_hands.py)
            key_x = note_to_x.get(note["note"])
            if left_x is not None and right_x is not None and key_x is not None:
                boundary = (left_x + right_x) / 2
                note["hand"] = "Left" if key_x < boundary else "Right"
                note["hand_source"] = "vision"
                note["debug_key_x"] = key_x
            else:
                pitch_mid = (min(n["note"] for n in all_notes) +
                             max(n["note"] for n in all_notes)) / 2
                note["hand"] = "Left" if note["note"] < pitch_mid else "Right"
                note["hand_source"] = "heuristic"
                note["debug_key_x"] = key_x

            # Save annotated image only for target notes
            if note["_idx"] not in target_set or note["_idx"] in saved:
                continue
            saved.add(note["_idx"])

            # Read the target frame for visualization
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = cap.read()
            if not ret:
                print(f"  [!] Cannot read frame {target_frame}")
                continue

            draw_keyboard_region(frame, x_left, x_right, y_top, y_bottom)
            draw_key_grid(frame, note_to_x, y_top, y_bottom,
                          highlight_note=note["note"])
            draw_hand_state(frame, left_x, right_x, y_top, y_bottom)
            draw_hand_landmarks(frame, frame.copy(), detector)
            draw_info_box(frame, note, left_x, right_x, target_frame, fps)

            fname = output_dir / f"note_{note['_idx']:04d}_{note_name(note['note'])}.jpg"
            cv2.imwrite(str(fname), frame)
            src = note.get("hand_source", "?")
            lx_str = f"{left_x:.0f}" if left_x is not None else "None"
            rx_str = f"{right_x:.0f}" if right_x is not None else "None"
            print(f"  Saved: {fname}  hand={note['hand']}({src})  "
                  f"left_x={lx_str}  right_x={rx_str}")

    cap.release()


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Debug/verify split_hands pipeline")
    parser.add_argument("video")
    parser.add_argument("midi")
    parser.add_argument("--every",      type=int,   default=10)
    parser.add_argument("--note-index", type=int,   default=None)
    parser.add_argument("--time-range", type=float, nargs=2, default=None,
                        metavar=("START", "END"))
    parser.add_argument("--offset",     type=float, default=None)
    parser.add_argument("--output-dir", default="debug")
    args = parser.parse_args()

    print("=== Debug Verify ===")

    print("[1/4] Loading MIDI...")
    notes, _ = load_midi_notes(args.midi)
    for i, n in enumerate(notes):
        n["_idx"] = i
    note_pitches = [n["note"] for n in notes]
    note_min, note_max = min(note_pitches), max(note_pitches)
    print(f"      {len(notes)} notes loaded")

    print("[2/4] Sync...")
    if args.offset is not None:
        offset = args.offset
        print(f"      Manual offset: {offset:+.3f}s")
    else:
        offset = estimate_offset(args.video, notes)

    print("[3/4] Detecting keyboard...")
    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
    ret, sample_frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Cannot read sample frame")

    kb_region = detect_keyboard_region(sample_frame)
    x_left, x_right, y_top, y_bottom = kb_region
    print(f"      Keyboard: x=[{x_left},{x_right}], y=[{y_top},{y_bottom}]")
    note_to_x = build_key_map(x_left, x_right, note_min, note_max)

    if args.note_index is not None:
        targets = [notes[args.note_index]]
    elif args.time_range is not None:
        s, e = args.time_range
        targets = [n for n in notes if s <= n["start_sec"] <= e]
    else:
        targets = notes[::args.every]

    print(f"[4/4] Annotating {len(targets)} note(s) → {args.output_dir}/")
    annotate_notes(targets, notes, args.video, offset,
                   note_to_x, kb_region, Path(args.output_dir))

    print(f"\nDone! {len(targets)} images saved to {args.output_dir}/")
    print("Tips:")
    print("  Adjust sync: --offset <seconds>")
    print("  Single note: --note-index <N>")
    print("  Time range:  --time-range <start> <end>")


if __name__ == "__main__":
    main()
