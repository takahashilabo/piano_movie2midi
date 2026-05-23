"""
Piano hand separator: assigns each MIDI note to left or right hand
by analyzing the corresponding video frame with MediaPipe Hands.

Usage:
    uv run python split_hands.py a.mkv a.mid [--output-dir .]
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import librosa
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import mido
import numpy as np
import scipy.signal

_MODEL_PATH = str(Path(__file__).parent / "hand_landmarker.task")


# ─── MIDI utilities ───────────────────────────────────────────────────────────

def load_midi_notes(midi_path: str) -> tuple[list[dict], mido.MidiFile]:
    """Return list of note dicts with absolute time in seconds, plus the raw MidiFile."""
    mid = mido.MidiFile(midi_path)
    tempo = 500000  # default 120 BPM
    notes = []

    for track in mid.tracks:
        abs_ticks = 0
        abs_sec = 0.0
        active: dict[int, dict] = {}

        for msg in track:
            abs_ticks += msg.time
            abs_sec += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)

            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = {
                    "note": msg.note,
                    "velocity": msg.velocity,
                    "start_sec": abs_sec,
                    "start_ticks": abs_ticks,
                    "channel": msg.channel,
                }
            elif msg.type in ("note_off",) or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    n = active.pop(msg.note)
                    n["end_sec"] = abs_sec
                    n["end_ticks"] = abs_ticks
                    notes.append(n)

    notes.sort(key=lambda n: n["start_sec"])
    return notes, mid


# ─── Audio-MIDI synchronisation ───────────────────────────────────────────────

def extract_audio(video_path: str, tmp_wav: str) -> np.ndarray:
    """Extract mono audio from video to a temp wav, return (samples, sr)."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", "22050",
         "-vn", tmp_wav],
        check=True, capture_output=True,
    )
    y, sr = librosa.load(tmp_wav, sr=22050, mono=True)
    return y, sr


def midi_onset_times(notes: list[dict]) -> np.ndarray:
    """Return sorted array of MIDI note start times (seconds)."""
    return np.array(sorted(set(n["start_sec"] for n in notes)))


def estimate_offset(video_path: str, notes: list[dict]) -> float:
    """
    Estimate time offset: video_time = midi_time + offset
    Uses cross-correlation between audio onset envelope and MIDI onset envelope.
    """
    print("[sync] Extracting audio from video...")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_wav = f.name

    y, sr = extract_audio(video_path, tmp_wav)

    print("[sync] Computing onset envelopes...")
    # Audio onset strength envelope
    hop = 512
    audio_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    times_audio = librosa.frames_to_time(np.arange(len(audio_env)), sr=sr, hop_length=hop)

    # MIDI onset envelope (Gaussian-smoothed)
    midi_onsets = midi_onset_times(notes)
    duration = max(times_audio[-1], midi_onsets[-1]) + 2.0
    t = np.arange(0, duration, times_audio[1] - times_audio[0])
    midi_env = np.zeros(len(t))
    sigma_frames = int(0.02 / (t[1] - t[0]))  # 20 ms Gaussian
    for onset in midi_onsets:
        idx = int(onset / (t[1] - t[0]))
        if 0 <= idx < len(midi_env):
            midi_env[idx] += 1.0
    if sigma_frames > 0:
        midi_env = scipy.ndimage.gaussian_filter1d(midi_env, sigma_frames)

    # Align lengths
    min_len = min(len(audio_env), len(midi_env))
    a = audio_env[:min_len]
    m = midi_env[:min_len]
    a = (a - a.mean()) / (a.std() + 1e-9)
    m = (m - m.mean()) / (m.std() + 1e-9)

    # Cross-correlation
    corr = scipy.signal.correlate(a, m, mode="full")
    lag_frames = np.argmax(corr) - (len(m) - 1)
    frame_duration = times_audio[1] - times_audio[0]
    offset = lag_frames * frame_duration

    print(f"[sync] Estimated offset: {offset:+.3f}s  (video_time = midi_time + offset)")
    return float(offset)


# ─── Keyboard detection ────────────────────────────────────────────────────────

def detect_keyboard_region(frame: np.ndarray) -> tuple[int, int, int, int]:
    """
    Detect the bounding box of the piano keyboard in the frame.
    Returns (x_left, x_right, y_top, y_bottom) in pixels.
    White keys are bright and have strong vertical edges.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Look for bright horizontal band (white keys)
    row_brightness = gray.mean(axis=1)
    # Smooth
    row_brightness = scipy.ndimage.uniform_filter1d(row_brightness, 20)
    threshold = row_brightness.max() * 0.7
    bright_rows = np.where(row_brightness > threshold)[0]

    if len(bright_rows) == 0:
        # Fallback: use bottom half of frame
        return 0, w, h // 2, h

    y_top = int(bright_rows[0])
    y_bottom = int(bright_rows[-1])

    # Detect vertical edges (key boundaries) in the bright band
    band = gray[y_top:y_bottom, :]
    edges = cv2.Sobel(band, cv2.CV_64F, 1, 0, ksize=3)
    col_edge = np.abs(edges).mean(axis=0)
    col_edge_smooth = scipy.ndimage.uniform_filter1d(col_edge, 5)

    # Find leftmost / rightmost active column
    active = np.where(col_edge_smooth > col_edge_smooth.max() * 0.1)[0]
    x_left = int(active[0]) if len(active) > 0 else 0
    x_right = int(active[-1]) if len(active) > 0 else w

    return x_left, x_right, y_top, y_bottom


def build_key_map(x_left: int, x_right: int,
                  note_min: int, note_max: int,
                  piano_low: int = 21, piano_high: int = 108) -> dict:
    """
    Build a linear mapping: MIDI note number → x pixel center.

    Maps the FULL standard 88-key range (A0=21 .. C8=108) linearly across
    [x_left, x_right], then returns entries only for [note_min, note_max].
    This ensures D5 lands at the correct screen position even when the MIDI
    file only covers a sub-range of the keyboard.
    """
    WHITE_IN_OCTAVE = {0, 2, 4, 5, 7, 9, 11}  # C D E F G A B
    BLACK_IN_OCTAVE = {1, 3, 6, 8, 10}

    # All white keys across the full piano range
    all_white = [n for n in range(piano_low, piano_high + 1)
                 if (n % 12) in WHITE_IN_OCTAVE]
    n_white = len(all_white)
    if n_white == 0:
        return {}

    key_width_px = (x_right - x_left) / n_white

    # Assign X to every key in the full range
    full_map: dict[int, float] = {}
    for i, note in enumerate(all_white):
        full_map[note] = x_left + (i + 0.5) * key_width_px

    # Black keys: midpoint between adjacent white keys
    for note in range(piano_low, piano_high + 1):
        if (note % 12) in BLACK_IN_OCTAVE:
            prev_w = note - 1
            next_w = note + 1
            x_prev = full_map.get(prev_w, x_left)
            x_next = full_map.get(next_w, x_right)
            full_map[note] = (x_prev + x_next) / 2.0

    # Return only the notes present in the MIDI
    note_to_x = {n: full_map[n] for n in range(note_min, note_max + 1)
                 if n in full_map}

    return note_to_x


# ─── Hand tracking ────────────────────────────────────────────────────────────

def _make_hand_detector():
    base_options = mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


FINGERTIP_IDS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
SEARCH_WINDOW = 3  # frames to search around note onset


def get_raw_hand_detections(frame: np.ndarray, detector) -> list[dict]:
    """
    Run MediaPipe on one frame.
    Returns a list of dicts sorted by center_x ascending:
        [{'center_x': float, 'tip_xs': [float, ...]}, ...]
    The list has 0, 1, or 2 entries.
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    detections = []
    if not result.hand_landmarks:
        return detections

    for landmarks, _ in zip(result.hand_landmarks, result.handedness):
        all_xs = [lm.x * w for lm in landmarks]
        center_x = sum(all_xs) / len(all_xs)
        tip_xs = [landmarks[i].x * w for i in FINGERTIP_IDS]
        detections.append({"center_x": center_x, "tip_xs": tip_xs})

    detections.sort(key=lambda d: d["center_x"])
    return detections


# ─── Note → hand assignment ───────────────────────────────────────────────────

def assign_hands(notes: list[dict],
                 video_path: str,
                 offset: float,
                 note_to_x: dict,
                 note_min: int,
                 note_max: int) -> list[dict]:
    """
    Assign each note to "Left" or "Right" hand.

    Hand state rules:
    - 2 hands detected in a frame: leftmost → Left, rightmost → Right.
      Update the stored (left_x, right_x) state.
    - 0 or 1 hand detected: keep the last stored state (do NOT update).
    - No state yet: fall back to pitch heuristic.

    Note assignment: compare the note's keyboard X position against the
    midpoint between left_x and right_x. Left half → Left, right half → Right.
    This is robust to hands being partially cut off at the frame edge.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pitch_mid = (note_min + note_max) / 2

    # Persistent hand state: updated only when both hands are visible
    left_x: float | None = None
    right_x: float | None = None

    with _make_hand_detector() as detector:
        for i, note in enumerate(notes):
            video_time = note["start_sec"] + offset
            target_frame = int(video_time * fps)
            target_frame = max(0, min(target_frame, total_frames - 1))

            # Search nearby frames; prefer any frame where 2 hands are visible
            best_detections: list[dict] = []
            for df in range(-SEARCH_WINDOW, SEARCH_WINDOW + 1):
                fidx = target_frame + df
                if fidx < 0 or fidx >= total_frames:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, frame = cap.read()
                if not ret:
                    continue
                dets = get_raw_hand_detections(frame, detector)
                if len(dets) >= 2:
                    best_detections = dets
                    break  # found both hands; no need to search further

            # Update state only when both hands are confidently detected
            if len(best_detections) >= 2:
                left_x = best_detections[0]["center_x"]   # leftmost = Left
                right_x = best_detections[-1]["center_x"]  # rightmost = Right

            # Assign note
            key_x = note_to_x.get(note["note"])
            if left_x is not None and right_x is not None and key_x is not None:
                boundary = (left_x + right_x) / 2
                note["hand"] = "Left" if key_x < boundary else "Right"
                note["hand_source"] = "vision"
                note["debug_left_x"] = left_x
                note["debug_right_x"] = right_x
                note["debug_boundary"] = boundary
                note["debug_key_x"] = key_x
            else:
                note["hand"] = "Left" if note["note"] < pitch_mid else "Right"
                note["hand_source"] = "heuristic"

            if (i + 1) % 50 == 0:
                state = f"left_x={left_x:.0f}, right_x={right_x:.0f}" \
                    if left_x is not None else "no state yet"
                print(f"[assign] {i+1}/{len(notes)} notes  ({state})")

    cap.release()
    return notes


# ─── MIDI output ──────────────────────────────────────────────────────────────

def write_split_midi(notes: list[dict], src_mid: mido.MidiFile,
                     output_dir: str) -> tuple[str, str]:
    """Write left.mid and right.mid from the assigned notes list."""
    output_dir = Path(output_dir)

    # Get original tempo from track 0
    tempo = 500000
    for msg in src_mid.tracks[0]:
        if msg.type == "set_tempo":
            tempo = msg.tempo
            break

    def make_mid(hand_notes: list[dict], channel: int) -> mido.MidiFile:
        out = mido.MidiFile(type=0, ticks_per_beat=src_mid.ticks_per_beat)
        track = mido.MidiTrack()
        out.tracks.append(track)

        track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))

        events = []
        for n in hand_notes:
            events.append((n["start_ticks"], "on", n["note"], n["velocity"], channel))
            events.append((n["end_ticks"], "off", n["note"], 0, channel))
        events.sort(key=lambda e: e[0])

        prev_tick = 0
        for tick, etype, note, vel, ch in events:
            delta = tick - prev_tick
            msg = mido.Message("note_on", channel=ch, note=note,
                               velocity=vel, time=delta)
            track.append(msg)
            prev_tick = tick

        return out

    left_notes = [n for n in notes if n["hand"] == "Left"]
    right_notes = [n for n in notes if n["hand"] == "Right"]

    left_path = str(output_dir / "left.mid")
    right_path = str(output_dir / "right.mid")
    make_mid(left_notes, channel=0).save(left_path)
    make_mid(right_notes, channel=1).save(right_path)

    # Combined 2-track MIDI (right hand = track 1, left hand = track 2)
    piano = mido.MidiFile(type=1, ticks_per_beat=src_mid.ticks_per_beat)
    tempo_track = mido.MidiTrack()
    piano.tracks.append(tempo_track)
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    tempo_track.append(mido.MetaMessage("track_name", name="Right Hand", time=0))

    def make_track(hand_notes, channel, name):
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=name, time=0))
        events = []
        for n in hand_notes:
            events.append((n["start_ticks"], n["note"], n["velocity"], channel))
            events.append((n["end_ticks"], n["note"], 0, channel))
        events.sort(key=lambda e: e[0])
        prev_tick = 0
        for tick, note, vel, ch in events:
            track.append(mido.Message("note_on", channel=ch, note=note,
                                      velocity=vel, time=tick - prev_tick))
            prev_tick = tick
        return track

    piano.tracks.append(make_track(right_notes, channel=0, name="Right Hand"))
    piano.tracks.append(make_track(left_notes,  channel=1, name="Left Hand"))
    piano_path = str(output_dir / "piano.mid")
    piano.save(piano_path)

    return left_path, right_path, piano_path


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Split piano MIDI into left/right hands using video.")
    parser.add_argument("video", help="Input video file (e.g. a.mkv)")
    parser.add_argument("midi", help="Input MIDI file (e.g. a.mid)")
    parser.add_argument("--output-dir", default=".", help="Directory for output MIDI files")
    parser.add_argument("--offset", type=float, default=None,
                        help="Manual time offset in seconds (video_time = midi_time + offset). "
                             "Skips automatic sync.")
    args = parser.parse_args()

    print("=== Piano Hand Separator ===")
    print(f"Video: {args.video}")
    print(f"MIDI:  {args.midi}")

    # 1. Load MIDI
    print("\n[1/5] Loading MIDI...")
    notes, src_mid = load_midi_notes(args.midi)
    note_pitches = [n["note"] for n in notes]
    note_min, note_max = min(note_pitches), max(note_pitches)
    print(f"      {len(notes)} notes, pitch range {note_min}-{note_max}, "
          f"duration {src_mid.length:.1f}s")

    # 2. Estimate MIDI-video offset
    print("\n[2/5] Synchronising MIDI and video...")
    if args.offset is not None:
        offset = args.offset
        print(f"      Using manual offset: {offset:+.3f}s")
    else:
        offset = estimate_offset(args.video, notes)

    # 3. Detect keyboard region from a sample frame
    print("\n[3/5] Detecting keyboard layout...")
    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample 5 frames and take the one with brightest bottom region
    sample_frames = []
    for pct in [0.1, 0.3, 0.5, 0.7, 0.9]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * pct))
        ret, frame = cap.read()
        if ret:
            sample_frames.append(frame)
    cap.release()

    if not sample_frames:
        raise RuntimeError("Could not read any frames from video.")

    # Use median-brightness frame
    best_frame = sample_frames[len(sample_frames) // 2]
    x_left, x_right, y_top, y_bottom = detect_keyboard_region(best_frame)
    print(f"      Keyboard region: x=[{x_left},{x_right}], y=[{y_top},{y_bottom}]")

    note_to_x = build_key_map(x_left, x_right, note_min, note_max)
    print(f"      Key map built for {len(note_to_x)} notes")

    # 4. Assign each note to a hand
    print(f"\n[4/5] Assigning {len(notes)} notes to hands (this may take a while)...")
    notes = assign_hands(notes, args.video, offset, note_to_x, note_min, note_max)

    # Summary
    left_count = sum(1 for n in notes if n["hand"] == "Left")
    right_count = sum(1 for n in notes if n["hand"] == "Right")
    vision_count = sum(1 for n in notes if n.get("hand_source") == "vision")
    heuristic_count = sum(1 for n in notes if n.get("hand_source") == "heuristic")
    print(f"      Left: {left_count}, Right: {right_count}")
    print(f"      Vision-assigned: {vision_count}, Heuristic-fallback: {heuristic_count}")

    # 5. Write output MIDIs
    print("\n[5/5] Writing output MIDI files...")
    left_path, right_path, piano_path = write_split_midi(notes, src_mid, args.output_dir)
    print(f"      Saved: {left_path}")
    print(f"      Saved: {right_path}")
    print(f"      Saved: {piano_path}")

    print("\nDone!")


if __name__ == "__main__":
    import scipy.ndimage  # ensure imported (used in detect_keyboard_region)
    main()
