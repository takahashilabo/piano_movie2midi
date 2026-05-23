"""
Fix piano.mscz exported from MIDI:
  - Remove the empty third staff (Staff id=3) from Part 2
  - Make Staff id=2 (left hand) display in bass clef
  - Tidy Part 2's instrument/staff definition to single-staff bass

Usage:
    uv run python fix_mscz.py [--input piano.mscz] [--out piano_fixed.pdf]
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
import mido

MUSESCORE = "/Applications/MuseScore 4.app/Contents/MacOS/mscore"


def shorten_notes(track: mido.MidiTrack, max_ticks: int) -> mido.MidiTrack:
    """
    Cap every note duration to max_ticks.
    Converts to absolute time, adjusts note-off events, then converts back.
    """
    # Build absolute-time event list
    abs_events = []
    t = 0
    for msg in track:
        t += msg.time
        abs_events.append((t, msg))

    # For each note_on, find its note_off and cap the gap
    # Build a map: (channel, note) → list of note_on absolute times
    active: dict[tuple, list] = {}
    result = []

    for abs_t, msg in abs_events:
        if msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            active.setdefault(key, []).append(abs_t)
            result.append((abs_t, msg))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active and active[key]:
                on_t = active[key].pop(0)
                # Cap duration
                capped_t = min(abs_t, on_t + max_ticks)
                result.append((capped_t, msg))
            else:
                result.append((abs_t, msg))
        else:
            result.append((abs_t, msg))

    result.sort(key=lambda x: x[0])

    # Convert back to delta time
    new_track = mido.MidiTrack()
    prev = 0
    for abs_t, msg in result:
        new_track.append(msg.copy(time=abs_t - prev))
        prev = abs_t
    return new_track


def prepare_midi(midi_path: str, max_note_beats: float = 1.0) -> str:
    """
    Return a temp MIDI file ready for MuseScore score import:
      - Note durations capped at max_note_beats quarter notes (default: 1 beat)
        → eliminates long sustain ties spanning multiple measures
      - Program changes for single-staff import:
          ch 0 (right hand) → program 40 = Violin  (treble, 1 staff)
          ch 1 (left hand)  → program 42 = Cello   (bass,   1 staff)
    """
    mid = mido.MidiFile(midi_path)
    max_ticks = int(mid.ticks_per_beat * max_note_beats)
    out = mido.MidiFile(type=mid.type, ticks_per_beat=mid.ticks_per_beat)

    for i, track in enumerate(mid.tracks):
        ch = 1 if i == 2 else 0
        program = 42 if ch == 1 else 40  # Cello / Violin

        # Cap note durations
        shortened = shorten_notes(track, max_ticks)

        # Insert program change before the first non-meta message
        new_track = mido.MidiTrack()
        inserted = False
        for msg in shortened:
            if not inserted and not msg.is_meta:
                new_track.append(
                    mido.Message("program_change", channel=ch,
                                 program=program, time=0))
                inserted = True
            new_track.append(msg)
        if not inserted:
            new_track.append(
                mido.Message("program_change", channel=ch,
                             program=program, time=0))
        out.tracks.append(new_track)

    tmp = tempfile.mktemp(suffix=".mid")
    out.save(tmp)
    return tmp


def fix_mscx(src: str, dst: str):
    ET.register_namespace("", "")
    tree = ET.parse(src)
    root = tree.getroot()

    score = root.find("Score")
    if score is None:
        score = root  # some versions have Score as root

    # ── 1. Fix Part definitions ───────────────────────────────────────────────
    parts = score.findall("Part")

    # ── 1. Rename instruments to Piano Right/Left Hand ────────────────────────
    #  (MuseScore imported Violin→Right Hand, Cello→Left Hand)
    parts = score.findall("Part")
    names = [("Piano, Right Hand", "Pno.R"), ("Piano, Left Hand", "Pno.L")]
    for part, (long_name, short_name) in zip(parts, names):
        # Part-level trackName
        tn = part.find("trackName")
        if tn is not None:
            tn.text = long_name
        inst = part.find("Instrument")
        if inst is None:
            continue
        for tag, val in [("longName", long_name),
                         ("shortName", short_name),
                         ("trackName", long_name)]:
            el = inst.find(tag)
            if el is not None:
                el.text = val
        print(f"  Renamed → {long_name}")

    tree.write(dst, encoding="unicode", xml_declaration=True)
    print(f"  Fixed mscx written to {dst}")


def fix_and_export(midi_path: str, out_pdf: str, max_note_beats: float = 1.0):
    """Full pipeline: MIDI → (program-changed MIDI) → mscz → fix mscx → PDF."""
    print(f"[1/4] Preparing MIDI (max note = {max_note_beats} beat(s))...")
    tmp_midi = prepare_midi(midi_path, max_note_beats=max_note_beats)

    print("[2/4] Generating mscz from MIDI via MuseScore...")
    tmp_mscz = tempfile.mktemp(suffix=".mscz")
    subprocess.run([MUSESCORE, tmp_midi, "-o", tmp_mscz],
                   capture_output=True, text=True)
    os.unlink(tmp_midi)
    if not os.path.exists(tmp_mscz):
        raise RuntimeError(f"MuseScore failed to create mscz from {midi_path}")
    print(f"  mscz: {tmp_mscz}")

    print("[3/4] Patching mscx...")
    work_dir = tempfile.mkdtemp()
    with zipfile.ZipFile(tmp_mscz, "r") as z:
        z.extractall(work_dir)
    os.unlink(tmp_mscz)

    mscx_files = [f for f in os.listdir(work_dir) if f.endswith(".mscx")]
    if not mscx_files:
        raise RuntimeError("No .mscx found in mscz")
    mscx_src = os.path.join(work_dir, mscx_files[0])
    fix_mscx(mscx_src, mscx_src + ".fixed")
    os.replace(mscx_src + ".fixed", mscx_src)

    print("[4/4] Repacking mscz...")
    fixed_mscz = tempfile.mktemp(suffix=".mscz")
    with zipfile.ZipFile(fixed_mscz, "w", zipfile.ZIP_DEFLATED) as zout:
        for dirpath, _, filenames in os.walk(work_dir):
            for fname in filenames:
                fpath = os.path.join(dirpath, fname)
                zout.write(fpath, os.path.relpath(fpath, work_dir))
    shutil.rmtree(work_dir)

    print("[5/5] Converting to PDF via MuseScore...")
    subprocess.run([MUSESCORE, fixed_mscz, "-o", out_pdf],
                   capture_output=True, text=True)
    os.unlink(fixed_mscz)
    if not os.path.exists(out_pdf):
        raise RuntimeError("PDF not generated")
    print(f"  Saved: {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description="Fix mscz clef layout and convert to PDF")
    parser.add_argument("--input", default="piano.mid")
    parser.add_argument("--out",   default="piano.pdf")
    args = parser.parse_args()

    print("=== Fix MSCZ + Generate PDF ===")
    fix_and_export(args.input, args.out)
    print(f"\nDone! → {args.out}")


if __name__ == "__main__":
    main()
