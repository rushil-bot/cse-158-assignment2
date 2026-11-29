"""Combine the slide renders and the Sable clips into one MP4.

Run from the repo root after render_hd.ps1 (frames) and gen_sable_clips.py (audio):
    python presentation/_build/build_video.py
Each slide stays on screen for its clip plus a 1 s gap of room tone; the video
opens with a short lead-in and fades in/out.
"""
import subprocess
from pathlib import Path

FRAMES = Path("presentation/video/frames")
CLIPS = Path("presentation/audio/laptop_mic")
WORK = Path("presentation/video/_work")
OUT = Path("presentation/video/cse158_assignment2_presentation.mp4")
LEAD, GAP, TAIL = 0.5, 1.0, 1.5
ROOM = "anoisesrc=color=pink:amplitude=0.012:sample_rate=44100"  # matches the normalised clips' room tone
N = 26


def run(*args):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


def dur(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout)


WORK.mkdir(parents=True, exist_ok=True)

# 1. Decode every clip to WAV (avoids MP3 priming gaps drifting the sync) and build the room-tone pieces.
for name, secs in (("lead", LEAD), ("gap", GAP), ("tail", TAIL)):
    run("-f", "lavfi", "-i", f"{ROOM}:duration={secs}", "-ac", "1", str(WORK / f"{name}.wav"))
wavs, shows = [], []
for i in range(1, N + 1):
    w = WORK / f"clip{i:02d}.wav"
    run("-i", str(CLIPS / f"clip{i:02d}.mp3"), "-ac", "1", "-ar", "44100", str(w))
    d = dur(w)
    first, last = i == 1, i == N
    shows.append(d + (LEAD if first else 0) + (TAIL if last else GAP))
    wavs += ([WORK / "lead.wav"] if first else []) + [w] + [WORK / ("tail.wav" if last else "gap.wav")]

# 2. Audio track.
(WORK / "audio.txt").write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in wavs), encoding="utf-8")
run("-f", "concat", "-safe", "0", "-i", str(WORK / "audio.txt"), "-c", "copy", str(WORK / "audio.wav"))
total = dur(WORK / "audio.wav")

# 3. Slide timeline (concat demuxer needs the last file repeated).
lines = []
for i, s in enumerate(shows, 1):
    lines += [f"file '{(FRAMES / f'slide_{i:02d}.png').resolve().as_posix()}'", f"duration {s:.3f}"]
lines.append(f"file '{(FRAMES / f'slide_{N:02d}.png').resolve().as_posix()}'")
(WORK / "video.txt").write_text("\n".join(lines), encoding="utf-8")

# 4. Encode.
OUT.parent.mkdir(parents=True, exist_ok=True)
run("-f", "concat", "-safe", "0", "-i", str(WORK / "video.txt"), "-i", str(WORK / "audio.wav"),
    "-vf", f"fps=30,format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st={total - 0.8:.3f}:d=0.8",
    "-af", f"afade=t=in:st=0:d=0.3,afade=t=out:st={total - 0.8:.3f}:d=0.8",
    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-tune", "stillimage",
    "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}", "-movflags", "+faststart", str(OUT))

t = 0.0
for i, s in enumerate(shows, 1):
    print(f"slide {i:02d} at {int(t // 60):02d}:{t % 60:05.2f}")
    t += s
print(f"Wrote {OUT} ({dur(OUT) / 60:.2f} min, audio {total / 60:.2f} min)")
