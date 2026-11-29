"""Generate all narration clips with ElevenLabs Sable (eleven_v4) + laptop-mic EQ.

Usage: python gen_sable_clips.py <api_key_file> [clip numbers...]
Run from the repo root. Raw clips are cached; delete one to regenerate it.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import requests

SABLE_ID = "34GELttw6Wph0HRuGIO3"
SETTINGS = {"stability": 0.40, "similarity_boost": 0.65}
GAP_S = 1.0

key_path = Path(sys.argv[1])
api_key = key_path.read_text(encoding="utf-8").strip() if key_path.exists() else None
only = set(sys.argv[2:])
root = Path("presentation/audio")
raw_dir, eq_dir = root / "raw", root / "laptop_mic"
raw_dir.mkdir(parents=True, exist_ok=True)
eq_dir.mkdir(parents=True, exist_ok=True)

md = Path("presentation/narration_script.md").read_text(encoding="utf-8")
blocks = re.findall(r"## Clip (\d+)[^\n]*\n.*?```text\n(.*?)\n```", md, flags=re.DOTALL)
assert len(blocks) == 26, f"expected 26 clips, found {len(blocks)}"


def dur(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


report = []
for num, text in blocks:
    text = re.sub(r"\n\s*\n", "\n\n", text.strip())
    raw = raw_dir / f"clip{num}.mp3"
    eq = eq_dir / f"clip{num}.mp3"
    if api_key and (not only or num in only) and (not raw.exists() or num in only):
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{SABLE_ID}?output_format=mp3_44100_128",
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={"text": text, "model_id": "eleven_v4", "voice_settings": SETTINGS},
            timeout=180,
        )
        if r.status_code != 200:
            print(f"FAIL clip {num}: HTTP {r.status_code} {r.text[:300]}")
            continue
        raw.write_bytes(r.content)
        print(f"OK raw clip {num} ({len(r.content)} bytes)")
    if not raw.exists():
        continue
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw),
        "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.0012:sample_rate=44100",
        "-filter_complex",
        "[0:a]highpass=f=110,lowpass=f=7500[v];[v][1:a]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[o]",
        "-map", "[o]", "-ac", "1", "-ar", "44100", "-b:a", "128k", str(eq),
    ], check=True)
    words = len(text.split())
    d = dur(eq)
    report.append({"clip": num, "words": words, "seconds": round(d, 2), "wpm": round(words / d * 60, 1)})

# Full-length preview with 1 s gaps between clips.
eq_files = [eq_dir / f"clip{n}.mp3" for n, _ in blocks if (eq_dir / f"clip{n}.mp3").exists()]
if len(eq_files) == 26:
    lst = root / "concat.txt"
    gap = root / "gap.mp3"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"anoisesrc=color=pink:amplitude=0.0012:sample_rate=44100:duration={GAP_S}",
                    "-ac", "1", "-b:a", "128k", str(gap)], check=True)
    lines = []
    for i, f in enumerate(eq_files):
        lines.append(f"file '{f.resolve().as_posix()}'")
        if i < len(eq_files) - 1:
            lines.append(f"file '{gap.resolve().as_posix()}'")
    lst.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-ac", "1", "-ar", "44100", "-b:a", "128k", str(root / "full_preview.mp3")], check=True)

total = sum(r["seconds"] for r in report) + GAP_S * (len(report) - 1)
(root / "durations.json").write_text(json.dumps({"clips": report, "total_seconds_with_gaps": round(total, 1)}, indent=2))
for r in report:
    print(r)
print(f"Total with {GAP_S:.0f}s gaps: {int(total // 60)}:{total % 60:04.1f}")
