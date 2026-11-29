"""Verify Assignment 2 submission files (workbook.html and video_url.txt)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import requests


def check_workbook(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing workbook HTML file at {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.lstrip().startswith("<!DOCTYPE html>"):
        raise ValueError(
            f"{path} does not start with '<!DOCTYPE html>'. "
            "Export your Jupyter notebook properly using nbconvert / Jupyter HTML export."
        )
    print(f"[OK] {path.name} exists and looks like a valid HTML export ({path.stat().st_size / 1024:.1f} KB).")


def check_video_url(path: Path, verify_remote: bool = False) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing video URL file at {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != 1:
        raise ValueError(f"{path} must contain exactly 1 non-empty line, found {len(lines)}.")
    url = lines[0]

    if "youtube.com" in url or "youtu.be" in url:
        print(f"[OK] YouTube link detected: {url}")
        print("     Ensure the video visibility is set to Public or Unlisted (viewable via link).")
        return

    file_id = None
    if "id=" in url:
        file_id = url.split("id=")[1].split("&")[0].split("/")[0]
    elif "/d/" in url:
        file_id = url.split("/d/")[1].split("/")[0]

    if not file_id:
        raise ValueError(
            "Could not extract Google Drive FILE_ID. Expected format:\n"
            "  https://drive.google.com/file/d/FILE_ID/view?usp=drive_link\n"
            "  or https://www.youtube.com/watch?v=VIDEO_ID"
        )

    print(f"[OK] Google Drive FILE_ID detected: {file_id}")
    if not verify_remote:
        print("     Run with --verify-remote to test downloading >1 MB video/mp4 from Google Drive.")
        return

    dl_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    resp = requests.get(dl_url, stream=True, timeout=30)
    chunk = next(resp.iter_content(chunk_size=1024 * 1024), b"")
    if len(chunk) < 1024 * 1024:
        decoded = chunk.decode("utf-8", errors="ignore")
        if "Virus scan warning" in decoded and 'uuid" value="' in decoded:
            uuid = decoded.split('uuid" value="')[1].split('"')[0]
            dl_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t&uuid={uuid}"
            resp = requests.get(dl_url, stream=True, timeout=30)
            chunk = next(resp.iter_content(chunk_size=1024 * 1024), b"")
        else:
            raise ValueError(
                f"Downloaded chunk is < 1 MB ({len(chunk)} bytes). "
                "Verify 'Anyone with the link' sharing is enabled and file is > 1 MB."
            )

    if len(chunk) < 1024 * 1024:
        raise ValueError(f"Video stream appears smaller than 1 MB ({len(chunk)} bytes).")
    print(f"[OK] Remote Google Drive link is downloadable and >= 1 MB.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CSE 158/258 Assignment 2 submission.")
    parser.add_argument("--submission-dir", default="submission", help="Directory containing workbook.html and video_url.txt")
    parser.add_argument("--verify-remote", action="store_true", help="Also check Google Drive downloadability")
    args = parser.parse_args()

    sub_dir = Path(args.submission_dir)
    try:
        check_workbook(sub_dir / "workbook.html")
        check_video_url(sub_dir / "video_url.txt", verify_remote=args.verify_remote)
    except Exception as exc:
        print(f"[FAIL] {exc}")
        sys.exit(1)

    print("[PASS] All local submission checks passed!")


if __name__ == "__main__":
    main()
