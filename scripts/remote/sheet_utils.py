#!/usr/bin/env python3
"""Shared utility for building standardized 6-angle strips, 4-scenario front/back sheets,
36-frame turntable sequences, and H.264 MP4 videos across all 3 tracks."""
import os
import subprocess
from typing import List, Tuple
from PIL import Image, ImageDraw

STRIP_ANGLES = [0, 60, 120, 180, 240, 300]


def _draw_header(img: Image.Image, text: str, h: int = 36) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + h), (22, 24, 28))
    out.paste(img, (0, h))
    dr = ImageDraw.Draw(out)
    dr.text((12, 10), text, fill=(242, 244, 248))
    return out


def encode_mp4_from_frames(frames_dir: str, out_mp4: str, fps: int = 24, pattern: str = "frame_%03d.png") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(frames_dir, pattern),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)


def build_6angle_strip(frame_paths: List[str], out_path: str, title: str, tile_w: int = 360, tile_h: int = 640) -> None:
    """Given >= 36 ordered frames spanning [0..360), pick 0, 60, 120, 180, 240, 300 deg."""
    n = len(frame_paths)
    assert n >= 6, f"Need at least 6 frames, got {n}"
    tiles = []
    for deg in STRIP_ANGLES:
        idx = int(round((deg / 360.0) * n)) % n
        im = Image.open(frame_paths[idx]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        tiles.append(_draw_header(im, f"{deg} deg"))
    bar_h = 44
    sheet = Image.new("RGB", (tile_w * 6, tiles[0].height + bar_h), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 12), title, fill=(255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * tile_w, bar_h))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, "PNG")


def build_4scenario_front_back_sheet(
    scenario_pairs: List[Tuple[str, str, str]],
    out_path: str,
    title: str,
    tile_w: int = 360,
    tile_h: int = 640,
) -> None:
    """scenario_pairs: list of (label, front_0_path, back_180_path) for 4 scenarios."""
    row_top, row_bot = [], []
    for label, fp, bp in scenario_pairs:
        f_im = Image.open(fp).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        b_im = Image.open(bp).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        row_top.append(_draw_header(f_im, f"{label} — Front (0 deg)"))
        row_bot.append(_draw_header(b_im, f"{label} — Back (180 deg)"))
    bar_h = 44
    th = row_top[0].height
    sheet = Image.new("RGB", (tile_w * len(scenario_pairs), th * 2 + bar_h), (16, 18, 22))
    dr = ImageDraw.Draw(sheet)
    dr.text((16, 12), title, fill=(255, 255, 255))
    for i, (t1, t2) in enumerate(zip(row_top, row_bot)):
        sheet.paste(t1, (i * tile_w, bar_h))
        sheet.paste(t2, (i * tile_w, bar_h + th))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, "PNG")
