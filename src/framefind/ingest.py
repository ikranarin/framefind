"""Find videos and turn them into timestamped frames with ffmpeg."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from framefind.config import VIDEO_EXTENSIONS, FramefindError


class VideoError(FramefindError):
    """A video that cannot be read."""


def find_videos(folder: Path) -> list[Path]:
    """Return the absolute paths of all videos below ``folder``, sorted."""
    if not folder.is_dir():
        raise FramefindError(f"not a folder: {folder}")
    return sorted(
        path
        for path in folder.resolve().rglob("*")
        if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()
    )


def _run_error(stderr: str, fallback: str) -> str:
    lines = stderr.strip().splitlines()
    return lines[-1] if lines else fallback


def probe_duration(path: Path) -> float | None:
    """Return the duration in seconds, or None if the container does not state one.

    Raises VideoError if the file is unreadable or has no video stream.
    """
    command = ["ffprobe", "-v", "error", "-select_streams", "V:0"]
    command += ["-show_entries", "stream=index:format=duration", "-of", "json", f"file:{path}"]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise VideoError(_run_error(result.stderr, "ffprobe failed"))
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise VideoError("no video stream")
    duration = info.get("format", {}).get("duration")
    return float(duration) if duration else None


def sample_frames(path: Path, fps: float, size: int) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(timestamp in seconds, RGB uint8 array of size x size x 3)`` at ``fps``.

    Frames are stretched to a square, which is what SigLIP's own preprocessing does.
    Raises VideoError if ffmpeg fails or produces no frames.
    """
    duration = probe_duration(path)
    # round=up picks the frame on screen at each timestamp; the default is up to
    # half an interval late. start_time=0 keeps timestamps aligned with the player
    # when the video stream starts after the audio.
    filters = f"fps={fps}:start_time=0:round=up,scale={size}:{size}:flags=bilinear"
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", f"file:{path}", "-map", "0:V:0"]
    command += ["-vf", filters, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    frame_bytes = size * size * 3
    count = 0
    # stderr goes to a file so a chatty ffmpeg cannot fill a pipe and deadlock.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        assert process.stdout is not None
        try:
            while len(data := process.stdout.read(frame_bytes)) == frame_bytes:
                timestamp = count / fps
                if count and duration is not None and timestamp >= duration:
                    break  # a padding frame past the end; players cannot seek to it
                yield timestamp, np.frombuffer(data, np.uint8).reshape(size, size, 3)
                count += 1
            else:
                if process.wait() != 0:
                    errors.seek(0)
                    message = errors.read().decode(errors="replace")
                    raise VideoError(_run_error(message, "ffmpeg failed"))
        finally:
            process.kill()
            process.stdout.close()
            process.wait()
    if count == 0:
        raise VideoError("no frames could be decoded")


def save_frame(path: Path, timestamp: float, output: Path, max_size: tuple[int, int]) -> None:
    """Save the frame shown at ``timestamp`` as a JPEG that fits in ``max_size``.

    ``output`` appears only once it is complete. Raises VideoError if ffmpeg fails.
    """
    width, height = max_size
    scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "frame.jpg"
        # Seeking returns the first frame at or after the timestamp. In the last moments
        # of a video there may be none; the last frame is then the one on screen.
        attempts = [
            (timestamp, ["-frames:v", "1"]),
            (max(timestamp - 2, 0), ["-update", "1"]),
        ]
        message = ""
        for start, frames in attempts:
            command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(start)]
            command += ["-i", f"file:{path}", "-map", "0:V:0", "-vf", scale, *frames]
            command += ["-q:v", "3", str(temporary)]
            result = subprocess.run(command, capture_output=True, text=True, errors="replace")
            if result.returncode == 0 and temporary.is_file():
                os.replace(temporary, output)
                return
            message = result.stderr
    raise VideoError(_run_error(message, "no frame could be decoded"))


def file_stat(path: Path) -> tuple[int, int]:
    """Return ``(size in bytes, modification time in nanoseconds)``."""
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns
