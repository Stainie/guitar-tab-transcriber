"""What a media file holds, asked of ffprobe."""
import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

STEP_BACK = 0.5  # seconds: a clock that goes back further than this jumps; ffmpeg handles smaller steps
STEP_FORWARD = 600  # seconds: a pause longer than this is a jump too, not silence to fill in


class MediaError(Exception):
    """A file that can't be read, said in one sentence."""


@dataclass(frozen=True)
class MediaInfo:
    """Times are seconds; the start of a stream counts from the file's own start."""
    duration: float
    start: float = 0.0  # the file's own start on the clock of its timestamps: 0 for most, not for MPEG-TS
    sound_start: float = None  # None: the file has no sound
    picture_start: float = None  # None: the file has no picture; a cover image is none

    @property
    def has_sound(self):
        return self.sound_start is not None

    @property
    def has_picture(self):
        return self.picture_start is not None


def as_input(path):
    """The path as ffmpeg takes it: a colon or a leading dash in a name means nothing."""
    return f"file:{path}"


def run(program, arguments, path):
    """Run ffmpeg or ffprobe on `path` and return what it prints."""
    try:
        result = subprocess.run([program, "-v", "error", *arguments], capture_output=True, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise MediaError(f"{program} isn't installed; install ffmpeg to read sound and video.") from None
    if result.returncode != 0:
        raise _unreadable(path)
    return result.stdout


def _unreadable(path):
    return MediaError(f"{path} can't be read: ffmpeg finds no sound or video in it.")


def probe(path):
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"There is no file {path}.")
    data = json.loads(run("ffprobe", [
        "-show_entries", "format=format_name,start_time,duration:stream=codec_type:stream_disposition=attached_pic:"
                         "stream=start_time",
        "-of", "json", as_input(path)], path))

    container = data.get("format", {})
    streams = data.get("streams", [])
    sound = next((s for s in streams if s.get("codec_type") == "audio"), None)
    picture = next((s for s in streams if s.get("codec_type") == "video"
                    and not s.get("disposition", {}).get("attached_pic")), None)
    # ffmpeg takes a .txt file for a picture of its text
    if container.get("format_name") == "tty" or (sound is None and picture is None):
        raise _unreadable(path)

    if sound is not None:
        _check_clock(path)

    start = _seconds(container.get("start_time")) or 0.0
    duration = _seconds(container.get("duration")) or _last_packet_end(path) - start
    if duration <= 0:
        raise MediaError(f"{path} can't be read: it has no length.")

    def relative(stream):
        if stream is None:
            return None
        begins = _seconds(stream.get("start_time"))
        return 0.0 if begins is None else max(begins - start, 0.0)

    return MediaInfo(duration, start, relative(sound), relative(picture))


def _seconds(text):
    try:
        return float(text)
    except (TypeError, ValueError):  # ffprobe leaves it out, or says N/A
        return None


def _packets(path, *which):
    """(time, length) of each packet that has a time, one by one: a long file has very many. Nothing is decoded."""
    command = ["ffprobe", "-v", "error", *which, "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0",
               as_input(path)]
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, errors="replace") as listing:
        for line in listing.stdout:
            begins, length = (line.strip().split(",") + [""])[:2]
            if _seconds(begins) is not None:
                yield _seconds(begins), _seconds(length) or 0.0
    if listing.returncode != 0:
        raise _unreadable(path)


def _check_clock(path):
    """Refuse sound whose clock jumps, as in recordings joined byte by byte: its times mean nothing."""
    latest = jump = None
    for begins, _ in _packets(path, "-select_streams", "a:0"):
        if latest is None:
            first = latest = begins
        if jump is None and not -STEP_BACK <= begins - latest <= STEP_FORWARD:
            jump = latest - first
        latest = max(latest, begins)
    if jump is not None:
        # counts samples instead of reading the clock: that works in every container
        command = f"ffmpeg -i {shlex.quote(as_input(path))} -af asetpts=N/SR/TB converted.wav"
        raise MediaError(f"{path} can't be used: its clock jumps at {jump:.1f} s of the sound; "
                         f"convert its sound with ffmpeg first: {command}")


def _last_packet_end(path):
    """For a file that doesn't say how long it is, such as a recording made in a browser."""
    return max((begins + length for begins, length in _packets(path)), default=0.0)
