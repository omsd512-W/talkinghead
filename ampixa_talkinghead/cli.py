"""Render a photo and speech clip with the installed package."""
import argparse
import logging
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from tempfile import mkdtemp

from . import __version__


@contextmanager
def _render_directory(parent):
    path = Path(mkdtemp(dir=parent))
    completed = False
    try:
        yield path
        completed = True
    finally:
        # On Windows an exiting ffmpeg process can briefly retain the intermediate MP4.
        # Keep the render exception visible if cleanup also fails.
        for attempt in range(21):
            try:
                shutil.rmtree(path)
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) == 32 and attempt < 20:
                    time.sleep(0.1)
                    continue
                if completed:
                    raise
                logging.getLogger(__name__).warning("Could not remove %s: %s", path, exc)
                break


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="talkinghead")
    parser.add_argument("photo", type=Path, nargs="?", help="front-facing photo with a closed mouth")
    parser.add_argument("audio", type=Path, nargs="?", help="speech recording")
    parser.add_argument("--example", action="store_true", help="use the bundled portrait and English speech")
    parser.add_argument("-o", "--output", type=Path, default=Path("out.mp4"), help="output MP4 (default: out.mp4)")
    parser.add_argument("--stream", action="store_true",
                        help="render through the live pipeline, pushing the audio at real-time pace, and report how "
                             "far the video is behind the audio")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    if args.example and (args.photo or args.audio):
        parser.error("--example supplies both inputs; omit the photo and audio paths")
    if not args.example and (args.photo is None or args.audio is None):
        parser.error("provide a photo and a speech recording, or use --example")
    if args.output.suffix.lower() != ".mp4":
        parser.error("use an .mp4 output filename")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        with ExitStack() as stack:
            if args.example:
                assets = files("ampixa_talkinghead.web").joinpath("examples")
                photo, audio = (stack.enter_context(as_file(assets.joinpath(name)))
                                for name in ("face15.jpg", "english_female_2.wav"))
            else:
                photo, audio = args.photo, args.audio
            for path in (photo, audio):
                if not path.is_file():
                    parser.error(f"input file does not exist: {path}")
                if path.resolve() == args.output.resolve():
                    parser.error("output must be a different file from either input")

            from . import Avatar

            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = stack.enter_context(_render_directory(args.output.parent))
            print(f"Rendering {photo.name} with {audio.name}...", file=sys.stderr, flush=True)
            avatar = Avatar(photo)
            if args.stream:
                from .live import speak_live

                stats = speak_live(avatar, audio, temp / "render.mp4")
                (temp / "render.mp4").replace(args.output)
                print(f"{args.output} ({stats['frames']} frames, {avatar.backend}, streamed: video "
                      f"{stats['latency_ms_median']} ms behind the audio, p95 {stats['latency_ms_p95']} ms)")
                return 0
            video = avatar.speak(audio, temp / "render.mp4")
            video.replace(args.output)
            stats = avatar.last_stats
            print(f"{args.output} ({stats['frames']} frames, {stats['backend']}, "
                  f"{stats['ms_per_frame']} ms/frame)")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"talkinghead: {exc}\n")
    return 0
