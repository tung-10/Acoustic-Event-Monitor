"""Live microphone DSP viewer. Access loopback through SSH port forwarding."""
import argparse
import time

from audio_node.audio.i2s_streamer import I2SAudioStreamer
from audio_node.dsp.logmel import LogMelFrontend
from audio_node.live_view import live_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device-index", type=int)
    args = parser.parse_args()
    frontend = LogMelFrontend()
    with live_view(args.port) as view:
        with I2SAudioStreamer(device_index=args.device_index) as stream:
            print(f"{stream.backend_name} | Ctrl+C to stop", flush=True)
            while True:
                started = time.monotonic()
                view.extract(stream, frontend)
                stream.wait_for_next_window(started)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")

