from __future__ import annotations

import argparse
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def ensure_sox_on_path() -> None:
    if shutil.which("sox"):
        return

    candidate = (
        Path.home()
        / "AppData"
        / "Local"
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "ChrisBagwell.SoX_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "sox-14.4.2"
    )
    if (candidate / "sox.exe").exists():
        os.environ["PATH"] = f"{candidate}{os.pathsep}{os.environ.get('PATH', '')}"


def read_text(path: Path, limit_lines: int | None) -> str:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit_lines:
        lines = lines[:limit_lines]
    return "\n".join(lines)


def read_lines(path: Path, limit_lines: int | None) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:limit_lines] if limit_lines else lines


def as_mono_float32(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return wav


def resolve_device_and_dtype(device: str, dtype: str) -> tuple[str, torch.dtype]:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dtype == "auto":
        if device.startswith("cuda"):
            major, _ = torch.cuda.get_device_capability(0)
            if major >= 8 and torch.cuda.is_bf16_supported():
                dtype = "bfloat16"
            elif major >= 7:
                dtype = "float16"
            else:
                dtype = "float32"
        else:
            dtype = "float32"
    return device, {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def start_batch_reporter(
    *,
    label: str,
    generated_lines: int,
    total_lines: int,
    generated_seconds: float,
    interval_seconds: float,
) -> threading.Event:
    stop_event = threading.Event()
    started_at = time.perf_counter()

    def report() -> None:
        while not stop_event.wait(interval_seconds):
            elapsed = time.perf_counter() - started_at
            avg = generated_seconds / generated_lines if generated_lines else None
            eta = avg * (total_lines - generated_lines) if avg else None
            if avg:
                print(
                    f"Still generating {label}; batch elapsed {format_duration(elapsed)}, "
                    f"done {generated_lines}/{total_lines} lines, "
                    f"avg {avg:.1f}s/line, ETA {format_duration(eta)}",
                    flush=True,
                )
            else:
                print(
                    f"Still generating {label}; batch elapsed {format_duration(elapsed)}, "
                    f"done {generated_lines}/{total_lines} lines, ETA unknown until first batch finishes",
                    flush=True,
                )

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    return stop_event


def load_model(model_id: str, device: str, dtype: str):
    ensure_sox_on_path()

    from qwen_tts import Qwen3TTSModel

    resolved_device, torch_dtype = resolve_device_and_dtype(device, dtype)
    print(f"Loading {model_id}")
    print(f"Resolved device_map={resolved_device}, dtype={torch_dtype}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        major, minor = torch.cuda.get_device_capability(0)
        if major < 7 and torch_dtype == torch.float32:
            print(
                "Detected pre-Volta CUDA GPU. Using float32 by default because float16 generation "
                "can be unstable on this device class."
            )

    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map=resolved_device,
        dtype=torch_dtype,
    )
    print(f"Model wrapper device: {model.device}")
    return model


def write_joined_wav(wavs: list[np.ndarray], sample_rate: int, output: Path, silence_seconds: float) -> None:
    silence = np.zeros((int(sample_rate * silence_seconds),), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for wav in wavs:
        pieces.append(as_mono_float32(wav))
        if silence.size:
            pieces.append(silence)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, np.concatenate(pieces), sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate TTS from Markdown with Qwen3-TTS Auto language mode, without English/Korean detection."
    )
    parser.add_argument("input", nargs="?", default=Path("test.md"), type=Path)
    parser.add_argument("-o", "--output", default=Path("test_qwen3_tts_auto.wav"), type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    parser.add_argument("--speaker", default="Aiden")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--limit-lines", type=int, default=None)
    parser.add_argument("--split-lines", action="store_true", help="Generate each non-empty line separately, still with language=Auto.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--silence", type=float, default=0.2)
    parser.add_argument("--progress-interval", type=float, default=15.0, help="Seconds between progress messages during a long generation.")
    args = parser.parse_args()

    model = load_model(args.model, args.device, args.dtype)

    if args.split_lines:
        lines = read_lines(args.input, args.limit_lines)
        wavs: list[np.ndarray] = []
        sample_rate: int | None = None
        total_batches = (len(lines) + args.batch_size - 1) // args.batch_size
        generated_lines = 0
        generated_seconds = 0.0
        print(f"Input lines: {len(lines)}, to generate: {len(lines)}, batch size: {args.batch_size}")
        for batch_number, start in enumerate(range(0, len(lines), args.batch_size), 1):
            batch = lines[start : start + args.batch_size]
            line_start = start + 1
            line_end = start + len(batch)
            avg = generated_seconds / generated_lines if generated_lines else None
            eta = avg * (len(lines) - generated_lines) if avg else None
            label = f"batch {batch_number}/{total_batches} (lines {line_start}-{line_end})"
            print(
                f"Starting {label}: {len(batch)} line(s), "
                f"done {generated_lines}/{len(lines)}, ETA {format_duration(eta)}",
                flush=True,
            )
            batch_started_at = time.perf_counter()
            stop_reporter = start_batch_reporter(
                label=label,
                generated_lines=generated_lines,
                total_lines=len(lines),
                generated_seconds=generated_seconds,
                interval_seconds=args.progress_interval,
            )
            batch_wavs, sr = model.generate_custom_voice(
                text=batch,
                speaker=[args.speaker] * len(batch),
                language=None,
            )
            stop_reporter.set()
            batch_seconds = time.perf_counter() - batch_started_at
            sample_rate = sr if sample_rate is None else sample_rate
            wavs.extend(batch_wavs)
            generated_lines += len(batch)
            generated_seconds += batch_seconds
            avg = generated_seconds / generated_lines
            eta = avg * (len(lines) - generated_lines)
            print(
                f"Finished {label}: {format_duration(batch_seconds)} for {len(batch)} line(s), "
                f"done {generated_lines}/{len(lines)}, avg {avg:.1f}s/line, ETA {format_duration(eta)}",
                flush=True,
            )
        if sample_rate is None:
            raise ValueError(f"No non-empty lines found in {args.input}")
        write_joined_wav(wavs, sample_rate, args.output, args.silence)
    else:
        text = read_text(args.input, args.limit_lines)
        if not text:
            raise ValueError(f"No non-empty text found in {args.input}")
        print("Generating one whole-document request. Fine-grained ETA is unavailable in this mode.", flush=True)
        started_at = time.perf_counter()
        stop_reporter = start_batch_reporter(
            label="whole-document request",
            generated_lines=0,
            total_lines=1,
            generated_seconds=0,
            interval_seconds=args.progress_interval,
        )
        wavs, sample_rate = model.generate_custom_voice(
            text=text,
            speaker=args.speaker,
            language=None,
        )
        stop_reporter.set()
        print(f"Finished whole-document request in {format_duration(time.perf_counter() - started_at)}", flush=True)
        write_joined_wav(wavs, sample_rate, args.output, 0)


if __name__ == "__main__":
    main()
