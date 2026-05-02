from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
LATIN_RE = re.compile(r"[A-Za-z]")


def ensure_sox_on_path() -> None:
    if shutil.which("sox"):
        return

    candidates = [
        Path.home()
        / "AppData"
        / "Local"
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "ChrisBagwell.SoX_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "sox-14.4.2",
    ]
    for candidate in candidates:
        if (candidate / "sox.exe").exists():
            os.environ["PATH"] = f"{candidate}{os.pathsep}{os.environ.get('PATH', '')}"
            return


def dominant_language(text: str) -> str:
    hangul = len(HANGUL_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    return "Korean" if hangul > latin else "English"


def read_lines(path: Path, limit: int | None = None) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[:limit] if limit else lines


def make_silence(seconds: float, sample_rate: int) -> Any:
    import numpy as np

    if seconds <= 0:
        return np.zeros((0,), dtype=np.float32)
    return np.zeros((int(seconds * sample_rate),), dtype=np.float32)


def as_mono_float32(wav: Any) -> Any:
    import numpy as np

    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    return wav


def read_audio_with_tempo(path: Path, tempo: float, work_dir: Path) -> tuple[Any, int]:
    import soundfile as sf

    if abs(tempo - 1.0) < 0.001:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        return as_mono_float32(wav), sr

    sox = shutil.which("sox")
    if not sox:
        raise RuntimeError("SoX is required for --korean-tempo/--english-tempo values other than 1.0.")

    tempo_path = work_dir / f"{path.stem}_tempo_{tempo:.2f}.wav"
    if not tempo_path.exists():
        subprocess.run(
            [sox, str(path), str(tempo_path), "tempo", f"{tempo:.3f}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    wav, sr = sf.read(tempo_path, dtype="float32", always_2d=False)
    return as_mono_float32(wav), sr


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
    batch_number: int,
    total_batches: int,
    line_start: int,
    line_end: int,
    generated_lines: int,
    total_missing: int,
    generated_seconds: float,
    interval_seconds: float,
) -> threading.Event:
    stop_event = threading.Event()
    started_at = time.perf_counter()

    def report() -> None:
        while not stop_event.wait(interval_seconds):
            elapsed = time.perf_counter() - started_at
            avg = generated_seconds / generated_lines if generated_lines else None
            eta = avg * (total_missing - generated_lines) if avg else None
            print(
                "Still generating "
                f"batch {batch_number}/{total_batches} "
                f"(lines {line_start}-{line_end}); "
                f"batch elapsed {format_duration(elapsed)}, "
                f"done {generated_lines}/{total_missing} lines, "
                f"avg {avg:.1f}s/line, ETA {format_duration(eta)}"
                if avg
                else
                "Still generating "
                f"batch {batch_number}/{total_batches} "
                f"(lines {line_start}-{line_end}); "
                f"batch elapsed {format_duration(elapsed)}, "
                f"done {generated_lines}/{total_missing} lines, ETA unknown until first batch finishes",
                flush=True,
            )

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    return stop_event


def load_model(model_id: str, device: str, dtype: str, attn_implementation: str | None):
    ensure_sox_on_path()

    import torch
    from qwen_tts import Qwen3TTSModel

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

    torch_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype]

    kwargs = {
        "device_map": device,
        "dtype": torch_dtype,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    print(f"Loading {model_id}")
    print(f"Resolved device_map={device}, dtype={dtype}, cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        major, minor = torch.cuda.get_device_capability(0)
        if major < 7 and dtype == "float32":
            print(
                "Detected pre-Volta CUDA GPU. Using float32 by default because float16 generation "
                "can be unstable on this device class."
            )

    model = Qwen3TTSModel.from_pretrained(model_id, **kwargs)
    print(f"Model wrapper device: {model.device}")
    return model


def synthesize(
    input_path: Path,
    output_path: Path,
    chunks_dir: Path,
    model_id: str,
    speaker: str,
    device: str,
    dtype: str,
    attn_implementation: str | None,
    batch_size: int,
    silence_seconds: float,
    instruct: str,
    english_instruct: str | None,
    korean_instruct: str | None,
    english_tempo: float,
    korean_tempo: float,
    overwrite_chunks: bool,
    limit: int | None,
    progress_interval: float,
) -> None:
    import numpy as np
    import soundfile as sf
    from tqdm import tqdm

    lines = read_lines(input_path, limit=limit)
    if not lines:
        raise ValueError(f"No non-empty lines found in {input_path}")

    chunks_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_id, device, dtype, attn_implementation)

    chunk_paths: list[Path] = []
    sample_rate: int | None = None
    planned_batches: list[tuple[int, list[str], list[Path], list[int]]] = []

    for start in range(0, len(lines), batch_size):
        batch = lines[start : start + batch_size]
        paths = [chunks_dir / f"{idx:04d}_{dominant_language(text).lower()}.wav" for idx, text in enumerate(batch, start)]
        chunk_paths.extend(paths)
        missing = [i for i, path in enumerate(paths) if overwrite_chunks or not path.exists()]
        planned_batches.append((start, batch, paths, missing))

    total_missing = sum(len(missing) for _, _, _, missing in planned_batches)
    total_existing = len(lines) - total_missing
    print(
        f"Input lines: {len(lines)}, existing chunks: {total_existing}, "
        f"to generate: {total_missing}, batch size: {batch_size}"
    )

    generated_lines = 0
    generated_seconds = 0.0
    total_batches = len(planned_batches)

    for batch_number, (start, batch, paths, missing) in enumerate(
        tqdm(planned_batches, desc="Generating TTS"),
        1,
    ):
        if not missing:
            continue

        texts = [batch[i] for i in missing]
        languages = [dominant_language(text) for text in texts]
        speakers = [speaker] * len(texts)
        instructs = [
            korean_instruct if language == "Korean" and korean_instruct else
            english_instruct if language == "English" and english_instruct else
            instruct
            for language in languages
        ]

        line_numbers = [start + i + 1 for i in missing]
        batch_started_at = time.perf_counter()
        avg = generated_seconds / generated_lines if generated_lines else None
        eta = avg * (total_missing - generated_lines) if avg else None
        print(
            f"Starting batch {batch_number}/{total_batches}: "
            f"{len(texts)} line(s), source lines {line_numbers[0]}-{line_numbers[-1]}, "
            f"done {generated_lines}/{total_missing}, ETA {format_duration(eta)}",
            flush=True,
        )
        stop_reporter = start_batch_reporter(
            batch_number=batch_number,
            total_batches=total_batches,
            line_start=line_numbers[0],
            line_end=line_numbers[-1],
            generated_lines=generated_lines,
            total_missing=total_missing,
            generated_seconds=generated_seconds,
            interval_seconds=progress_interval,
        )
        wavs, sr = model.generate_custom_voice(
            text=texts,
            language=languages,
            speaker=speakers,
            instruct=instructs,
        )
        stop_reporter.set()
        batch_seconds = time.perf_counter() - batch_started_at
        sample_rate = sr if sample_rate is None else sample_rate
        if sr != sample_rate:
            raise ValueError(f"Unexpected sample-rate change: {sample_rate} -> {sr}")

        for local_i, wav in enumerate(wavs):
            sf.write(paths[missing[local_i]], as_mono_float32(wav), sr)
        generated_lines += len(texts)
        generated_seconds += batch_seconds
        avg = generated_seconds / generated_lines if generated_lines else 0
        eta = avg * (total_missing - generated_lines)
        print(
            f"Finished batch {batch_number}/{total_batches}: "
            f"{format_duration(batch_seconds)} for {len(texts)} line(s), "
            f"done {generated_lines}/{total_missing}, "
            f"avg {avg:.1f}s/line, ETA {format_duration(eta)}",
            flush=True,
        )

    pieces: list[np.ndarray] = []
    silence: np.ndarray | None = None

    tempo_dir = chunks_dir / "_tempo"
    tempo_dir.mkdir(parents=True, exist_ok=True)

    for path in tqdm(chunk_paths, desc="Concatenating"):
        tempo = korean_tempo if "_korean" in path.stem else english_tempo
        wav, sr = read_audio_with_tempo(path, tempo, tempo_dir)
        if sample_rate is None:
            sample_rate = sr
        if sr != sample_rate:
            raise ValueError(f"{path} has sample rate {sr}, expected {sample_rate}")
        if silence is None:
            silence = make_silence(silence_seconds, sample_rate)
        pieces.append(as_mono_float32(wav))
        if silence.size:
            pieces.append(silence)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, np.concatenate(pieces), sample_rate)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a single WAV from a Markdown file with Qwen3-TTS, choosing English or Korean per line."
    )
    parser.add_argument("input", nargs="?", default="test.md", type=Path)
    parser.add_argument("-o", "--output", default=Path("test_qwen3_tts.wav"), type=Path)
    parser.add_argument("--chunks-dir", default=Path(".tts_chunks"), type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    parser.add_argument("--speaker", default="Ryan", help="Male preset voice. Other male options include Ryan.")
    parser.add_argument("--device", default="auto", help='Defaults to CUDA if available, otherwise CPU. CPU will be slow.')
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--attn-implementation", default=None, help='Optional, for example "flash_attention_2".')
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--silence", type=float, default=0.2, help="Silence between lines, in seconds.")
    parser.add_argument("--instruct", default="Speak clearly in a calm, natural male narrator voice.")
    parser.add_argument("--english-instruct", default=None)
    parser.add_argument(
        "--korean-instruct",
        default="Speak Korean clearly in a calm male narrator voice at a brisk natural pace.",
    )
    parser.add_argument("--english-tempo", type=float, default=1.2, help="Post-process English line speed.")
    parser.add_argument("--korean-tempo", type=float, default=1.2, help="Post-process Korean line speed. 1.2 is 20%% faster.")
    parser.add_argument("--overwrite-chunks", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Only synthesize the first N non-empty lines.")
    parser.add_argument("--dry-run", action="store_true", help="Show per-line language detection without TTS.")
    parser.add_argument("--progress-interval", type=float, default=15.0, help="Seconds between progress messages during a long batch.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        lines = read_lines(args.input, limit=args.limit)
        counts = {"English": 0, "Korean": 0}
        for text in lines:
            counts[dominant_language(text)] += 1
        print(f"Input: {args.input}")
        print(f"Non-empty lines: {len(lines)}")
        print(f"English: {counts['English']}, Korean: {counts['Korean']}")
        for idx, text in enumerate(lines[:20], 1):
            print(f"{idx:04d} {dominant_language(text):7s} {text}")
        return

    synthesize(
        input_path=args.input,
        output_path=args.output,
        chunks_dir=args.chunks_dir,
        model_id=args.model,
        speaker=args.speaker,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        batch_size=args.batch_size,
        silence_seconds=args.silence,
        instruct=args.instruct,
        english_instruct=args.english_instruct,
        korean_instruct=args.korean_instruct,
        english_tempo=args.english_tempo,
        korean_tempo=args.korean_tempo,
        overwrite_chunks=args.overwrite_chunks,
        limit=args.limit,
        progress_interval=args.progress_interval,
    )


if __name__ == "__main__":
    main()
