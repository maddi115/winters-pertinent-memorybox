import os
from datetime import datetime
from pathlib import Path

from faster_whisper import WhisperModel

AUDIO_DIR = Path(__file__).parent / "audio"

# model size: "tiny", "base", "small", "medium", "large-v3"
MODEL_SIZE = "small"      # bump to "medium" later if CPU is fast enough
DEVICE = "cpu"            # CPU to avoid CUDA/cuDNN issues
COMPUTE_TYPE = "int8"     # good balance of speed & memory on CPU


def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def find_audio_files(root: Path):
    if not root.exists():
        return []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".ogg", ".wav"}:
            continue
        txt_path = path.with_suffix(".txt")
        if txt_path.exists():
            continue
        yield path, txt_path


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    log(f"audio dir: {AUDIO_DIR}")

    log(f"loading faster-whisper model '{MODEL_SIZE}' on {DEVICE} ({COMPUTE_TYPE}) ...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    log("model loaded.")

    pending = list(find_audio_files(AUDIO_DIR))
    if not pending:
        log("no new audio files to transcribe.")
        return

    log(f"found {len(pending)} file(s) to transcribe.")

    for idx, (audio_path, txt_path) in enumerate(pending, start=1):
        rel = audio_path.relative_to(AUDIO_DIR)
        log(f"[{idx}/{len(pending)}] transcribing {rel} ...")

        try:
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=5,
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as e:
            log(f"ERROR transcribing {rel}: {e}")
            continue

        if not text:
            text = "[empty transcription]"

        try:
            with txt_path.open("w", encoding="utf-8") as f:
                f.write(text + "\n")
            log(f"wrote transcript → {txt_path.relative_to(AUDIO_DIR)}")
        except Exception as e:
            log(f"ERROR writing transcript for {rel}: {e}")

    log("done.")


if __name__ == "__main__":
    main()
