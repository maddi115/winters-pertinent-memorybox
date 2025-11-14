import curses
import time
import threading
from datetime import datetime
from pathlib import Path
import subprocess
import os
from collections import deque
import re
import gc
import json
import wave
import numpy as np
import soundfile as sf
import noisereduce as nr
from vosk import Model, KaldiRecognizer

from faster_whisper import WhisperModel

AUDIO_DIR = Path(__file__).parent / "audio"

MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

MAX_SEGMENTS = 300
MIN_WORDS = 1
VISIBLE_ROWS = 13

# Initialize Vosk model (lightweight, real-time)
VOSK_MODEL = Model("vosk-model")

WORD_CORRECTIONS = {
    "pinter": "Winter", "hunter": "Winter", "winner": "Winter",
    "winter": "Winter", "vinter": "Winter", "wenter": "Winter",
    "wynter": "Winter", "wintur": "Winter", "pitcher": "Winter",
    "enter": "Winter", "inter": "Winter",
}

PHRASE_PATTERNS = [
    (re.compile(r"\bwhat year\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\bwhen tear\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\buncertain\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\bhunter\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\bpinter\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\bpitcher\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\benter\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\binter\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\bwinner\b", re.IGNORECASE), "Winter"),
    (re.compile(r"\b(smoky|care|sure)\s+(did you)", re.IGNORECASE), r"Winter \2"),
]


def vosk_detect_winter(audio_path):
    """PARALLEL: Vosk real-time detection - runs while Whisper transcribes"""
    try:
        # Convert to WAV for Vosk
        temp_wav = f"/tmp/vosk_{os.getpid()}.wav"
        subprocess.run(
            ["ffmpeg", "-i", str(audio_path), "-ar", "16000", "-ac", "1", 
             "-f", "wav", "-y", temp_wav],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2
        )
        
        wf = wave.open(temp_wav, "rb")
        rec = KaldiRecognizer(VOSK_MODEL, wf.getframerate())
        rec.SetWords(True)
        
        winter_detected = False
        detection_time = 0.0
        
        start = time.time()
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                text = result.get("text", "").lower()
                if "winter" in text or "winner" in text or "enter" in text:
                    winter_detected = True
                    detection_time = time.time() - start
                    break
        
        # Check final result
        if not winter_detected:
            result = json.loads(rec.FinalResult())
            text = result.get("text", "").lower()
            if "winter" in text or "winner" in text or "enter" in text:
                winter_detected = True
                detection_time = time.time() - start
        
        wf.close()
        try:
            os.unlink(temp_wav)
        except:
            pass
        
        return winter_detected, detection_time
        
    except Exception as e:
        return False, 0.0


def preprocess_audio(input_path):
    """Clean up C920 webcam mic audio"""
    try:
        cleaned_path = f"/tmp/cleaned_{os.getpid()}.wav"
        
        temp_wav = f"/tmp/raw_{os.getpid()}.wav"
        subprocess.run(
            ["ffmpeg", "-i", str(input_path), "-ar", "16000", "-ac", "1", 
             "-f", "wav", "-y", temp_wav],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3
        )
        
        audio, sr = sf.read(temp_wav)
        audio = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
        
        audio_clean = nr.reduce_noise(
            y=audio, 
            sr=sr,
            prop_decrease=0.8,
            stationary=True,
        )
        
        sf.write(cleaned_path, audio_clean, sr)
        
        try:
            os.unlink(temp_wav)
        except:
            pass
        
        return cleaned_path
        
    except Exception as e:
        return str(input_path)


def apply_corrections(text: str) -> str:
    for pattern, replacement in PHRASE_PATTERNS:
        text = pattern.sub(replacement, text)
    
    words = text.split()
    for i, word in enumerate(words):
        clean = word.strip('.,!?;:').lower()
        if clean in WORD_CORRECTIONS:
            prefix = word[:len(word) - len(word.lstrip('.,!?;:'))]
            suffix = word[len(word.rstrip('.,!?;:')):]
            words[i] = prefix + "Winter" + suffix
    
    return " ".join(words)


def calculate_confidence(segment) -> float:
    try:
        return max(0.0, min(1.0, (1.0 + segment.avg_logprob * 0.5) * (1.0 - segment.no_speech_prob * 0.8)))
    except:
        return 0.5


def nice_preview(text: str, max_words: int = 13) -> str:
    words = text.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def play_segment(seg_path, seg_id, playing_state, lock):
    def play_and_cleanup():
        tmp_wav = f"/tmp/voice_{seg_id}.wav"
        
        with lock:
            if playing_state["process"]:
                try:
                    playing_state["process"].kill()
                    playing_state["process"].wait(timeout=0.1)
                except:
                    pass
            playing_state["is_playing"] = True
            playing_state["playing_id"] = seg_id

        try:
            subprocess.run(
                ["ffmpeg", "-i", str(seg_path), "-ar", "48000", "-ac", "2", 
                 "-f", "wav", "-y", tmp_wav],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3,
            )
            
            proc = subprocess.Popen(["paplay", tmp_wav],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            with lock:
                playing_state["process"] = proc
            proc.wait()
            
        except:
            pass
        finally:
            with lock:
                if playing_state["playing_id"] == seg_id:
                    playing_state["is_playing"] = False
                    playing_state["playing_id"] = None
                    playing_state["process"] = None
            try:
                os.unlink(tmp_wav)
            except:
                pass

    threading.Thread(target=play_and_cleanup, daemon=True).start()


def watcher_thread(model, segments, lock, stop_event):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    processed = set()
    size_cache = {}
    start_time = time.time()
    gc_counter = 0

    while not stop_event.is_set():
        try:
            now = time.time()
            files = [(p, p.stat().st_mtime) for p in AUDIO_DIR.glob("*.ogg") 
                     if p not in processed and p.stat().st_mtime >= start_time]
            
            if not files:
                time.sleep(0.1)
                continue
                
            files.sort(key=lambda x: x[1])

            for path, mtime in files:
                if stop_event.is_set():
                    break
                
                if now - mtime < 1.0:
                    continue
                
                try:
                    curr_size = path.stat().st_size
                    if curr_size == 0:
                        continue
                except:
                    continue
                
                if path not in size_cache:
                    size_cache[path] = curr_size
                    continue
                if size_cache[path] != curr_size:
                    size_cache[path] = curr_size
                    continue

                # PARALLEL PROCESSING: Run Vosk and preprocessing simultaneously
                vosk_result = {"detected": False, "time": 0.0}
                
                def run_vosk():
                    detected, det_time = vosk_detect_winter(path)
                    vosk_result["detected"] = detected
                    vosk_result["time"] = det_time
                
                vosk_thread = threading.Thread(target=run_vosk, daemon=True)
                vosk_thread.start()
                
                # While Vosk runs, preprocess audio
                cleaned_audio = preprocess_audio(path)
                
                # Wait for Vosk to finish (should be fast)
                vosk_thread.join(timeout=0.5)
                
                transcribe_start = time.time()
                
                try:
                    segments_iter, _ = model.transcribe(
                        cleaned_audio,
                        beam_size=8,
                        best_of=8,
                        patience=1.5,
                        temperature=[0.0, 0.2, 0.4],
                        vad_filter=True,
                        vad_parameters=dict(
                            min_silence_duration_ms=300,
                            speech_pad_ms=500,
                            threshold=0.3,
                        ),
                        language="en",
                        initial_prompt="Winter is an important marker word. This is clear, natural speech. Winter. ",
                        condition_on_previous_text=True,
                        compression_ratio_threshold=2.4,
                        log_prob_threshold=-1.0,
                        no_speech_threshold=0.6,
                    )
                    seg_list = list(segments_iter)
                    
                    transcribe_time = time.time() - transcribe_start
                    
                    try:
                        os.unlink(cleaned_audio)
                    except:
                        pass
                    
                    if not seg_list:
                        processed.add(path)
                        size_cache.pop(path, None)
                        continue
                        
                except Exception as e:
                    try:
                        os.unlink(cleaned_audio)
                    except:
                        pass
                    
                    if "End of file" not in str(e):
                        processed.add(path)
                        size_cache.pop(path, None)
                    continue

                processed.add(path)
                size_cache.pop(path, None)

                confidences = [calculate_confidence(s) for s in seg_list]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
                full_text = " ".join(s.text.strip() for s in seg_list).strip()
                full_text = apply_corrections(full_text)
                
                # Boost confidence if both systems detected Winter
                vosk_detected = vosk_result["detected"]
                if vosk_detected and "Winter" in full_text:
                    avg_confidence = min(1.0, avg_confidence + 0.25)  # BOTH detected!
                elif vosk_detected and "Winter" not in full_text:
                    full_text = "Winter. " + full_text  # Vosk caught it, add it
                    avg_confidence = min(1.0, avg_confidence + 0.2)
                elif "Winter" in full_text:
                    avg_confidence = min(1.0, avg_confidence + 0.15)
                
                if full_text and len(full_text.split()) >= MIN_WORDS:
                    try:
                        dt = datetime.strptime(path.stem, "%Y-%m-%d_%H-%M-%S")
                        disp_time = dt.strftime("%I:%M:%S%p")
                    except:
                        disp_time = path.stem

                    with lock:
                        new_id = segments[-1]["id"] + 1 if segments else 1
                        segments.append({
                            "id": new_id,
                            "path": path,
                            "display_time": disp_time,
                            "text": full_text,
                            "confidence": avg_confidence,
                            "transcribe_time": f"{transcribe_time:.1f}s",
                            "vosk_detected": vosk_detected,
                            "vosk_time": f"{vosk_result['time']:.2f}s",
                        })

                gc_counter += 1
                if gc_counter >= 10:
                    gc.collect()
                    gc_counter = 0
                    if len(processed) > 1000:
                        processed = set(list(processed)[-500:])

        except:
            pass

        time.sleep(0.1)


def run_ui(stdscr, model):
    curses.curs_set(0)
    curses.noecho()
    curses.cbreak()
    stdscr.nodelay(True)
    stdscr.keypad(True)
    stdscr.timeout(20)
    
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)  # Both detected
        curses.init_pair(3, curses.COLOR_YELLOW, -1)  # Vosk only

    lock = threading.Lock()
    segments = deque(maxlen=MAX_SEGMENTS)
    playing_state = {"is_playing": False, "playing_id": None, "process": None}
    stop_event = threading.Event()

    worker = threading.Thread(target=watcher_thread, args=(model, segments, lock, stop_event), daemon=True)
    worker.start()

    selected_idx = -1
    last_total = 0
    last_render = 0

    title_base = f" Live Voice Monitor (Vosk + Whisper PARALLEL) "
    title_playing = f" Live Voice Monitor (Vosk + Whisper PARALLEL) - PLAYING "

    try:
        while True:
            now = time.time()
            
            if now - last_render < 0.02:
                time.sleep(0.005)
                continue
            last_render = now

            h, w = stdscr.getmaxyx()

            with lock:
                total = len(segments)
                is_playing = playing_state["is_playing"]
                playing_id = playing_state["playing_id"]
                
                if total > 0:
                    view_start = max(0, min(
                        (selected_idx if selected_idx >= 0 else total - 1) - VISIBLE_ROWS // 2,
                        total - VISIBLE_ROWS
                    )) if total > VISIBLE_ROWS else 0
                    view_end = min(total, view_start + VISIBLE_ROWS)
                    visible_segs = [segments[i] for i in range(view_start, view_end)]
                else:
                    view_start = view_end = 0
                    visible_segs = []
            
            if total != last_total:
                if selected_idx == last_total - 1 or selected_idx < 0:
                    selected_idx = total - 1
                last_total = total
            
            selected_idx = max(0, min(selected_idx, total - 1)) if total > 0 else -1
            
            stdscr.erase()

            stdscr.addnstr(0, 0, (title_playing if is_playing else title_base).ljust(w), w)
            stdscr.addnstr(1, 0, f"Watching: {AUDIO_DIR}"[:w], w)
            stdscr.addnstr(2, 0, "↑/↓ select | PgUp/PgDn jump | Enter play | q quit | ⚡=Vosk"[:w], w)
            stdscr.addnstr(3, 0, "-" * (w - 1), w)

            list_start = 4
            for row, seg in enumerate(visible_segs):
                idx = view_start + row
                y = list_start + row
                if y >= h - 2:
                    break
                
                conf = seg.get("confidence", 0.5)
                conf_icon = "✓" if conf > 0.8 else ("~" if conf > 0.6 else "?")
                cursor = ">" if idx == selected_idx else " "
                play_ind = " [PLAYING]" if (is_playing and seg["id"] == playing_id) else ""
                trans_time = seg.get("transcribe_time", "")
                vosk_detected = seg.get("vosk_detected", False)
                vosk_icon = "⚡" if vosk_detected else " "
                
                preview = nice_preview(seg["text"], max_words=10)
                line = f'{cursor}{conf_icon}{vosk_icon} {seg["display_time"]} [{trans_time}] "{preview}"{play_ind}'
                
                if "Winter" in line and curses.has_colors():
                    parts = line.split("Winter")
                    x_pos = 0
                    try:
                        for i, part in enumerate(parts):
                            if x_pos < w - 1 and part:
                                stdscr.addnstr(y, x_pos, part[:w-1-x_pos], w-1-x_pos)
                                x_pos += len(part)
                            if i < len(parts) - 1 and x_pos < w - 1:
                                # Green if both detected, Cyan if Whisper only
                                color = curses.color_pair(2) if vosk_detected else curses.color_pair(1)
                                stdscr.addnstr(y, x_pos, "Winter"[:w-1-x_pos], w-1-x_pos,
                                             color | curses.A_BOLD)
                                x_pos += 6
                    except:
                        stdscr.addnstr(y, 0, line[:w-1], w-1)
                else:
                    stdscr.addnstr(y, 0, line[:w-1], w-1)
            
            if total == 0:
                stdscr.addnstr(list_start, 0, "(waiting for voice segments...)", w-1)

            status = f"Now: {datetime.now().strftime('%I:%M:%S%p')} | {total}/{MAX_SEGMENTS} | PARALLEL MODE"
            stdscr.addnstr(h - 2, 0, status[:w-1], w-1)

            stdscr.refresh()

            key = stdscr.getch()
            if key == curses.KEY_UP and total > 0:
                selected_idx = max(0, selected_idx - 1)
            elif key == curses.KEY_DOWN and total > 0:
                selected_idx = min(total - 1, selected_idx + 1)
            elif key == curses.KEY_PPAGE and total > 0:
                selected_idx = max(0, selected_idx - VISIBLE_ROWS)
            elif key == curses.KEY_NPAGE and total > 0:
                selected_idx = min(total - 1, selected_idx + VISIBLE_ROWS)
            elif key in (curses.KEY_ENTER, 10, 13) and total > 0 and 0 <= selected_idx < total:
                with lock:
                    play_segment(segments[selected_idx]["path"], segments[selected_idx]["id"], 
                               playing_state, lock)
            elif key in (ord("q"), ord("Q")):
                break

    finally:
        with lock:
            if playing_state["process"]:
                try:
                    playing_state["process"].kill()
                except:
                    pass
        stop_event.set()
        worker.join(timeout=0.5)


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Loading PARALLEL HYBRID...")
    print("  - Vosk (real-time detection)")
    print("  - Whisper medium (accurate transcription)")
    print("  - Audio preprocessing (C920 optimized)")
    print("  - Running in PARALLEL for speed!\n")
    
    model = WhisperModel(
        MODEL_SIZE, 
        device=DEVICE, 
        compute_type=COMPUTE_TYPE,
        num_workers=1,
    )
    
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Ready! PARALLEL MODE\n")
    print("⚡ = Vosk detected Winter (instant)")
    print("Green = Both Vosk + Whisper agree (HIGHEST confidence)")
    print("Cyan = Whisper only\n")
    curses.wrapper(lambda stdscr: run_ui(stdscr, model))


if __name__ == "__main__":
    main()
