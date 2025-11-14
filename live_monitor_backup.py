import curses
import time
import threading
from datetime import datetime
from pathlib import Path
import subprocess
import tempfile
import os
from collections import deque
import re

from faster_whisper import WhisperModel

AUDIO_DIR = Path(__file__).parent / "audio"

MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

MAX_SEGMENTS = 500
MIN_WORDS = 1
VISIBLE_ROWS = 13

WORD_CORRECTIONS = {
    "pinter": "Winter",
    "hunter": "Winter", 
    "winner": "Winter",
    "winter": "Winter",
    "vinter": "Winter",
    "wenter": "Winter",
    "wynter": "Winter",
    "wintur": "Winter",
    "pitcher": "Winter",
    "enter": "Winter",
}

PHRASE_CORRECTIONS = [
    (r"\bwhat year\b", "Winter"),
    (r"\bwhen tear\b", "Winter"),
    (r"\buncertain\b", "Winter"),
    (r"\bhunter\b", "Winter"),
    (r"\bpinter\b", "Winter"),
    (r"\bpitcher\b", "Winter"),
    (r"\benter\b", "Winter"),
]


def apply_corrections(text: str) -> str:
    corrected = text
    for pattern, replacement in PHRASE_CORRECTIONS:
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)
    
    words = corrected.split()
    final_words = []
    for word in words:
        clean = word.strip('.,!?;:').lower()
        if clean in WORD_CORRECTIONS:
            prefix = word[:len(word) - len(word.lstrip('.,!?;:'))]
            suffix = word[len(word.rstrip('.,!?;:')):]
            final_words.append(prefix + WORD_CORRECTIONS[clean] + suffix)
        else:
            final_words.append(word)
    
    return " ".join(final_words)


def calculate_confidence(segment) -> float:
    try:
        avg_logprob = segment.avg_logprob
        no_speech_prob = segment.no_speech_prob
        confidence = (1.0 + avg_logprob * 0.5) * (1.0 - no_speech_prob * 0.8)
        return max(0.0, min(1.0, confidence))
    except:
        return 0.5


def nice_preview(text: str, max_words: int = 13) -> str:
    words = text.split()
    if not words:
        return ""
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + " ..."


def play_segment(seg_path, seg_id, playing_state, lock):
    def play_and_cleanup():
        tmp_wav = f"/tmp/voice_{seg_id}_{os.getpid()}.wav"
        
        with lock:
            if playing_state["process"] is not None:
                try:
                    playing_state["process"].kill()
                    playing_state["process"].wait(timeout=0.2)
                except:
                    pass
            playing_state["is_playing"] = True
            playing_state["playing_id"] = seg_id

        try:
            # FIXED: Better conversion for smooth playback
            subprocess.run(
                ["ffmpeg", "-i", str(seg_path), 
                 "-ar", "48000",  # Upsample to 48kHz
                 "-ac", "2",       # Convert to stereo
                 "-f", "wav", 
                 "-y", tmp_wav],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            
            proc = subprocess.Popen(
                ["paplay", tmp_wav],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            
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
                time.sleep(0.05)
                os.unlink(tmp_wav)
            except:
                pass

    threading.Thread(target=play_and_cleanup, daemon=True).start()


def watcher_thread(model, segments, lock, stop_event):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    processed = set()
    size_cache = {}
    start_time = time.time()

    while not stop_event.is_set():
        try:
            now = time.time()
            files = []
            
            for p in AUDIO_DIR.glob("*.ogg"):
                try:
                    mtime = p.stat().st_mtime
                    if mtime >= start_time and p not in processed:
                        files.append((p, mtime))
                except:
                    pass
            
            if not files:
                time.sleep(0.1)
                continue
                
            files.sort(key=lambda x: x[1])

            for path, mtime in files:
                if stop_event.is_set():
                    break
                
                if now - mtime < 0.5:
                    continue
                
                try:
                    curr_size = path.stat().st_size
                    if curr_size == 0:
                        continue
                except:
                    continue
                
                last_size = size_cache.get(path)
                if last_size is None:
                    size_cache[path] = curr_size
                    continue
                if curr_size != last_size:
                    size_cache[path] = curr_size
                    continue

                try:
                    segments_iter, info = model.transcribe(
                        str(path),
                        beam_size=5,
                        best_of=5,
                        temperature=0.0,
                        vad_filter=True,
                        vad_parameters=dict(
                            min_silence_duration_ms=200,
                            speech_pad_ms=400,
                            threshold=0.3,
                        ),
                        word_timestamps=False,
                        language="en",
                        condition_on_previous_text=True,
                        initial_prompt="Winter is an important marker word. Winter. Say Winter clearly. ",
                        compression_ratio_threshold=2.4,
                        log_prob_threshold=-1.0,
                        no_speech_threshold=0.6,
                    )
                    seg_list = list(segments_iter)
                    
                    if not seg_list:
                        processed.add(path)
                        size_cache.pop(path, None)
                        continue
                        
                except Exception as e:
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
                
                if "Winter" in full_text:
                    avg_confidence = min(1.0, avg_confidence + 0.2)
                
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
                        })

        except:
            pass

        time.sleep(0.1)


def run_ui(stdscr, model):
    curses.curs_set(0)
    curses.noecho()
    curses.cbreak()
    stdscr.nodelay(True)
    stdscr.keypad(True)
    
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)

    lock = threading.Lock()
    segments = deque(maxlen=MAX_SEGMENTS)
    playing_state = {"is_playing": False, "playing_id": None, "process": None}
    stop_event = threading.Event()

    worker = threading.Thread(
        target=watcher_thread,
        args=(model, segments, lock, stop_event),
        daemon=True,
    )
    worker.start()

    selected_idx = -1
    last_total = 0

    title_base = f" Live Voice Monitor ({MODEL_SIZE}/GPU) "
    title_playing = f" Live Voice Monitor ({MODEL_SIZE}/GPU) - PLAYING "

    try:
        while True:
            h, w = stdscr.getmaxyx()

            with lock:
                total = len(segments)
                is_playing = playing_state["is_playing"]
                playing_id = playing_state["playing_id"]
                
                if total > 0:
                    if total <= VISIBLE_ROWS:
                        view_start = 0
                    else:
                        if selected_idx < 0:
                            selected_idx = total - 1
                        view_start = max(0, min(selected_idx - VISIBLE_ROWS // 2, total - VISIBLE_ROWS))
                    
                    view_end = min(total, view_start + VISIBLE_ROWS)
                    visible_segs = [segments[i] for i in range(view_start, view_end)]
                else:
                    view_start = 0
                    view_end = 0
                    visible_segs = []
            
            if total != last_total:
                if selected_idx == last_total - 1 or selected_idx < 0:
                    selected_idx = total - 1
                last_total = total
            
            if total == 0:
                selected_idx = -1
            else:
                selected_idx = max(0, min(selected_idx, total - 1))
            
            stdscr.erase()

            title = title_playing if is_playing else title_base
            stdscr.addnstr(0, 0, title.ljust(w), w)

            stdscr.addnstr(1, 0, f"Watching: {AUDIO_DIR}"[:w], w)
            stdscr.addnstr(2, 0, "↑/↓ select | PgUp/PgDn jump | Enter play | q quit"[:w], w)
            stdscr.addnstr(3, 0, "-" * (w - 1), w)

            list_start = 4
            
            for row, seg in enumerate(visible_segs):
                idx = view_start + row
                text = seg["text"]
                preview = nice_preview(text, max_words=13)
                cursor = ">" if idx == selected_idx else " "
                play_indicator = " [PLAYING]" if (is_playing and seg["id"] == playing_id) else ""
                
                conf = seg.get("confidence", 0.5)
                if conf > 0.8:
                    conf_icon = "✓"
                elif conf > 0.6:
                    conf_icon = "~"
                else:
                    conf_icon = "?"
                
                y = list_start + row
                if y >= h - 2:
                    break
                
                line = f'{cursor}{conf_icon} {seg["display_time"]} [#{seg["id"]}] "{preview}"{play_indicator}'
                
                if "Winter" in line and curses.has_colors():
                    parts = line.split("Winter")
                    x_pos = 0
                    
                    try:
                        for i, part in enumerate(parts):
                            if x_pos < w - 1 and part:
                                chunk_len = min(len(part), w - 1 - x_pos)
                                stdscr.addnstr(y, x_pos, part[:chunk_len], chunk_len)
                                x_pos += chunk_len
                            
                            if i < len(parts) - 1 and x_pos < w - 1:
                                winter_len = min(6, w - 1 - x_pos)
                                stdscr.addnstr(y, x_pos, "Winter"[:winter_len], winter_len,
                                             curses.color_pair(1) | curses.A_BOLD)
                                x_pos += winter_len
                    except:
                        stdscr.addnstr(y, 0, line[:w-1], w-1)
                else:
                    stdscr.addnstr(y, 0, line[:w-1], w-1)
            
            if total == 0:
                stdscr.addnstr(list_start, 0, "(waiting for voice segments...)", w-1)

            now_str = datetime.now().strftime("%I:%M:%S%p")
            status = f"Now: {now_str} | segments: {total}/{MAX_SEGMENTS} | FAST MODE"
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
            elif key in (curses.KEY_ENTER, 10, 13):
                if total > 0 and 0 <= selected_idx < total:
                    with lock:
                        seg_to_play = segments[selected_idx]
                    play_segment(seg_to_play["path"], seg_to_play["id"], playing_state, lock)
            elif key in (ord("q"), ord("Q")):
                break

            time.sleep(0.04)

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
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Loading {MODEL_SIZE} on GPU...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Ready! FAST MODE - Winter=CYAN\n")
    curses.wrapper(lambda stdscr: run_ui(stdscr, model))


if __name__ == "__main__":
    main()
