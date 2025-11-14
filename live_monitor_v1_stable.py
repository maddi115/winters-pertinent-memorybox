import curses
import time
import threading
from datetime import datetime
from pathlib import Path
import subprocess
import tempfile
import os
from collections import deque

from faster_whisper import WhisperModel

AUDIO_DIR = Path(__file__).parent / "audio"

MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

MAX_SEGMENTS = 500
MIN_WORDS = 1
VISIBLE_ROWS = 13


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
            subprocess.run(
                ["ffmpeg", "-i", str(seg_path), "-f", "wav", "-y", tmp_wav],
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
                time.sleep(0.2)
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
                
                last_size = size_cache.get(path)
                if last_size is None:
                    size_cache[path] = curr_size
                    continue
                if curr_size != last_size:
                    size_cache[path] = curr_size
                    continue

                try:
                    # MAXED OUT settings for medium model
                    segments_iter, _ = model.transcribe(
                        str(path),
                        beam_size=10,
                        best_of=10,
                        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                        patience=2.0,
                        length_penalty=1.0,
                        vad_filter=True,
                        vad_parameters=dict(
                            min_silence_duration_ms=250,
                            speech_pad_ms=500,
                            threshold=0.3,
                        ),
                        word_timestamps=False,
                        language="en",
                        condition_on_previous_text=True,
                        initial_prompt="Winter. ",  # HINT FOR YOUR MARKER WORD!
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

                full_text = " ".join(s.text.strip() for s in seg_list).strip()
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
                        })

        except:
            pass

        time.sleep(0.2)


def run_ui(stdscr, model):
    curses.curs_set(0)
    curses.noecho()
    curses.cbreak()
    stdscr.nodelay(True)
    stdscr.keypad(True)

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
                preview = nice_preview(seg["text"], max_words=13)
                cursor = ">" if idx == selected_idx else " "
                play_indicator = " [PLAYING]" if (is_playing and seg["id"] == playing_id) else ""
                
                line = f'{cursor} {seg["display_time"]} [#{seg["id"]}] "{preview}"{play_indicator}'
                stdscr.addnstr(list_start + row, 0, line[:w-1], w-1)
            
            if total == 0:
                stdscr.addnstr(list_start, 0, "(waiting for voice segments...)", w-1)

            now_str = datetime.now().strftime("%I:%M:%S%p")
            status = f"Now: {now_str} | segments: {total}/{MAX_SEGMENTS} | OPTIMIZED"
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
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Ready! MAXIMUM SETTINGS\n")
    curses.wrapper(lambda stdscr: run_ui(stdscr, model))


if __name__ == "__main__":
    main()
