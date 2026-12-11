#!/usr/bin/env python3
"""Digital voice recorder ingest pipeline.

Plug the recorder in -> detect it -> mount -> copy new recordings to
~/Recordings -> unmount -> transcribe on the GPU with faster-whisper ->
write raw transcript notes into the Obsidian vault -> summarize each note
through the Fireworks API -> pull the action items that concern the subject
into the todo note -> run the vault maintenance loop -> remount, delete the
ingested files from the recorder, unmount again.

Everything is idempotent and resumable: state lives in
~/.local/share/recorder/state.db keyed by the sha256 of each recording, so a
crash, an OOM kill, or an unplug mid-run costs at most the work in flight.
Nothing is deleted from the recorder until its transcript note exists and the
local copy still hashes to what was recorded.

Settings come from DEFAULTS below, overridden by ~/.config/recorder/config.toml.
See config.example.toml and README.md.

Commands:
    recorder watch                 long-running watcher (systemd service)
    recorder ingest                one pass, everything
    recorder copy                  one pass, copy phase only
    recorder transcribe [--all]    transcribe pending (--all = redo everything)
    recorder summarize  [--all]    summarize pending (--all = redo everything)
    recorder todo [--all] [--only STEM]
                                   pull action items into the todo note
    recorder delete                delete verified+noted files off the device
    recorder status                show pipeline state
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

DEFAULTS: dict = {
    "device_label": "WS-852",
    "device_id_glob": "usb-OLYMPUS_DVR*",
    "audio_dir": "~/Recordings",
    "vault": "~/Documents/OBSIDIAN",
    "transcripts_subdir": "Transcripts",
    "model": "~/.local/share/recorder/models/whisper-large-v3-turbo",
    "compute_type": "float16",
    "beam_size": 5,
    # VAD decides what whisper is allowed to see, and off is the measured
    # default. Silero scores the quiet far end of a phone call below its
    # threshold and drops it, so a 6m26s call arrives as her half only: one
    # recording lost 4x its content that way, and the todo pass then had
    # nothing to work with. Speech is still MEASURED with VAD (see
    # measure_speech_seconds) so the no-speech gate and the banner keep
    # working; it is simply not used to cut the audio.
    "vad": False,
    "language": "",  # empty = auto-detect per file
    # The recognizer is fed the file in slices of this many seconds. Memory is
    # the reason: a 1h51m recording peaked at 4.2 GB for the process when the
    # whole array went in at once, and 30 minutes of audio keeps the working
    # set flat while every timestamp lands back on the file clock, so the note,
    # the word labeller and the diarizer all agree. Raise it only on a host with
    # memory to spare; short files take one slice either way.
    "transcribe_chunk_seconds": 1800.0,
    # Vocab the transcriber should expect, so names and jargon come out right
    # instead of phonetically. Keep it to a sentence or two: it biases every
    # decode. On a nearly silent file whisper can echo this back as if it were
    # speech, which is what min_speech_seconds exists to catch.
    # Set your own in config.toml, e.g. "Voice notes. Sam Rivera, Northside
    # Clinic, CompTIA A+, Portland Oregon."
    "initial_prompt": "Voice notes and recorded conversations.",
    # Who the pipeline is acting for. Appears in the prompts that decide whose
    # action items these are.
    "subject": "the user",
    "summarize": True,
    "summary_model": "accounts/fireworks/routers/deepseek-flash-latest",
    "summary_base_url": "https://api.fireworks.ai/inference/v1",
    "summary_max_tokens": 6000,
    # "date" prefixes each summary filename with its recording date so
    # content-derived names still sort chronologically. "none" for bare names.
    "summary_name_prefix": "date",
    "fireworks_env_file": "~/.hermes/.env",
    "delete_from_device": True,
    "notify": True,
    "notify_target": "simplex",
    # The hermes CLI, for the message and the agent fallback. On PATH by
    # default; give an absolute path if it is not, which matters for the
    # systemd unit, whose PATH is not your shell's.
    "hermes_bin": "hermes",
    # Desktop notifications (KDE/libnotify). The final "safe to unplug" one
    # always fires; the per-phase progress ones are behind their own switch.
    "desktop_notify": True,
    "desktop_notify_progress": True,
    "desktop_icon": "audio-input-microphone",
    "poll_seconds": 3,
    # Absolute paths to the media tools if they are not on PATH.
    "ffmpeg": "",
    "ffprobe": "",
    "min_speech_seconds": 2.0,
    "log_max_bytes": 2_000_000,

    # --- speaker diarization ---------------------------------------------------
    # Whisper labels nothing, so a conversation arrived as one undifferentiated
    # stream and the summarizer had to guess who said what. Diarization tags
    # each turn with a speaker, which is what lets the raw note and the summary
    # say who is who. It runs on CPU with onnx models from sherpa-onnx, about
    # 12s for 4 minutes of audio, in int8 and using no GPU memory, so it does
    # not compete with the transcriber.
    "diarize": True,
    "diar_segmentation_model": "~/.local/share/recorder/models/speaker/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    "diar_embedding_model": "~/.local/share/recorder/models/speaker/campplus.onnx",
    # -1 lets the clustering pick the number of voices. A fixed number is what
    # a known two-person call wants when clustering over-splits, which it does
    # on phone audio: threshold 0.5 turned one two-person call into six
    # clusters.
    "diar_num_speakers": -1,
    "diar_threshold": 0.85,
    # Hard ceiling on how many voices are written, after slivers are folded.
    # Long room recordings drift badly: a 15-minute lesson came back as
    # fourteen clusters for a room with two or three people in it. Raise this
    # for a real group meeting, or set diar_num_speakers when the count is known.
    "diar_max_speakers": 4,
    # Below this many clusters the note keeps its unlabelled format, so a
    # dictation does not gain a pointless "Speaker A:" on every line.
    "diar_min_speakers": 2,
    # Threads for the two onnx models. Kept low because whisper is decoding at
    # the same time and this box has 12 cores but tight RAM.
    "diar_threads": 4,
    # Diarization holds the whole decoded array in the segmenter, so its
    # footprint grows with runtime: a 1h51m recording peaked near 4 GB and the
    # kernel OOM killer took it, killing the desktop and gateway first because
    # the kill was global. Files above this many seconds are cut into windows
    # (with 20 s of context on each join) and the per-window voices are matched
    # into one global set by embedding, so a long file keeps its labels at a
    # flat few hundred MB. Under the value, the whole array runs in one pass
    # exactly as it always did.
    "diar_chunk_seconds": 900.0,
    # Cosine similarity at which two per-window voices are the same person.
    # Measured on this box's audio: the same voice across a join scored 0.74 to
    # 0.92 and two different voices in one window topped out at 0.73, so the cut
    # sits above the overlap's low end and below its high end. Lower it and
    # voices merge; raise it and one person becomes two per window.
    "diar_merge_similarity": 0.78,

    # --- drop folders ----------------------------------------------------------
    # Any audio dropped at the top level of one of these folders is picked up by
    # the same pipeline as the recorder card: copied into audio_dir under a
    # timestamped name, transcribed, summarized, and its action items filed.
    # The source file is then removed from the folder, so an empty folder means
    # everything in it was handled.
    #   ~/Recordings/inbox   local drop: any file manager, scp, USB, KDE Connect
    #   ~/Documents/INBOX    already synced to her phone by Syncthing, so a
    #                        recording dragged there on the phone arrives here
    "inbox_dirs": ["~/Recordings/inbox", "~/Documents/INBOX"],
    # Containers a phone or a browser is likely to produce. Everything here is
    # decoded by ffmpeg, so a format it cannot read fails loudly instead of
    # being half-read.
    "inbox_suffixes": [".mp3", ".wav", ".m4a", ".mp4", ".aac", ".ogg", ".oga",
                       ".opus", ".flac", ".amr", ".3gp", ".wma", ".webm",
                       ".aif", ".aiff", ".caf"],
    # A file whose mtime is younger than this is still being written (copy, sync,
    # browser download) and is left alone until the next pass.
    "inbox_stable_seconds": 5.0,
    # A file arriving over Syncthing is written in chunks: its mtime can sit
    # untouched for longer than inbox_stable_seconds between two chunks of one
    # long recording, so an mtime gate alone lets the pipeline ingest a file
    # that is still being transferred. Require the byte size to be unchanged
    # for this long, measured across polls, before the file counts as settled.
    # The timer resets on every size change, so a live capture that keeps
    # growing never settles until it stops. Set 0 to disable the extra gate.
    "inbox_settle_seconds": 45.0,
    # A drop folder that Syncthing owns is asked directly whether a file has
    # finished arriving, because size and mtime both lie about a live capture.
    # The API key is read out of the running instance's config.xml.
    "syncthing_api_url": "http://127.0.0.1:8384",
    "syncthing_config_xml": "~/.var/app/com.github.zocker_160.SyncThingy/"
                            ".local/state/syncthing/config.xml",
    # Where a duplicate (same bytes already ingested) or a file that failed the
    # copy three times is parked, outside every inbox so it cannot loop.
    "inbox_parking_dir": "~/Recordings/parked",
    # Inline tags written into each note body. The vault's smart-autocorrect
    # plugin (syncFrontmatterTags) rebuilds the frontmatter `tags` field from
    # these, so they must be present or the field gets deleted.
    "tag_note": "transcript",
    "tag_voice": "voice-note",
    "tag_summary": "summary",
    # Action items: a headless Hermes run reads each new summary and edits the
    # todo note. Deciding what concerns her needs judgement, so this is an agent
    # run rather than a parser. Only recordings ingested from now on qualify;
    # the old backlog is marked handled.
    "todo_extract": True,
    "todo_note": "~/Documents/OBSIDIAN/To_Do/GENERAL_TODO.md",
    # "api" = one Fireworks call that returns JSON, and the pipeline inserts the
    # items itself. "agent" = the headless Hermes run, kept as a fallback for
    # when the extraction needs to look something up. The API path is ~1/10th
    # the wall clock: the agent spends its time on framework startup and tool
    # round trips, and it wandered badly when given the run of the machine.
    "todo_mode": "api",
    # Not the summarizer's model. That router reasons before it answers and
    # `max_tokens` covers the reasoning, so on this task it repeatedly spent the
    # whole budget thinking and returned nothing, at 50s a try. Measured on the
    # same prompt: gpt-oss-120b answered in 3s with 8 items; the reasoning
    # router took 48-50s and returned 2, or empty. nemotron-lightning, glm-5p3,
    # glm-5p3-fast and deepseek-v4p1-flash all returned empty.
    "todo_model": "accounts/fireworks/models/gpt-oss-120b",
    "todo_max_tokens": 8000,
    # Required, not a tuning knob. Measured on one real recording: low returns
    # JSON in 20s using 3k reasoning tokens; medium and the unset default both
    # spent the entire 8k budget thinking and returned empty content after 150s.
    # The budget caps the reasoning, so raising it makes things worse: 16k
    # produced 16k of reasoning and then needed 32k.
    "todo_reasoning": "low",
    # When the API path comes back empty, hand the recording to the slow agent
    # rather than losing the items. Layered on purpose: this router is not
    # deterministic, so the same prompt answers in 20s once and blows the budget
    # the next time.
    "todo_fallback_agent": True,
    # On PATH by default. Give an absolute path if hermes is not.
    "todo_agent": "hermes",
    # file only: terminal let the agent wander into git, ls and the vault
    # scripts. Nothing it needs lives outside read/write/patch/search_files.
    "todo_toolsets": "file",
    "todo_skills": "obsidian",
    "todo_max_turns": 12,
    "todo_run_budget": 180,
    "todo_timeout": 300,
}

CONFIG_FILE = Path("~/.config/recorder/config.toml").expanduser()
HOME = Path.home()
BASE = Path("~/.local/share/recorder").expanduser()
LOG_FILE = BASE / "recorder.log"
DB_FILE = BASE / "state.db"
LOCK_FILE = BASE / "ingest.lock"
STAGING = BASE / "staging"  # holdout for files mid-verify, same filesystem as audio_dir

SKIP_DIRS = {"lost.dir", "system", "ol_manual", "system volume information"}

# path -> (size, first time that size was seen). Poll state for the inbound gate
# that keeps a Syncthing chunk stream from being mistaken for a finished file.
_INBOX_SIZE_SEEN: dict[str, tuple[int, float]] = {}

# folder path -> folder id, cached after the first successful query.
_SYNCTHING_FOLDERS: dict[str, str] | None = None
_SYNCTHING_KEY: str | None = None
_SYNCTHING_WARNED = False


def _syncthing_api_key() -> str | None:
    """The API key from the running Syncthing instance's config.xml."""
    global _SYNCTHING_KEY
    if _SYNCTHING_KEY is not None:
        return _SYNCTHING_KEY or None
    path = Path(os.path.expanduser(str(CFG.get("syncthing_config_xml") or "")))
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        _SYNCTHING_KEY = ""
        return None
    m = re.search(r"<apikey>([^<]+)</apikey>", text)
    _SYNCTHING_KEY = m.group(1).strip() if m else ""
    return _SYNCTHING_KEY or None


def _syncthing_get(endpoint: str) -> dict | list | None:
    key = _syncthing_api_key()
    if not key:
        return None
    url = str(CFG.get("syncthing_api_url") or "http://127.0.0.1:8384").rstrip("/")
    req = urllib.request.Request(url + endpoint, headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def syncthing_folder_for(path: Path) -> str | None:
    """Folder id of the Syncthing folder that owns this path, if any."""
    global _SYNCTHING_FOLDERS
    if _SYNCTHING_FOLDERS is None:
        folders = _syncthing_get("/rest/config/folders")
        if not isinstance(folders, list):
            return None
        _SYNCTHING_FOLDERS = {}
        for f in folders:
            p = str(f.get("path") or "")
            if not p:
                continue
            for expanded in {p, os.path.expanduser(p)}:
                try:
                    _SYNCTHING_FOLDERS[str(Path(expanded).resolve())] = str(f.get("id"))
                except OSError:
                    continue
    try:
        resolved = str(path.resolve().parent)
    except OSError:
        return None
    best = None
    for root, fid in _SYNCTHING_FOLDERS.items():
        if resolved == root or resolved.startswith(root + os.sep):
            if best is None or len(root) > len(best[0]):
                best = (root, fid)
    return best[1] if best else None


def syncthing_settled(path: Path) -> bool:
    """True when Syncthing has finished writing this file locally.

    A live recording is streamed in chunks, so size and mtime both lie: the file
    can look still for a minute between two chunks. Syncthing knows the real
    answer, so ask it. Any failure to reach the API returns True and leaves the
    size gate in charge, so a stopped daemon cannot wedge the pipeline.
    """
    global _SYNCTHING_WARNED
    folder = syncthing_folder_for(path)
    if not folder:
        return True
    need = _syncthing_get(f"/rest/db/need?folder={urllib.parse.quote(folder)}&perpage=2000")
    if not isinstance(need, dict):
        if not _SYNCTHING_WARNED:
            log("inbox: Syncthing API unreachable, falling back to the size gate")
            _SYNCTHING_WARNED = True
        return True
    try:
        root = path.resolve().parent
        folder_root = None
        for r, fid in (_SYNCTHING_FOLDERS or {}).items():
            if fid == folder:
                folder_root = Path(r)
                break
        rel = str(path.resolve().relative_to(folder_root)) if folder_root else path.name
    except (OSError, ValueError):
        rel = path.name
    for bucket in ("progress", "queued", "rest"):
        for item in need.get(bucket) or []:
            if str(item.get("name")) == rel:
                return False
    return True


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        with CONFIG_FILE.open("rb") as fh:
            cfg.update(tomllib.load(fh))
    for key in ("audio_dir", "vault", "model", "fireworks_env_file", "inbox_parking_dir",
                "diar_segmentation_model", "diar_embedding_model"):
        cfg[key] = str(Path(os.path.expanduser(str(cfg[key]))))
    cfg["inbox_dirs"] = [str(Path(os.path.expanduser(str(d))))
                         for d in (cfg.get("inbox_dirs") or []) if str(d).strip()]
    return cfg


CFG = load_config()


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    try:
        BASE.mkdir(parents=True, exist_ok=True)
        if LOG_FILE.exists() and LOG_FILE.stat().st_size > CFG["log_max_bytes"]:
            LOG_FILE.replace(LOG_FILE.with_suffix(".log.1"))
        with LOG_FILE.open("a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------
# desktop notifications
# --------------------------------------------------------------------------

# KDE on Wayland. notify-send reaches the session bus from the user unit
# because systemd --user carries DBUS_SESSION_BUS_ADDRESS and WAYLAND_DISPLAY
# (verified with systemd-run --user). Failures are logged, never fatal: a
# notification that cannot be shown must not break an ingest.
def desktop_notify(title: str, body: str = "", urgency: str = "normal",
                   progress: bool = False, icon: str = "") -> None:
    if not CFG["desktop_notify"]:
        return
    if progress and not CFG["desktop_notify_progress"]:
        return
    exe = shutil.which("notify-send")
    if not exe:
        log("desktop-notify: notify-send not found")
        return
    cmd = [exe, "-a", "Recorder", "-u", urgency,
           "-i", icon or CFG["desktop_icon"], title]
    if body:
        cmd.append(body)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            log(f"desktop-notify: exit={res.returncode} {(res.stderr or '').strip()[:150]}")
    except Exception as exc:
        log(f"desktop-notify: failed {exc}")


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# --------------------------------------------------------------------------
# cuda runtime
# --------------------------------------------------------------------------

def ensure_cuda_env() -> None:
    """ctranslate2 needs the pip-installed cublas/cudnn on the loader path.

    LD_LIBRARY_PATH has to be set before the process starts, so this re-execs
    once with it patched. When there is no script path to re-exec (imported
    from stdin or -c), it preloads the same libraries with RTLD_GLOBAL
    instead, which the loader will then reuse.
    """
    site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    dirs = [site / "nvidia" / "cublas" / "lib", site / "nvidia" / "cudnn" / "lib"]
    if not dirs[0].is_dir():
        return
    wanted = [str(d) for d in dirs]
    current = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if all(w in current for w in wanted):
        return

    script = sys.argv[0] if sys.argv else ""
    if script and os.path.isfile(script):
        os.environ["LD_LIBRARY_PATH"] = ":".join(wanted + [p for p in current if p])
        os.execv(sys.executable, [sys.executable] + sys.argv)

    import ctypes

    for lib in ("libcublasLt.so.12", "libcublas.so.12"):
        path = dirs[0] / lib
        if path.exists():
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    for path in sorted(dirs[1].glob("libcudnn*.so.9")):
        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


# Called at import, not just in main(): importing this module from another
# script must get a working CUDA environment too, and this has to happen
# before ctranslate2 is imported.
ensure_cuda_env()


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS recordings (
    sha256        TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    rel_path      TEXT NOT NULL,
    size          INTEGER NOT NULL,
    duration      REAL,
    recorded_date TEXT,
    copied_at     TEXT,
    audio_path    TEXT,
    note_path     TEXT,
    transcribed_at TEXT,
    language      TEXT,
    speech_seconds REAL,
    speakers      INTEGER,
    summary_path  TEXT,
    summarized_at TEXT,
    transcript    TEXT,
    todo_at       TEXT,
    todo_added    TEXT,
    no_speech_at  TEXT,
    deleted_at    TEXT,
    source        TEXT,
    error         TEXT
);
"""


def db() -> sqlite3.Connection:
    BASE.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    # Migrate older databases that predate a column.
    have = {row[1] for row in conn.execute("PRAGMA table_info(recordings)")}
    for column in ("transcript", "todo_at", "todo_added", "no_speech_at", "source", "speakers"):
        if column not in have:
            kind = "INTEGER" if column == "speakers" else "TEXT"
            conn.execute(f"ALTER TABLE recordings ADD COLUMN {column} {kind}")
    return conn


# --------------------------------------------------------------------------
# device
# --------------------------------------------------------------------------

def device_node() -> Path | None:
    by_label = Path("/dev/disk/by-label") / CFG["device_label"]
    if by_label.exists():
        try:
            return by_label.resolve()
        except OSError:
            return None
    for link in sorted(Path("/dev/disk/by-id").glob(CFG["device_id_glob"] + "-part*")):
        try:
            return link.resolve()
        except OSError:
            continue
    return None


def system_env() -> dict:
    """Environment for distro binaries that talk to system services.

    The wrapper puts linuxbrew/lib on LD_LIBRARY_PATH so the GPU stack loads.
    A distro binary that picks up Homebrew's glib cannot reach the system bus,
    which shows up as "Error connecting to the udisks daemon: Could not
    connect". Strip the path for anything that runs outside the venv.
    """
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    return env


def mountpoint(dev: Path) -> Path | None:
    out = subprocess.run(
        ["/usr/bin/findmnt", "-n", "-o", "TARGET", "--source", str(dev)],
        capture_output=True, text=True, env=system_env(),
    )
    target = out.stdout.strip().splitlines()
    return Path(target[0]) if target else None


def udev_settle(seconds: float = 1.5) -> None:
    subprocess.run(["/usr/bin/udevadm", "settle", "--timeout", str(int(seconds))],
                   capture_output=True, env=system_env())


def mount_device(dev: Path, timeout: float = 20.0) -> Path | None:
    mp = mountpoint(dev)
    if mp:
        return mp
    udev_settle()
    for attempt in range(3):
        res = subprocess.run(["/usr/bin/udisksctl", "mount", "-b", str(dev)],
                             capture_output=True, text=True, env=system_env())
        if res.returncode == 0 or "already mounted" in (res.stderr + res.stdout):
            break
        log(f"mount attempt {attempt + 1} failed: {(res.stderr or res.stdout).strip()}")
        time.sleep(2)
    deadline = time.time() + timeout
    while time.time() < deadline:
        mp = mountpoint(dev)
        if mp and mp.is_dir():
            return mp
        time.sleep(0.5)
    return None


def unmount_device(dev: Path) -> bool:
    if not mountpoint(dev):
        return True
    res = subprocess.run(["/usr/bin/udisksctl", "unmount", "-b", str(dev)],
                         capture_output=True, text=True, env=system_env())
    ok = res.returncode == 0 or not mountpoint(dev)
    if not ok:
        log(f"unmount failed: {(res.stderr or res.stdout).strip()}")
    return ok


def collect_recordings(root: Path) -> list[Path]:
    suffixes = tuple(s.lower() for s in CFG["inbox_suffixes"])
    found = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        if any(part.lower() in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        found.append(path)
    return found


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_duration(path: Path) -> float | None:
    res = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        return None


# --------------------------------------------------------------------------
# phase 1: copy
# --------------------------------------------------------------------------

def copy_phase() -> list[sqlite3.Row]:
    dev = device_node()
    if not dev:
        log("copy: no recorder attached")
        return []
    mp = mount_device(dev)
    if not mp:
        log("copy: could not mount the recorder")
        return []
    log(f"copy: recorder mounted at {mp}")

    audio_dir = Path(CFG["audio_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)

    conn = db()
    new_rows: list[sqlite3.Row] = []
    files = collect_recordings(mp)
    log(f"copy: {len(files)} audio files on the device")

    for src in files:
        rel = str(src.relative_to(mp))
        digest = sha256_of(src)
        if conn.execute("SELECT 1 FROM recordings WHERE sha256=?", (digest,)).fetchone():
            continue
        target = audio_dir / src.name
        if target.exists() and sha256_of(target) != digest:
            stem, suffix, n = target.stem, target.suffix, 1
            while target.exists():
                target = audio_dir / f"{stem}_{n}{suffix}"
                n += 1
        staged = STAGING / (src.name + ".part")
        shutil.copy2(src, staged)
        if sha256_of(staged) != digest:
            log(f"copy: HASH MISMATCH for {src.name}, discarded")
            staged.unlink(missing_ok=True)
            continue
        os.replace(staged, target)
        duration = probe_duration(target)
        recorded = recorded_date_from_name(src.name)
        conn.execute(
            """INSERT INTO recordings
               (sha256, name, rel_path, size, duration, recorded_date, copied_at, audio_path)
               VALUES (?,?,?,?,?,?,?,?)""",
            (digest, src.name, rel, src.stat().st_size, duration, recorded,
             datetime.now().strftime("%Y-%m-%d %H:%M"), str(target)),
        )
        conn.commit()
        log(f"copy: {src.name} -> {target} ({duration:.1f}s)" if duration
            else f"copy: {src.name} -> {target}")
        new_rows.append(conn.execute("SELECT * FROM recordings WHERE sha256=?", (digest,)).fetchone())

    if not unmount_device(dev):
        log("copy: recorder left mounted; unplug is not safe yet")
        desktop_notify("Recorder still mounted",
                       f"copied {plural(len(new_rows), 'recording')}, unmount failed",
                       urgency="critical", progress=True)
    else:
        log("copy: recorder unmounted")
        if new_rows:
            desktop_notify(f"Copied {plural(len(new_rows), 'recording')}",
                           "card unmounted, safe to unplug if you need it",
                           progress=True)
        else:
            desktop_notify("Recorder connected",
                           "no new recordings on the card", progress=True)
    return new_rows


def recorded_date_from_name(name: str) -> str | None:
    m = re.match(r"^(\d{2})(\d{2})(\d{2})_", name)
    if not m:
        return None
    yy, mm, dd = m.groups()
    return f"20{yy}-{mm}-{dd}"


# --------------------------------------------------------------------------
# phase 1b: drop folders
# --------------------------------------------------------------------------
#
# The recorder card is one source. A phone, a laptop, a browser download and a
# file sent over any chat all end up as an audio file in a folder, so the same
# pipeline can start there instead. Differences from the card path, all of them
# on purpose:
#
#   * the file leaves the folder instead of staying on a device. An empty drop
#     folder is the receipt that it was handled. In a Syncthing folder that
#     delete propagates back to the phone, which is wanted: the drop copy is a
#     delivery, the original still sits in the phone's own recorder app.
#   * the archive name is built from the recording time, because a phone names
#     files "Voice 012.m4a" and two of those would collide.
#   * a no-speech file is still parked, not deleted, so nothing a human dropped
#     disappears without a trace.

INBOX_ATTEMPTS: dict[str, int] = {}
INBOX_MAX_ATTEMPTS = 3


def slug(text: str, limit: int = 32) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:limit].strip("-") or "recording"


def recorded_datetime(path: Path) -> datetime:
    """Best guess at when this audio was recorded, not when it was copied.

    Order matters. A filename that carries a date is the strongest evidence
    because phone recorders write it and the copy step preserves it. Container
    metadata (creation_time) survives a phone's own recorder too. mtime is the
    last resort and is really "when it landed here", which is close enough for
    a note's date when nothing better exists.
    """
    name = path.stem
    patterns = [
        # 2026-11-11 14:30:05 or 20261111_143005
        r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})[ _Tt.-]*(?:at[ _-])?(\d{2})?[-_.:]?(\d{2})?[-_.:]?(\d{2})?",
        # Olympus YYMMDD_HHMM
        r"\b(\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})?\b",
    ]
    for index, pattern in enumerate(patterns):
        m = re.search(pattern, name)
        if not m:
            continue
        y, mo, d, hh, mm, ss = (m.group(i) for i in range(1, 7))
        year = int(y) + (2000 if index == 1 else 0)
        try:
            return datetime(year, int(mo), int(d), int(hh or 0), int(mm or 0), int(ss or 0))
        except ValueError:
            continue

    res = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format_tags=creation_time",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    stamp = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    if stamp:
        try:
            parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            return parsed.astimezone().replace(tzinfo=None)
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return datetime.now()


def inbox_candidates() -> list[Path]:
    """Audio sitting in a drop folder, ready to be read.

    Top level only: a subfolder is a place a human made on purpose, and a
    Syncthing archive folder must never be swept. Dotfiles are skipped, which
    is what keeps a half-written Syncthing temp file from being hashed. A file
    whose size is still moving across polls is skipped as well, because
    Syncthing streams a live capture in chunks and the mtime can look settled
    between two of them.
    """
    suffixes = tuple(s.lower() for s in CFG["inbox_suffixes"])
    settle = float(CFG.get("inbox_settle_seconds") or 0)
    now = time.time()
    found: list[Path] = []
    seen_now: set[str] = set()
    for raw in CFG["inbox_dirs"]:
        folder = Path(raw)
        if not folder.is_dir():
            continue
        try:
            entries = sorted(folder.iterdir())
        except OSError as exc:
            log(f"inbox: cannot read {folder}: {exc}")
            continue
        for path in entries:
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in suffixes:
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if now - st.st_mtime < CFG["inbox_stable_seconds"]:
                continue
            key = str(path)
            seen_now.add(key)
            if settle > 0:
                prev = _INBOX_SIZE_SEEN.get(key)
                if not prev or prev[0] != st.st_size:
                    _INBOX_SIZE_SEEN[key] = (st.st_size, now)
                    continue
                if now - prev[1] < settle:
                    continue
            if not syncthing_settled(path):
                continue
            found.append(path)
    for key in [k for k in _INBOX_SIZE_SEEN if k not in seen_now]:
        _INBOX_SIZE_SEEN.pop(key, None)
    return found


def park(path: Path, reason: str) -> None:
    """Move a file out of every inbox so it cannot be retried forever."""
    parking = Path(CFG["inbox_parking_dir"])
    parking.mkdir(parents=True, exist_ok=True)
    target = parking / path.name
    n = 2
    while target.exists():
        target = parking / f"{path.stem}_{n}{path.suffix}"
        n += 1
    try:
        shutil.move(str(path), str(target))
        log(f"inbox: parked {path.name} at {target} ({reason})")
    except OSError as exc:
        log(f"inbox: could not park {path.name}: {exc}")


def inbox_phase() -> list[sqlite3.Row]:
    audio_dir = Path(CFG["audio_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)
    STAGING.mkdir(parents=True, exist_ok=True)
    conn = db()
    new_rows: list[sqlite3.Row] = []

    for src in inbox_candidates():
        synced = syncthing_folder_for(src) is not None
        digest = sha256_of(src)
        if conn.execute("SELECT 1 FROM recordings WHERE sha256=?", (digest,)).fetchone():
            log(f"inbox: {src.name} is already ingested")
            # A Syncthing-owned file must not be moved or deleted: the change
            # propagates back to the phone and the recorder reads it as a
            # deletion, then re-creates the file and the whole thing loops.
            if not synced:
                park(src, "duplicate")
            continue

        when = recorded_datetime(src)
        stem = f"{when:%y%m%d_%H%M%S}_{slug(src.stem)}"
        suffix = src.suffix.lower()
        target = audio_dir / f"{stem}{suffix}"
        n = 2
        while target.exists():
            target = audio_dir / f"{stem}_{n}{suffix}"
            n += 1

        staged = STAGING / (target.name + ".part")
        shutil.copy2(src, staged)
        if sha256_of(staged) != digest:
            staged.unlink(missing_ok=True)
            attempts = INBOX_ATTEMPTS.get(str(src), 0) + 1
            INBOX_ATTEMPTS[str(src)] = attempts
            log(f"inbox: HASH MISMATCH for {src.name}, attempt {attempts}")
            if attempts >= INBOX_MAX_ATTEMPTS:
                park(src, "copy never verified")
            continue
        os.replace(staged, target)

        duration = probe_duration(target)
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        conn.execute(
            """INSERT INTO recordings
               (sha256, name, rel_path, size, duration, recorded_date, copied_at,
                audio_path, deleted_at, source)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (digest, target.name, str(src), src.stat().st_size, duration,
             when.strftime("%Y-%m-%d"), now, str(target), now,
             f"inbox: {src.parent}"),
        )
        conn.commit()
        INBOX_ATTEMPTS.pop(str(src), None)
        # Nothing is left on a card to clear, so the row is already "deleted"
        # for the purposes of the delete phase and the unplug signal.
        if synced:
            # The file stays where Syncthing put it. Removing it here is seen as
            # a deletion by every other device in the folder, including the phone
            # that just recorded it, and the re-sync starts the ingest again.
            log(f"inbox: {src.name} copied, left in the Syncthing folder")
        else:
            try:
                src.unlink()
            except OSError as exc:
                log(f"inbox: ingested {src.name} -> {target} but could not remove "
                    f"the original: {exc}")
        log(f"inbox: {src.name} -> {target} ({duration:.1f}s)" if duration
            else f"inbox: {src.name} -> {target}")
        new_rows.append(conn.execute(
            "SELECT * FROM recordings WHERE sha256=?", (digest,)).fetchone())

    return new_rows


def row_source_label(row) -> str:
    try:
        source = row["source"]
    except (IndexError, KeyError):
        source = None
    if not source or source == "device":
        return "Olympus WS-852 voice recorder"
    if source.startswith("inbox: "):
        return f"audio dropped in {source[len('inbox: '):]}"
    return source


# --------------------------------------------------------------------------
# phase 2: transcribe
# --------------------------------------------------------------------------

# ffmpeg and ffprobe decode the MP3s. Resolved from PATH, with an optional
# override in config.toml for a machine that keeps them somewhere unusual.
FFMPEG = str(CFG.get("ffmpeg") or "") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = str(CFG.get("ffprobe") or "") or shutil.which("ffprobe") or "ffprobe"


def decode_audio(path: Path, rate: int = 16000):
    """Decode to a 16 kHz mono float32 array with a bounded peak.

    Reading ffmpeg's whole stdout through `capture_output` holds the file twice
    (the captured bytes plus numpy's view on them), which is 850 MB for a
    two-hour recording before the transcriber is even involved. The duration
    from ffprobe sizes one buffer up front and the stream is copied into it in
    1 MB blocks instead.
    """
    import numpy as np

    command = [FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le",
               "-ac", "1", "-ar", str(rate), "-"]
    duration = probe_duration(path)
    buffer = None
    if duration:
        buffer = np.empty(int(duration * rate) + rate, dtype=np.float32)

    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    parts: list = []
    pos = 0
    assert proc.stdout is not None
    while True:
        block = proc.stdout.read(1 << 20)
        if not block:
            break
        chunk = np.frombuffer(block, dtype=np.float32)
        if buffer is None:
            parts.append(chunk.copy())
            continue
        if pos + len(chunk) > len(buffer):
            buffer = np.concatenate([buffer, np.empty(len(chunk) + rate, np.float32)])
        buffer[pos:pos + len(chunk)] = chunk
        pos += len(chunk)
    stderr = proc.stderr.read() if proc.stderr is not None else b""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='replace')[:300]}")
    if buffer is not None:
        return buffer[:pos]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def fmt_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_duration(seconds: float | None) -> str:
    if not seconds:
        return "unknown"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def prune_small_clusters(turns: list[dict], min_seconds: float = 2.0,
                         min_share: float = 0.05, max_speakers: int = 0) -> list[dict]:
    """Fold sliver clusters into their neighbours, and cap the count.

    Clustering drift on telephone and room audio throws off extra clusters: a
    cough, a distant voice, or the same person sounding different as they move.
    On a 4-minute two-person call the threshold at 0.85 still produced a 1.9s
    third cluster; on a 15-minute lesson it produced fourteen. A cluster holds
    only when it carries both a minimum number of seconds and a minimum share
    of the speech, and past `max_speakers` the smallest are folded too. Every
    dropped turn is reassigned to the nearest surviving turn.
    """
    if not turns:
        return turns
    span: dict[int, float] = {}
    for turn in turns:
        span[turn["speaker"]] = span.get(turn["speaker"], 0.0) + max(0.0, turn["end"] - turn["start"])
    total = sum(span.values())
    keep = {spk for spk, dur in span.items()
            if dur >= min_seconds and (total == 0 or dur / total >= min_share)}
    if max_speakers and len(keep) > max_speakers:
        ranked = sorted(keep, key=lambda spk: span[spk], reverse=True)
        keep = set(ranked[:max_speakers])
    if len(keep) < 2:
        return turns
    kept_turns = [t for t in turns if t["speaker"] in keep]
    out = []
    for turn in turns:
        if turn["speaker"] in keep:
            out.append(turn)
            continue
        mid = (turn["start"] + turn["end"]) / 2
        nearest = min(kept_turns,
                      key=lambda t: 0 if t["start"] <= mid <= t["end"]
                      else min(abs(mid - t["start"]), abs(mid - t["end"])))
        out.append({**turn, "speaker": nearest["speaker"]})
    return out


def _sherpa_cfg(sherpa_onnx, seg_model, emb_model, num_clusters):
    num_threads = int(CFG["diar_threads"])
    return sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(seg_model)),
            num_threads=num_threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(emb_model), num_threads=max(1, num_threads // 2)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=int(num_clusters),
            threshold=float(CFG["diar_threshold"])),
        min_duration_on=0.3,
        min_duration_off=0.3,
    )


def _sherpa_diarize(sherpa_onnx, cfg, audio):
    result = sherpa_onnx.OfflineSpeakerDiarization(cfg).process(audio)
    return [{"start": s.start, "end": s.end, "speaker": s.speaker}
            for s in result.sort_by_start_time()]


def _speaker_embedding(audio, turns, speaker, embedder, cap: float = 60.0):
    """One L2-normalised embedding for a local speaker, from up to `cap` seconds.

    Longest turns first: a two-second interjection carries far less of a voice
    than a twenty-second answer, and including it first is what made short
    clusters land between two voices in the merge test.
    """
    import numpy as np

    spans = [t for t in turns if t["speaker"] == speaker]
    spans.sort(key=lambda t: t["end"] - t["start"], reverse=True)
    parts: list = []
    total = 0.0
    for turn in spans:
        parts.append(audio[int(turn["start"] * 16000):int(turn["end"] * 16000)])
        total += turn["end"] - turn["start"]
        if total >= cap:
            break
    if not parts:
        return None
    wav = np.concatenate(parts)
    if len(wav) < 16000:
        return None
    stream = embedder.create_stream()
    stream.accept_waveform(16000, wav)
    stream.input_finished()
    vec = np.array(embedder.compute(stream), dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else None


def _assign_voices(items, threshold: float, num_speakers: int = -1) -> list[int]:
    """Cluster per-window speaker embeddings into one voice set.

    Average linkage, not greedy assignment. The window diarizer routinely leaves
    the same person in two clusters inside a single window (0.87 cosine between
    the pair on this box's audio), and a greedy pass that has already committed
    both to different voices cannot repair that. Average linkage weighs every
    pair again on each round, so those two come back together while two
    different voices, which measured at most 0.73 apart here, stay apart.
    """
    import numpy as np

    count = len(items)
    if count == 0:
        return []
    vectors = np.stack([it["emb"] for it in items])
    sims = vectors @ vectors.T
    seconds = np.array([max(it["seconds"], 0.001) for it in items], dtype=float)
    clusters: list[list[int]] = [[i] for i in range(count)]

    def link(a: list[int], b: list[int]) -> float:
        # Duration-weighted mean of every cross-cluster pair, so one long turn
        # does not outvote a cluster made of many short ones.
        block = sims[np.ix_(a, b)]
        wb = seconds[b]
        return float((block * wb[None, :]).sum() / (len(a) * wb.sum()))

    def merge_best() -> bool:
        best, pair = -2.0, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                score = link(clusters[i], clusters[j])
                if score > best:
                    best, pair = score, (i, j)
        if pair is None or best < threshold:
            return False
        i, j = pair
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
        return True

    while len(clusters) > 1 and merge_best():
        pass

    # A fixed voice count outweighs the threshold, as it does in one pass.
    while num_speakers > 0 and len(clusters) > num_speakers:
        threshold = -2.0
        if not merge_best():
            break

    out = [0] * count
    for voice, members in enumerate(clusters):
        for member in members:
            out[member] = voice
    return out


def diarize_audio(audio) -> list[dict]:
    """Speaker turns for a decoded 16 kHz mono array.

    Returns [{"start", "end", "speaker"}, ...] with integer speaker ids, or an
    empty list when diarization is off, the models are missing, or anything
    fails. A diarization fault must never cost a transcript: the caller keeps
    the unlabelled body and the log says why.

    A file shorter than `diar_chunk_seconds` runs the diarizer over the whole
    array exactly as before. Longer files are cut into windows with context on
    both sides, each window is labelled on its own, and the per-window voices
    are then matched into one global set by embedding. Holding a two-hour array
    in the segmenter in one go is what took the machine down; the windows keep
    the footprint flat at a few hundred MB and every turn still gets a label.
    """
    if not CFG["diarize"]:
        return []
    seg_model = Path(CFG["diar_segmentation_model"])
    emb_model = Path(CFG["diar_embedding_model"])
    for path in (seg_model, emb_model):
        if not path.is_file():
            log(f"diarize: model missing at {path}, transcript stays unlabelled")
            return []
    try:
        import numpy as np
        import sherpa_onnx

        started = time.time()
        duration = len(audio) / 16000.0
        chunk = float(CFG["diar_chunk_seconds"])
        max_speakers = int(CFG["diar_max_speakers"])
        num_speakers = int(CFG["diar_num_speakers"])

        if duration <= chunk:
            cfg = _sherpa_cfg(sherpa_onnx, seg_model, emb_model, num_speakers)
            if not cfg.validate():
                log("diarize: invalid config, transcript stays unlabelled")
                return []
            turns = _sherpa_diarize(sherpa_onnx, cfg, audio)
            turns = prune_small_clusters(turns, max_speakers=max_speakers)
            log(f"diarize: {len(turns)} turns, "
                f"{len({t['speaker'] for t in turns})} voice(s) in "
                f"{time.time() - started:.1f}s")
            return turns

        pad = 20.0
        windows: list[tuple[float, float]] = []
        pos = 0.0
        while pos < duration - 1.0:
            windows.append((pos, min(duration, pos + chunk)))
            pos += chunk

        embedder = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(emb_model),
                num_threads=max(1, int(CFG["diar_threads"]) // 2)))
        # Per-window labelling with a fixed cluster count would be wrong: a
        # window can hold one voice of a three-voice conversation, so every
        # window runs with the threshold and the global pass does the counting.
        window_cfg = _sherpa_cfg(sherpa_onnx, seg_model, emb_model, -1)
        if not window_cfg.validate():
            log("diarize: invalid config, transcript stays unlabelled")
            return []

        labelled: list[tuple[float, list[dict]]] = []
        items: list[dict] = []
        index: dict[tuple[int, int], int] = {}
        for w_index, (core_start, core_end) in enumerate(windows):
            lo = max(0.0, core_start - pad)
            hi = min(duration, core_end + pad)
            raw = _sherpa_diarize(sherpa_onnx, window_cfg,
                                  audio[int(lo * 16000):int(hi * 16000)])
            core = [{**t, "start": t["start"] + lo, "end": t["end"] + lo}
                    for t in raw]
            core = [t for t in core
                    if core_start - 0.05 <= (t["start"] + t["end"]) / 2 < core_end]
            # Prune inside the window first, with the same rules a short file
            # gets. Without this the embedding pass carries 30-second slivers
            # from every window and the global merge has to sort noise out from
            # voices; a sliver is folded into its neighbour before it can vote.
            core = prune_small_clusters(core, max_speakers=0)
            spans: dict[int, float] = {}
            for turn in core:
                spans[turn["speaker"]] = spans.get(turn["speaker"], 0.0) + max(
                    0.0, turn["end"] - turn["start"])
            for speaker, seconds in spans.items():
                vec = _speaker_embedding(audio, core, speaker, embedder, cap=60.0)
                if vec is None:
                    continue
                index[(w_index, speaker)] = len(items)
                items.append({"emb": vec, "seconds": seconds})
            labelled.append((core_start, core))

        voice_of = _assign_voices(items, float(CFG["diar_merge_similarity"]), num_speakers)
        turns: list[dict] = []
        for w_index, (_, core) in enumerate(labelled):
            for turn in core:
                slot = index.get((w_index, turn["speaker"]))
                if slot is None:
                    continue
                turns.append({**turn, "speaker": voice_of[slot]})
        turns.sort(key=lambda t: t["start"])
        # Share-based pruning was tuned on short clips, where 5% of the file is
        # a few seconds. On an hour-long recording 5% is several minutes, which
        # would fold a real third voice talking for three minutes; give a voice
        # a fixed 45 s floor instead and let the share only bind on short files.
        min_share = max(0.005, min(0.05, 45.0 / max(duration, 1.0)))
        turns = prune_small_clusters(turns, min_share=min_share,
                                     max_speakers=max_speakers)
        log(f"diarize: {duration / 60:.1f} min in {len(windows)} windows, "
            f"{len(turns)} turns, {len({t['speaker'] for t in turns})} voice(s) "
            f"in {time.time() - started:.1f}s")
        return turns
    except Exception as exc:  # noqa: BLE001 - never break an ingest
        log(f"diarize: failed: {exc}")
        return []


def speaker_at(moment: float, turns: list[dict]) -> int | None:
    """The speaker whose turn covers `moment`, else the nearest turn."""
    best = None
    best_gap = None
    for turn in turns:
        if turn["start"] <= moment <= turn["end"]:
            return turn["speaker"]
        gap = min(abs(moment - turn["start"]), abs(moment - turn["end"]))
        if best_gap is None or gap < best_gap:
            best, best_gap = turn["speaker"], gap
    return best


def _smooth_words(words: list[dict], turns: list[dict], min_run: float = 0.25) -> list[dict]:
    """Label words with a speaker, then fold blips shorter than `min_run`.

    Diarization boundaries drift by a few hundred milliseconds, so a single
    word on the wrong side of one produces a one-word speaker turn. Folding
    those into their neighbours keeps the note readable without moving real
    short interjections, which the segmenter already merged.
    """
    for word in words:
        word["speaker"] = speaker_at((word["start"] + word["end"]) / 2, turns)
    runs: list[dict] = []
    for word in words:
        if runs and runs[-1]["speaker"] == word["speaker"]:
            runs[-1]["words"].append(word)
        else:
            runs.append({"speaker": word["speaker"], "words": [word]})
    for i in range(1, len(runs) - 1):
        run = runs[i]
        span = run["words"][-1]["end"] - run["words"][0]["start"]
        if span < min_run:
            run["speaker"] = runs[i - 1]["speaker"]
    return [word for run in runs for word in run["words"]]


def split_by_speaker(segment, turns: list[dict]) -> list[dict]:
    """One whisper segment into speaker-homogeneous pieces.

    Whisper cuts on pauses, and speakers change mid-segment constantly, so the
    words carry the boundaries rather than the segments. A segment that comes
    back without word timings keeps its own span and takes the speaker of its
    midpoint.
    """
    words = [{"start": w.start, "end": w.end, "text": w.word}
             for w in (getattr(segment, "words", None) or [])]
    if not words or not turns:
        mid = (segment.start + segment.end) / 2
        return [{"start": segment.start, "end": segment.end,
                 "text": segment.text, "speaker": speaker_at(mid, turns)}]
    words = _smooth_words(words, turns)
    pieces: list[dict] = []
    cur: list[dict] = []
    for word in words:
        if cur and word["speaker"] != cur[-1]["speaker"]:
            pieces.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                           "text": "".join(w["text"] for w in cur).strip(),
                           "speaker": cur[0]["speaker"]})
            cur = []
        cur.append(word)
    if cur:
        pieces.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                       "text": "".join(w["text"] for w in cur).strip(),
                       "speaker": cur[0]["speaker"]})
    return [p for p in pieces if p["text"]]


def speaker_names(turns: list[dict]) -> dict[int, str]:
    """Map diarization ids to A, B, C ... in order of first appearance."""
    names: dict[int, str] = {}
    for turn in sorted(turns, key=lambda t: t["start"]):
        if turn["speaker"] not in names:
            names[turn["speaker"]] = chr(ord("A") + len(names))
    return names


def render_labelled(out: list[tuple[float, str, str | None]],
                    max_len: int = 700) -> str:
    """Speaker turns as a readable block: a bold name line, then the text.

    One [ts] prefix per dialogue turn rather than per paragraph is what makes a
    15-minute conversation scannable: the eye lands on the speaker, and the
    timestamps stop being the loudest thing on the page. A turn longer than
    max_len starts a new block with its own name line and time instead of
    becoming a wall of text.
    """
    blocks: list[str] = []
    i = 0
    while i < len(out):
        ts, text, spk = out[i]
        i += 1
        while (i < len(out) and out[i][2] == spk
               and len(text) + len(out[i][1]) + 1 <= max_len):
            text = f"{text} {out[i][1]}"
            i += 1
        blocks.append(f"**Speaker {spk}** · {fmt_ts(ts)}\n\n{text}")
    return "\n\n".join(blocks)


def paragraphs(segments: list[dict], min_gap: float = 1.2, max_len: int = 420,
               labelled: bool = False) -> str:
    out: list[tuple[float, str, str | None]] = []
    start = None
    last_end = 0.0
    last_speaker = None
    cur: list[str] = []
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        speaker = seg.get("speaker")
        if start is None:
            start, cur, last_speaker = seg["start"], [text], speaker
        elif (((seg["start"] - last_end) > min_gap
               or sum(len(c) + 1 for c in cur) > max_len)
              or (labelled and speaker != last_speaker)):
            out.append((start, " ".join(cur), last_speaker))
            start, cur, last_speaker = seg["start"], [text], speaker
        else:
            cur.append(text)
        last_end = seg["end"]
    if cur and start is not None:
        out.append((start, " ".join(cur), last_speaker))
    if labelled:
        return render_labelled(out)
    return "\n\n".join(f"[{fmt_ts(t)}] {body}" for t, body, _ in out)



def measure_speech_seconds(audio) -> float | None:
    """How much of the file is speech, by the same VAD faster-whisper uses.

    Measured, not filtered: the number drives the no-speech gate and the
    "mostly non-speech" banner, while transcription itself sees the whole
    file. None means the measurement failed, and the caller falls back to the
    full duration so a broken VAD can never mark a real recording silent.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        spans = get_speech_timestamps(audio, VadOptions())
        return sum(max(0, s["end"] - s["start"]) for s in spans) / 16000
    except Exception as exc:  # noqa: BLE001 - a measurement must not break an ingest
        log(f"vad: speech measurement failed: {exc}")
        return None


class _ShiftedWord:
    """A word whose times were moved onto the file clock."""
    __slots__ = ("start", "end", "word")

    def __init__(self, word, offset: float):
        self.start = word.start + offset
        self.end = word.end + offset
        self.word = word.word


class _ShiftedSegment:
    """A whisper segment transcribed from a slice, on the file clock.

    `split_by_speaker` only reads start, end, text and words, so shifting those
    is enough to keep one code path for a whole file and a sliced one.
    """
    __slots__ = ("start", "end", "text", "words")

    def __init__(self, segment, offset: float):
        self.start = segment.start + offset
        self.end = segment.end + offset
        self.text = segment.text
        self.words = [_ShiftedWord(w, offset) for w in (getattr(segment, "words", None) or [])]


def transcribe_file(model, path: Path) -> dict:
    audio = decode_audio(path)
    duration = len(audio) / 16000
    want_diar = bool(CFG["diarize"]) and duration >= 20
    kwargs = dict(
        beam_size=CFG["beam_size"],
        vad_filter=bool(CFG["vad"]),
        condition_on_previous_text=False,
        # Word timings are what let a speaker change land anywhere inside a
        # whisper segment instead of only on a pause. They are the diarization
        # cost and nothing else wants them, so they follow that switch.
        word_timestamps=want_diar,
    )
    if CFG["language"]:
        kwargs["language"] = CFG["language"]
    if CFG["initial_prompt"]:
        kwargs["initial_prompt"] = CFG["initial_prompt"]
    speech = measure_speech_seconds(audio)
    turns = diarize_audio(audio) if want_diar else []
    names = speaker_names(turns)
    # Memory, not quality: a two-hour file pushed this process to 4 GB, most of
    # it held by the recognizer while it walked the whole array. Slices keep the
    # recognizer's working set flat; times are shifted back onto the file clock
    # so the note, the word labeller and the diarizer all speak the same
    # coordinates.
    limit = float(CFG["transcribe_chunk_seconds"])
    segs: list[dict] = []
    info = None
    offset = 0.0
    while offset < duration:
        end = min(duration, offset + limit)
        piece = audio[int(offset * 16000):int(end * 16000)]
        call = dict(kwargs)
        if info is not None and not CFG["language"]:
            # Detect once. Letting every slice re-detect its own language costs
            # an encode pass each and can disagree at a musical boundary.
            call["language"] = info.language
        segments, this_info = model.transcribe(piece, **call)
        if info is None:
            info = this_info
        for raw in segments:
            s = _ShiftedSegment(raw, offset) if offset else raw
            if turns:
                for piece_out in split_by_speaker(s, turns):
                    name = piece_out.get("speaker")
                    piece_out["speaker"] = names.get(name) if name is not None else None
                    segs.append(piece_out)
            else:
                segs.append({"start": s.start, "end": s.end, "text": s.text})
        offset = end
    if info is None:
        raise RuntimeError("transcriber returned nothing")
    return {
        "segments": segs,
        "duration": duration,
        # How many voices the diarizer found, not how many are labelled: the
        # note format only changes above diar_min_speakers.
        "voices": len(names),
        # Speech seconds come from the VAD measurement, not from
        # info.duration_after_vad: with vad_filter off the latter is the whole
        # file, and the gap between speech and duration is what tells a
        # mostly-music recording from a voice note.
        "speech_seconds": speech if speech is not None else duration,
        "language": info.language,
        "language_probability": info.language_probability,
        "model_speech_seconds": getattr(info, "duration_after_vad", None),
    }



def frontmatter(**fields) -> str:
    lines = ["---"]
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {quote(item)}")
        elif isinstance(value, (int, float)):
            lines.append(f"{key}: {value}")
        else:
            lines.append(f"{key}: {quote(str(value))}")
    lines.append("---")
    return "\n".join(lines)


def quote(value: str) -> str:
    if value != value.strip() or ": " in value or value.startswith(("[", "{", "*", "&", "!", "|", ">", "@", "`", "#", "%")):
        return '"' + value.replace('"', '\\"') + '"'
    return value


def write_raw_note(row, result: dict, body: str) -> Path:
    raw_dir = Path(CFG["vault"]) / CFG["transcripts_subdir"] / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(row["name"]).stem
    note = raw_dir / f"{stem}.md"
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    recorded = row["recorded_date"] or now[:10]
    dur = fmt_duration(result["duration"])
    title = stem
    speech = result["speech_seconds"] or 0.0
    total = result["duration"] or 0.0
    meta = f"> {dur} · recorded {recorded} · audio `{row['audio_path']}`"
    voices = result.get("voices") or 0
    if voices >= int(CFG["diar_min_speakers"]):
        letters = ", ".join(chr(ord("A") + i) for i in range(voices))
        meta += (f"\n>\n> _Speaker labels {letters} come from voice clustering, "
                 f"not from names. The note says who is who only where the "
                 f"recording itself does._")
    # Say when a file is mostly non-speech, so a 5-minute note that reads like
    # one line explains itself. With vad off the rest was still transcribed, so
    # the wording says what was measured rather than what was filtered.
    if total > 30 and speech < total * 0.25:
        meta += (f"\n>\n> _Mostly non-speech audio: {fmt_duration(speech)} of speech "
                 f"detected in {dur}. Singing, music and noise are transcribed "
                 f"as heard, so expect lyrics and fragments from them._")
    description = f"Voice recording transcript, {dur}, recorded {recorded}"
    text = "\n".join([
        frontmatter(
            title=title,
            status="active",
            category=CFG["transcripts_subdir"],
            created=f"{recorded} 00:00",
            updated=now,
            description=description,
            generated="process/recorder-ingest",
            generated_at=now,
            recorded=recorded,
            duration=dur,
            language=result["language"],
            speakers=voices or None,
            resource=f"file://{row['audio_path']}",
            sources=[f"{row_source_label(row)} • {row['name']}"],
        ),
        "",
        f"# {title}",
        "",
        meta,
        "",
        body,
        "",
        # Inline tags, not frontmatter tags: the vault's smart-autocorrect
        # plugin (syncFrontmatterTags) rewrites the frontmatter `tags` field
        # from the inline #tags in the body, and deletes it when there are
        # none. Writing them inline is what makes the plugin produce the
        # frontmatter field itself.
        f"#{CFG['tag_note']} #{CFG['tag_voice']}",
        "",
    ])
    note.write_text(text)
    return note


NO_SPEECH_MARKER = "_(no speech detected in this recording)_"


def echoes_initial_prompt(body: str) -> bool:
    """True when a near-silent file made whisper recite the initial prompt.

    Without VAD there is nothing to stop whisper from decoding a quiet file as
    the prompt it was given, which is how an 8 second silence became a note
    reciting the configured name, employer and exam names back as if she had
    said them. Compare word sets, since punctuation and case do not survive the
    trip.
    """
    prompt = str(CFG.get("initial_prompt") or "")
    words = [w for w in re.findall(r"[a-z0-9]+", body.lower()) if len(w) > 2]
    if not words or not prompt:
        return False
    pw = set(re.findall(r"[a-z0-9]+", prompt.lower()))
    return sum(1 for w in words if w in pw) / len(words) > 0.8


def transcribe_phase(redo_all: bool = False, limit: int | None = None,
                     confirmed: bool = False, only: str | None = None) -> int:
    conn = db()
    if only:
        # One recording by stem, for a targeted re-run. Implies redo: the point
        # of naming a file is to reprocess it even though it is already done.
        rows = conn.execute(
            "SELECT * FROM recordings WHERE audio_path IS NOT NULL "
            "AND (name LIKE ? OR name LIKE ?) ORDER BY name",
            (f"{only}.%", f"{only}%")).fetchall()
        if not rows:
            log(f"transcribe: no recording matching {only!r}")
            return 0
        redo_all = True
    else:
        where = "audio_path IS NOT NULL" + ("" if redo_all else " AND transcribed_at IS NULL")
        rows = conn.execute(f"SELECT * FROM recordings WHERE {where} ORDER BY name").fetchall()
        if not rows:
            log("transcribe: nothing pending")
            return 0
    if limit:
        rows = rows[:limit]
    if redo_all and not confirmed:
        refuse_all("transcribe", len(rows), sum(r["duration"] or 0 for r in rows))
        return 0

    log(f"transcribe: {len(rows)} file(s) pending")
    from faster_whisper import WhisperModel

    started = time.time()
    model = WhisperModel(CFG["model"], device="cuda", compute_type=CFG["compute_type"], cpu_threads=2)
    log(f"transcribe: model loaded in {time.time() - started:.1f}s")
    pending_audio = sum(r["duration"] or 0 for r in rows)
    desktop_notify(f"Transcribing {plural(len(rows), 'recording')}",
                   f"{fmt_duration(pending_audio)} of audio on the GPU",
                   progress=True)

    done = 0
    for row in rows:
        path = Path(row["audio_path"])
        if not path.exists():
            conn.execute("UPDATE recordings SET error=? WHERE sha256=?", ("audio file missing", row["sha256"]))
            conn.commit()
            continue
        try:
            t0 = time.time()
            result = transcribe_file(model, path)
            labelled = (bool(result.get("voices")) and CFG["diarize"]
                        and result["voices"] >= int(CFG["diar_min_speakers"]))
            body = paragraphs(result["segments"], labelled=labelled)
            gated = (result["speech_seconds"] < CFG["min_speech_seconds"]
                     or not body or echoes_initial_prompt(body))
            if gated:
                # No note for silence. The audio is kept in ~/Recordings and the
                # row records that the decision was made, which is what lets the
                # device copy be cleared; a note saying "no speech detected"
                # only clutters the transcript folder.
                conn.execute(
                    """UPDATE recordings SET transcribed_at=?, note_path=NULL, duration=?,
                       language=?, speech_seconds=?, transcript=?, no_speech_at=?, error=NULL
                       WHERE sha256=?""",
                    (datetime.now().strftime("%Y-%m-%d %H:%M"), result["duration"],
                     result["language"], result["speech_seconds"], NO_SPEECH_MARKER,
                     datetime.now().strftime("%Y-%m-%d %H:%M"), row["sha256"]),
                )
                conn.commit()
                done += 1
                log(f"transcribe: {row['name']} {fmt_duration(result['duration'])} "
                    f"speech={result['speech_seconds']:.1f}s -> no note, audio kept")
                continue
            note = write_raw_note(row, result, body)
            conn.execute(
                """UPDATE recordings SET transcribed_at=?, note_path=?, duration=?,
                   language=?, speech_seconds=?, speakers=?, transcript=?,
                   no_speech_at=NULL, error=NULL
                   WHERE sha256=?""",
                (datetime.now().strftime("%Y-%m-%d %H:%M"), str(note), result["duration"],
                 result["language"], result["speech_seconds"], result.get("voices") or 0,
                 body, row["sha256"]),
            )
            conn.commit()
            done += 1
            rtf = (time.time() - t0) / max(result["duration"], 0.001)
            log(f"transcribe: {row['name']} {fmt_duration(result['duration'])} "
                f"lang={result['language']} rtf={rtf:.3f} "
                f"voices={result.get('voices') or 0} -> {note.name}")
        except Exception as exc:  # keep going; one bad file must not stop the batch
            conn.execute("UPDATE recordings SET error=? WHERE sha256=?", (str(exc)[:300], row["sha256"]))
            conn.commit()
            log(f"transcribe: FAILED {row['name']}: {exc}")
    log(f"transcribe: {done}/{len(rows)} done in {fmt_duration(time.time() - started)}")
    desktop_notify(f"Transcribed {plural(done, 'recording')}",
                   f"took {fmt_duration(time.time() - started)}", progress=True)
    return done


# --------------------------------------------------------------------------
# phase 3: summarize
# --------------------------------------------------------------------------

SUMMARY_SYSTEM = """You summarize voice-note transcripts for a personal Obsidian vault.
Rules:
- Be neutral, factual and concrete. Never moralize, never editorialize, never pathologize.
- Treat medical, psychiatric and relationship content plainly and only as it appears.
- Do not invent names, dates, amounts or decisions. If something is unclear, say so.
- Write in the third person about the speaker as "she" unless the transcript says otherwise.
- The recording is often a conversation between two or more people. Some
  transcripts label turns as "Speaker A:", "Speaker B:" and so on. Those labels
  are clusters of voices, not names: never treat a label as a person's name, and
  never assume A is her or that A spoke first in any meaningful sense. Use the
  labels to attribute a quote to the right cluster, and use the content to work
  out who each cluster is when the recording makes it clear.
- Recordings often open with a preamble saying who is talking or who the
  recording is for; when it does, use it to fix the attribution.
- Never assert who said or owns something when the transcript does not make it
  clear. Write "the speaker is not identified" rather than guessing. A confident
  wrong "she told the other person" is worse than an admitted gap, because
  downstream steps trust this summary.
- A second person telling her to do something is an action item for HER, not for
  them. "You need to ..." aimed at her is hers.
- No preamble, no closing offer of help, no meta commentary about being an AI."""

SUMMARY_INSTRUCTION = """Summarize the transcript below.

Output exactly this shape, nothing before it:

TITLE: <a specific human title for this recording, under 60 characters, no colon, no quotes, no slash, describes the actual content>
DESCRIPTION: <one line, under 80 characters, no colon-space, describes the recording>
KIND: <exactly one of: call, conversation, dictation, class, media>

## Summary
<2-4 sentences. If more than one person speaks, say who is who when the
recording makes it clear, and say the speakers are unidentified when it does not.
When the transcript carries Speaker A/B labels, name what each label is to the
people in it if the content shows it, and keep that mapping consistent across
the whole note.>

## Key points
<ONLY what the summary above does not already say: exact dates, numbers,
names, providers, quotes worth keeping, and the facts a later reader would
need. Never restate a sentence the summary already made.>

## Decisions
<What was actually decided or agreed, by whom.>

## Action items
<Each one: the action, who has to do it, and the few words from the transcript
that show who. Use "unclear" for the owner when the transcript does not settle
it, and never assign an owner by guessing. Actions that someone asks of her are
hers.>

## Open questions
<An unresolved thing that matters>

Omit any section whose content would be empty. Never write "None stated",
"None", "N/A" or a placeholder bullet, and never keep a heading you have
nothing to put under. A five-section, two-section or one-section note is
correct when that is all there is.

Do not write a section for names or things mentioned: useful names belong in
Key points, everything else does not belong in the note.

Inline #tags belong at the very end of the body. Do not write frontmatter.

Transcript:
---
"""


def read_env_key(path: Path, key: str) -> str | None:
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def read_note_body(note: Path, attempts: int = 4) -> str:
    """Read a note's body, tolerating the vault plugin's rewrite window.

    `smart-autocorrect` rewrites a note seconds after it changes, and a read
    that lands inside that rewrite comes back empty. Retry briefly instead of
    believing an empty note. The state database's stored transcript is the
    preferred source; this is the fallback.
    """
    body = ""
    for _ in range(attempts):
        body = strip_frontmatter(note.read_text())
        if len(body.strip()) > 20:
            return body
        time.sleep(1.5)
    return body


def fireworks_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY") or read_env_key(
        Path(CFG["fireworks_env_file"]), "FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("no FIREWORKS_API_KEY found")
    return key


def fireworks_chat(messages: list[dict], max_tokens: int, label: str,
                   temperature: float = 0.2, timeout: int = 300,
                   reasoning_effort: str | None = None,
                   attempts: int = 3, model: str | None = None) -> str:
    """One chat completion against the configured router.

    The model behind this router reasons before it answers, and `max_tokens`
    covers the reasoning too. Two things follow, both measured on real
    recordings rather than guessed:

    - Cap the effort. `reasoning_effort: "low"` answered in 19s using ~3k
      reasoning tokens; medium and the unset default both spent the entire 8k
      budget thinking and returned empty content after 150s. The budget caps
      the reasoning, so raising it makes this worse, not better: 16k produced
      16k of reasoning and then needed 32k.
    - Retry the same request rather than escalating it. This router is not
      deterministic and the same prompt that answers in 19s one minute can blow
      the budget the next, so an empty reply is a coin flip, not a signal.

    `model` overrides the configured summarizer model. Callers doing structured
    extraction should pass one that does not reason its way past the budget.
    """
    key = fireworks_key()
    content = ""
    for attempt in range(1, max(1, attempts) + 1):
        payload = {
            "model": model or CFG["summary_model"],
            "temperature": temperature,
            "max_tokens": int(max_tokens),
            "messages": messages,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        req = urllib.request.Request(
            CFG["summary_base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        choice = data["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        usage = data.get("usage", {})
        log(f"{label}: api attempt {attempt}/{attempts} budget={max_tokens} "
            f"effort={reasoning_effort} finish={choice.get('finish_reason')} "
            f"tokens={usage.get('completion_tokens')} "
            f"reasoning={usage.get('completion_tokens_details', {}).get('reasoning_tokens')} "
            f"content={len(content)}c")
        if content:
            break
    return content


def call_summary_api(transcript: str) -> tuple[str, str, str, str]:
    """Ask the configured model for the header lines plus a markdown summary.

    The model behind this router is a reasoning model: it can spend the whole
    token budget on reasoning and return an empty `content`. So the budget
    starts generous and doubles once if the answer comes back empty.
    """
    key = os.environ.get("FIREWORKS_API_KEY") or read_env_key(
        Path(CFG["fireworks_env_file"]), "FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("no FIREWORKS_API_KEY found")
    if len(transcript) > 120_000:
        transcript = transcript[:120_000] + "\n\n[...transcript truncated...]"

    budget = int(CFG["summary_max_tokens"])
    content = ""
    for attempt in range(2):
        payload = {
            "model": CFG["summary_model"],
            "temperature": 0.2,
            "max_tokens": budget,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_INSTRUCTION + transcript + "\n---"},
            ],
        }
        req = urllib.request.Request(
            CFG["summary_base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
        choice = data["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        usage = data.get("usage", {})
        log(f"summarize: api attempt {attempt + 1} budget={budget} "
            f"finish={choice.get('finish_reason')} tokens={usage.get('completion_tokens')} "
            f"reasoning={usage.get('completion_tokens_details', {}).get('reasoning_tokens')}")
        if content:
            break
        budget *= 2
    if not content:
        raise RuntimeError("model returned empty content at both token budgets")

    title = ""
    description = "Voice note transcript summary"
    kind = ""
    for line in content.splitlines()[:6]:
        if line.upper().startswith("TITLE:") and not title:
            title = line.split(":", 1)[1].strip().strip('"')
        elif line.upper().startswith("DESCRIPTION:") and description == "Voice note transcript summary":
            description = line.split(":", 1)[1].strip().strip('"')[:79] or description
        elif line.upper().startswith("KIND:") and not kind:
            kind = line.split(":", 1)[1].strip().lower()
    # Drop the header lines from the body.
    body_lines = []
    for line in content.splitlines():
        upper = line.upper()
        if (upper.startswith("TITLE:") or upper.startswith("DESCRIPTION:")
                or upper.startswith("KIND:")):
            continue
        body_lines.append(line)
    content = "\n".join(body_lines).lstrip("\n")
    return title, description, kind, content


def safe_title(title: str, fallback: str) -> str:
    """Turn a model-written title into a filesystem- and wikilink-safe name."""
    name = re.sub(r"\s+", " ", (title or "").strip())
    name = name.replace("•", "-").replace("—", "-")
    for char in '\\/:*?"<>|#[]^{}':
        name = name.replace(char, "")
    name = name.strip(" .-_")
    if len(name) > 70:
        cut = name[:70]
        name = cut[:cut.rfind(" ")].strip(" .-_") if " " in cut else cut
    return name or fallback


def write_summary_note(row, title: str, description: str, kind: str, body: str) -> Path:
    sum_dir = Path(CFG["vault"]) / CFG["transcripts_subdir"] / "summarized"
    sum_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(row["name"]).stem
    base = safe_title(title, stem)
    # The recording date stays as a prefix so content-named summaries still
    # sort in the order they were recorded. Set summary_name_prefix = "none"
    # in the config for bare content names.
    if CFG.get("summary_name_prefix", "date") == "date" and row["recorded_date"]:
        base = f"{row['recorded_date']} {base}"
    previous = row["summary_path"] if "summary_path" in row.keys() else None
    note = sum_dir / f"{base}.md"
    n = 2
    while note.exists() and str(note) != (previous or ""):
        note = sum_dir / f"{base} ({n}).md"
        n += 1
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    recorded = row["recorded_date"] or now[:10]
    text = "\n".join([
        frontmatter(
            title=note.stem,
            status="active",
            category=CFG["transcripts_subdir"],
            created=f"{recorded} 00:00",
            updated=now,
            description=description,
            generated=f"api/{CFG['summary_model'].rsplit('/', 1)[-1]}",
            kind=(kind or None),
            generated_at=now,
            recorded=recorded,
            duration=fmt_duration(row["duration"]),
            related=[f"[[{stem}]]"],
            sources=[f"Transcript note • [[{stem}]]"],
        ),
        "",
        f"# {note.stem}",
        "",
        f"> from [[{stem}]] · {fmt_duration(row['duration'])} · recorded {recorded}",
        "",
        body,
        "",
        f"#{CFG['tag_note']} #{CFG['tag_voice']} #{CFG['tag_summary']}",
        "",
    ])
    note.write_text(text)
    for stale in prune_stale_summaries(sum_dir, stem, note):
        log(f"summarize: removed stale summary {stale.name}")
    if previous and Path(previous) != note and Path(previous).exists():
        Path(previous).unlink()
        log(f"summarize: removed the previous name {Path(previous).name}")
    return note


def prune_stale_summaries(sum_dir: Path, stem: str, keep: Path) -> list[Path]:
    """Remove older summary notes for the same recording.

    A summary's name comes from the model, so re-running can land on slightly
    different wording and strand the previous file. Anything in the folder
    whose header links back to this recording's raw note, and that is not the
    file just written, is a stale copy of it.
    """
    marker = f"[[{stem}]]"
    removed: list[Path] = []
    for path in sorted(sum_dir.glob("*.md")):
        if path == keep or path.name == "index.md":
            continue
        try:
            head = path.read_text()[:1500]
        except OSError:
            continue
        if marker in head:
            try:
                path.unlink()
                removed.append(path)
            except OSError as exc:
                log(f"summarize: could not remove stale {path.name}: {exc}")
    return removed


def link_raw_note(raw_path: Path, summary_stem: str) -> None:
    """Point the raw transcript note at its summary.

    Without this the summary is only reachable by browsing the folder: nothing
    links to it, so LINT reports it as an orphan. Replaces an existing
    `related` block, because a re-summarize can rename the target.
    """
    if not raw_path.exists():
        return
    text = raw_path.read_text()
    if not text.startswith("---"):
        return
    end = text.find("\n---", 3)
    if end == -1:
        return
    head, tail = text[:end], text[end:]

    kept: list[str] = []
    lines = head.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("related:"):
            i += 1
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                i += 1
            continue
        kept.append(lines[i])
        i += 1
    kept += ["related:", f'  - "[[{summary_stem}]]"']
    raw_path.write_text("\n".join(kept) + tail)


def refuse_all(name: str, count: int, audio_seconds: float) -> None:
    """Say what a --all redo would cost, and change nothing.

    Every one of these phases makes a model call per recording, so a --all run
    over a full archive is a budget event, not a convenience. It has to be
    asked for twice, and --limit caps how many go through in one run.
    """
    print(f"{name} --all would reprocess {count} recording(s), "
          f"{fmt_duration(audio_seconds)} of audio, one model call each.")
    print("Nothing was changed.")
    print("Re-run with --yes to do it, or add --limit N to cap the run.")
    log(f"{name}: --all refused, confirmed=false, {count} recording(s) projected")


def summarize_phase(redo_all: bool = False, limit: int | None = None,
                    confirmed: bool = False) -> int:
    if not CFG["summarize"]:
        log("summarize: disabled")
        return 0
    conn = db()
    where = ("note_path IS NOT NULL AND speech_seconds IS NOT NULL "
             + ("" if redo_all else " AND summarized_at IS NULL"))
    rows = conn.execute(f"SELECT * FROM recordings WHERE {where} ORDER BY name").fetchall()
    if not rows:
        log("summarize: nothing pending")
        return 0
    if limit:
        rows = rows[:limit]
    if redo_all and not confirmed:
        refuse_all("summarize", len(rows), sum(r["duration"] or 0 for r in rows))
        return 0
    done = 0
    for row in rows:
        note = Path(row["note_path"]) if row["note_path"] else None
        if not note or not note.exists():
            continue
        if ((row["speech_seconds"] or 0) < CFG["min_speech_seconds"]
                or NO_SPEECH_MARKER in (row["transcript"] or "")):
            # There is nothing to summarize. Skipping on a --all too: it is how
            # twelve notes reading "no speech detected" collected six sections
            # of empty headings each, which is noise in the folder she browses.
            log(f"summarize: {row['name']} has no speech, skipped")
            conn.execute("UPDATE recordings SET summarized_at=? WHERE sha256=?",
                         (datetime.now().strftime("%Y-%m-%d %H:%M"), row["sha256"]))
            conn.commit()
            continue
        try:
            source = (row["transcript"] or "").strip() or read_note_body(note)
            title, description, kind, body = call_summary_api(source)
            out = write_summary_note(row, title, description, kind, body)
            link_raw_note(note, out.stem)
            conn.execute("UPDATE recordings SET summary_path=?, summarized_at=?, error=NULL WHERE sha256=?",
                         (str(out), datetime.now().strftime("%Y-%m-%d %H:%M"), row["sha256"]))
            conn.commit()
            done += 1
            log(f"summarize: {row['name']} -> {out.name}")
        except Exception as exc:
            log(f"summarize: FAILED {row['name']}: {exc}")
    log(f"summarize: {done}/{len(rows)} done")
    if done:
        desktop_notify(f"Summarized {plural(done, 'recording')}",
                       "notes written into Transcripts/summarized", progress=True)
    return done


# --------------------------------------------------------------------------
# phase 4: action items -> todo note
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# phase 4a: action items, one API call
# --------------------------------------------------------------------------

TODO_API_SYSTEM = """You maintain one person's task list from her voice recordings.

Rules:
- Be neutral, factual and concrete. Never moralize, never editorialize, never
  pathologize.
- Treat medical, psychiatric, relationship and sexual content plainly, exactly
  as it appears. It is her list, and filtering it is not your job.
- Never invent a task, a date, a name or an amount the recording does not contain.
- Output JSON only. No prose, no markdown fences, no commentary."""

TODO_API_INSTRUCTION = """Below is {subject}'s task list, then a recording of hers.

Add the action items from this recording that concern HER.

The recording is often a conversation and the transcript does not label who is
speaking. It may open with a preamble saying who is talking; if so, that settles
the attribution. Otherwise, a second person saying "you need to ..." is usually
talking to her, and those are her items, not theirs.

Include an item when:
- {subject} is the one who has to act, whoever is speaking.
- Someone in the recording asks her to do something.
- She says she is doing it too, even if she also assigns it to someone else.
- She has to chase someone who was supposed to act and might not.

Leave out what has nothing to do with her: what a scheduler, surgeon or provider
will do for her, and an errand two other people arrange between themselves.

Her list already has items. Never repeat one in any wording, including as a
subtask of an existing item. Match on the action, not the wording: "check in
periodically to make sure X isnt going crazy" and "make sure X isnt going crazy"
are the same item. If an existing item only needs a date or a detail from this
recording, put that in "updates" instead of adding a new item.

A chase is its own item. When she has to follow up with someone who was
supposed to act and might not, that is a new item with its own checkbox, not a
clause appended to an existing line. Measured without this rule, the chase was
emitted once in four runs, because the model treats it as a detail of the task
it belongs to.

Never add an item for something a provider said they would check, verify or
handle. "We'll verify that" and "I'll call the office" are his work, even when
insurance or a referral is the subject. Measured without this rule, a
CareOregon verification item appeared in four runs out of four, on a call where
the receptionist had already said he would verify it himself.

The summary labels each action item with the person who owns it, in the form
"<action> — the instructor; \"I'll probably send out a reminder to folks.\""
When it names anyone other than her, that item is theirs and does not belong on
her list, unless the transcript plainly shows she is the one acting. Another
speaker saying "I'll ..." is a commitment by that person, not a task for her,
even when it concerns her schedule or her class. Measured without this rule,
"send a reminder email that there is no class Thursday and Friday" was added to
her list from a recording where the instructor had said he would send it.

For the same reason, an announcement she only needs to hear is not a task. A
shortened week, a room change, an office closing: she has to know, not act, so
nothing goes on the list unless the summary names a step that is hers.

Keep each request as its own item. Two things she was asked to do are two items,
not one line joined with "and": merging them loses the ability to tick them off
separately.

Sections that exist: {sections}

Reply with JSON only, exactly this shape:

{{"items": [{{"section": "<one of the sections above>", "text": "<lowercase terse text, no trailing period>", "date": "<YYYY-MM-DD or null>", "priority": "<highest|high|null>", "subtasks": ["<optional subtask>"]}}], "updates": [{{"existing": "<text of the existing line, without the checkbox>", "append": "<what to add to that line>"}}]}}

Use "date" only when the recording gives a real date, and resolve relative dates
such as "Monday" against the recording date below. Use "priority" only for a
genuine deadline or urgency. If nothing concerns her reply
{{"items": [], "updates": []}}.

--- her task list ---
{todo}
--- end task list ---

Recording date: {recorded} ({weekday})
Today is: {today}

--- summary of the recording ---
{summary}
--- end summary ---

--- verbatim transcript ---
{transcript}
--- end transcript ---
"""

TODO_ITEM_RE = re.compile(r"^\s*- \[[ x]\]\s*(.+?)\s*$")
TODO_HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*$")
# The Tasks plugin markers, with their optional date, stripped before comparing.
TODO_MARKER_RE = re.compile(r"\s*[📅⏫🔺✅]\s*\d{4}-\d{2}-\d{2}?|\s*[📅⏫🔺✅]")
# Where an item goes when the model names a section that does not exist.
TODO_CATCHALL = ("personal and errands", "general", "other", "medical and disability")


def item_key(text: str) -> str:
    """Comparison key for a task, so a reworded or re-marked line still matches.

    Strips the checkbox, the Tasks markers and their dates, the highlight
    markers and trailing punctuation, then lowercases and collapses whitespace.
    """
    t = TODO_ITEM_RE.match(text)
    if t:
        text = t.group(1)
    t = TODO_MARKER_RE.sub(" ", text)
    t = t.lower().replace("==", "")
    t = re.sub(r"[\s\u00a0]+", " ", t)
    t = re.sub(r"[\s!?.,;:]+$", "", t)
    return t.strip()


def todo_sections(lines: list[str]) -> list[str]:
    """The `## ` section names of the task area, in file order.

    The task area ends at the second H1, so a reference block's own `## `
    heading is never offered as somewhere to file a task.
    """
    stop = len(lines)
    h1s = [i for i, line in enumerate(lines) if line.startswith("# ")]
    if len(h1s) > 1:
        stop = h1s[1]
    return [line[3:].strip() for line in lines[:stop] if line.startswith("## ")]


def fallback_section(sections: list[str]) -> str:
    """A safe home for an item whose named section does not exist."""
    for name in TODO_CATCHALL:
        if name in sections:
            return name
    usable = [s for s in sections if s.strip().lower() != "done"]
    return usable[-1] if usable else sections[-1]


def parse_todo_json(content: str) -> dict:
    """Pull the JSON object out of a reply that may be fenced or chatty."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError(f"no JSON object in the reply: {text[:200]!r}")


def render_todo_item(item: dict) -> list[str]:
    text = str(item.get("text") or "").strip().rstrip(".")
    if not text:
        return []
    date = str(item.get("date") or "").strip()
    priority = str(item.get("priority") or "").strip().lower()
    marker = {"highest": " 🔺", "high": " ⏫"}.get(priority, "")
    date_bit = f" 📅 {date}" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else ""
    lines = [f"- [ ] {text}{date_bit}{marker}"]
    for sub in item.get("subtasks") or []:
        sub = str(sub).strip().rstrip(".")
        if sub:
            lines.append(f"\t- [ ] {sub}")
    return lines


def apply_todo_json(todo_path: Path, payload: dict) -> list[str]:
    """Insert the model's items into the todo note, in place.

    Grouped by section and inserted bottom-up so earlier insertions cannot
    shift the line numbers of later ones. Returns the texts actually added, for
    the log and the digest.
    """
    lines = todo_path.read_text().splitlines()
    sections = todo_sections(lines)
    if not sections:
        raise RuntimeError(f"no '## ' sections found in {todo_path}")

    existing = {item_key(m.group(1))
                for m in (TODO_ITEM_RE.match(line) for line in lines) if m}

    grouped: dict[str, list[str]] = {}
    added: list[str] = []
    for item in payload.get("items") or []:
        if not isinstance(item, dict):
            continue
        section = str(item.get("section") or "").strip()
        if section not in sections:
            section = fallback_section(sections)
            log(f"todo: unknown section, filing under {section!r}")
        rendered = render_todo_item(item)
        if not rendered:
            continue
        key = item_key(str(item.get("text") or ""))
        if not key or key in existing:
            log(f"todo: already there, skipped: {rendered[0][:80]}")
            continue
        existing.add(key)
        grouped.setdefault(section, []).extend(rendered)
        added.append(item.get("text", "").strip())

    # "updates" appends a detail to an existing line rather than adding a
    # near-duplicate one. The append has to be idempotent: `todo --only` and
    # `todo --all` re-run this, and an unguarded append turned
    # "follow up on the sleep appointment" into a line that grew a new clause
    # on every pass.
    for update in payload.get("updates") or []:
        if not isinstance(update, dict):
            continue
        target = item_key(str(update.get("existing") or ""))
        extra = str(update.get("append") or "").strip()
        if not target or not extra:
            continue
        for i, line in enumerate(lines):
            m = TODO_ITEM_RE.match(line)
            if m and item_key(m.group(1)) == target:
                if item_key(extra) and item_key(extra) in item_key(m.group(1)):
                    log(f"todo: update already on the line, skipped: {extra[:60]}")
                    break
                lines[i] = f"{line.rstrip()} {extra}"
                log(f"todo: updated existing item with {extra[:60]}")
                break

    for section in sorted(grouped, key=lambda s: _section_start(lines, s), reverse=True):
        start = _section_start(lines, section)
        end = len(lines)
        for i in range(start + 1, len(lines)):
            if lines[i].startswith("## ") or lines[i].startswith("# "):
                end = i
                break
        insert_at = end
        while insert_at > start + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        lines[insert_at:insert_at] = grouped[section]

    text = "\n".join(lines)
    text = re.sub(r"^(updated:).*$", f"\\1 {datetime.now():%Y-%m-%d %H:%M}",
                  text, count=1, flags=re.M)
    if not text.endswith("\n"):
        text += "\n"
    todo_path.write_text(text)
    return added


def _section_start(lines: list[str], section: str) -> int:
    for i, line in enumerate(lines):
        if line.strip() == f"## {section}":
            return i
    return 0


def call_todo_api(row, summary: Path) -> tuple[list[str], dict]:
    """One API call in place of the agent run. Returns (added, payload)."""
    todo_path = todo_note_path()
    todo_text = todo_path.read_text()
    lines = todo_text.splitlines()
    sections = todo_sections(lines)

    recorded = row["recorded_date"] or "unknown"
    try:
        weekday = datetime.strptime(recorded, "%Y-%m-%d").strftime("%A")
    except ValueError:
        weekday = "unknown"
    try:
        summary_text = strip_frontmatter(summary.read_text()).strip()
    except OSError:
        summary_text = ""
    transcript = (row["transcript"] or "").strip()
    if len(transcript) > TODO_TRANSCRIPT_CHARS:
        transcript = (transcript[:TODO_TRANSCRIPT_CHARS]
                      + "\n[... transcript truncated for length ...]")

    prompt = TODO_API_INSTRUCTION.format(
        todo=todo_text,
        sections=", ".join(f'"{s}"' for s in sections),
        summary=summary_text or "(the summary note could not be read)",
        transcript=transcript or "(no transcript text was captured)",
        recorded=recorded,
        weekday=weekday,
        today=datetime.now().strftime("%Y-%m-%d %A"),
        subject=CFG["subject"],
    )
    content = fireworks_chat(
        [{"role": "system", "content": TODO_API_SYSTEM},
         {"role": "user", "content": prompt}],
        max_tokens=int(CFG["todo_max_tokens"]),
        label="todo",
        reasoning_effort=str(CFG["todo_reasoning"]) or None,
        model=str(CFG["todo_model"]),
    )
    if not content:
        raise RuntimeError("model returned empty content")
    payload = parse_todo_json(content)
    added = apply_todo_json(todo_path, payload)
    return added, payload


# --------------------------------------------------------------------------
# phase 4b: action items, headless agent (fallback)
# --------------------------------------------------------------------------

# Handed to a headless Hermes run, one recording at a time. It gets the file
# tools and the vault's own AGENTS.md (by running with the vault as cwd), so it
# can read the todo note, judge what concerns her, and write in her style.
#
# The summary is embedded rather than linked, and the prompt fences off the rest
# of the vault and the machine. Left open, the agent spent 20 API calls and 4
# minutes reading past transcripts, this pipeline's own source, the skill file
# describing it, and running git and LINT, none of which is its job.
TODO_PROMPT = """A recording from {subject}'s Olympus voice recorder was just \
transcribed and summarized. Everything you need is in this prompt and in her \
todo list.

Recorded: {recorded} ({weekday})
Today is: {today}
Her todo list: {todo_note}

--- summary of the recording ---
{summary}
--- end summary ---

--- verbatim transcript, for checking the summary ---
{transcript}
--- end transcript ---

Add the action items from this recording that concern HER.

The transcript merges whoever was in the room, so "you" and "me" are ambiguous
and the summary's owner labels are only a guess. The transcript is the ground
truth. Read it before deciding, and trust it over the summary when they differ.

Include an item when any of these is true:
- {subject} is the one who has to act, whoever is speaking.
- Someone in the recording asks her to do something. The transcript has no
  speaker labels, so a second person saying "you need to ..." is usually talking
  to her, and those are her items, not theirs.
- She says she is doing it too, even if she also assigns it to someone else.
- She has to chase someone who was supposed to act and might not.

Leave out what has nothing to do with her: something a third party will do for
her (a scheduler who will call, a surgeon who will check a record), or an errand
two other people arrange between themselves. She wants what she has to do, not a
transcript of everything said.

Leave out another speaker's commitment. "I'll send out a reminder", "I'll have to
schedule that", "I'll put it on the board" are that person's tasks, even when the
subject is her class or her schedule. An announcement she only needs to hear, a
short week or a room change, is not a task either: she has to know, not act.

If the recording opens with a preamble naming who is speaking or who it is for,
that settles the attribution: follow it.

How:
1. Read her todo list. That is the only file you need. Open a note it links to
   only if this recording clearly bears on that note.
2. Add each new item under the section it belongs to: "medical and disability",
   "money", "school and work", "personal and errands", or "security".
3. Match the file's existing style exactly:
   - "- [ ] lowercase terse text" with no trailing period
   - a tab-indented "- [ ]" line for a subtask
   - when an item has a date, end the line with "📅 YYYY-MM-DD"; never write the
     date as prose, because her Tasks queries read that field
   - "🔺" or "⏫" only for a genuine priority; "==text==" around a phone number
   - resolve relative dates such as "Monday" against the recording date above
4. Never add an item that is already in the file in any wording, including as a
   subtask of an existing item. If an existing item needs a date or a detail
   from this recording, add that to the existing item rather than a new line.
5. Set the "updated:" timestamp in the todo file's frontmatter to now.
6. Change nothing else. Do not read the summary file, past transcripts, the
   recorder pipeline, or its skills. Do not edit or create any other note. Do
   not run git, and do not run the vault maintenance scripts, the pipeline runs
   those itself after you. Do not send messages.

Then reply with one line per item you added, each starting with "+ " and naming
the section, or reply with exactly "none" if nothing in this recording concerns
her. No preamble, no explanation."""

# Long class recordings produce huge transcripts; bound what goes in the prompt.
TODO_TRANSCRIPT_CHARS = 40000


def todo_note_path() -> Path:
    return Path(str(CFG["todo_note"])).expanduser()


def build_todo_prompt(row, summary: Path) -> str:
    recorded = row["recorded_date"] or "unknown"
    try:
        weekday = datetime.strptime(recorded, "%Y-%m-%d").strftime("%A")
    except ValueError:
        weekday = "unknown"
    try:
        text = strip_frontmatter(summary.read_text()).strip()
    except OSError:
        text = ""
    transcript = (row["transcript"] or "").strip()
    if len(transcript) > TODO_TRANSCRIPT_CHARS:
        transcript = (transcript[:TODO_TRANSCRIPT_CHARS]
                      + "\n[... transcript truncated for length ...]")
    return TODO_PROMPT.format(
        summary=text or "(the summary note could not be read)",
        transcript=transcript or "(no transcript text was captured)",
        recorded=recorded,
        weekday=weekday,
        today=datetime.now().strftime("%Y-%m-%d %A"),
        todo_note=todo_note_path(),
        subject=CFG["subject"],
    )


def run_todo_agent(row, summary: Path) -> tuple[int, str]:
    """One headless Hermes run: read the summary, edit the todo note."""
    STAGING.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".todo-prompt.txt",
                                     dir=STAGING, delete=False) as fh:
        fh.write(build_todo_prompt(row, summary))
        prompt_file = Path(fh.name)
    # The prompt goes in by file: nothing shell-interpreted, so quotes and
    # backticks in a transcript cannot break the call.
    cmd = [
        str(CFG["todo_agent"]), "chat", "-Q", "--oneshot",
        "--source", "recorder-todo",
        "-t", str(CFG["todo_toolsets"]),
        "-s", str(CFG["todo_skills"]),
        "--reasoning", str(CFG["todo_reasoning"]),
        "--max-turns", str(CFG["todo_max_turns"]),
        "--run-budget", str(CFG["todo_run_budget"]),
        "--in", str(Path(CFG["vault"])),
        "--query-file", str(prompt_file),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=CFG["todo_timeout"])
    except subprocess.TimeoutExpired:
        log(f"todo: agent timed out after {CFG['todo_timeout']}s")
        prompt_file.unlink(missing_ok=True)
        return 1, f"timed out after {CFG['todo_timeout']}s"
    finally:
        prompt_file.unlink(missing_ok=True)
    out = (res.stdout or "").strip()
    if res.returncode != 0:
        return res.returncode, ((res.stderr or "").strip() or out)[-300:]
    return 0, out


def parse_todo_additions(output: str) -> list[str]:
    items = []
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("+ "):
            items.append(line[2:].strip())
    return items


def run_todo_extraction(row, summary: Path) -> tuple[bool, list[str], str]:
    """Extract the items for one recording. Returns (ok, item texts, error).

    One API call by default, with the headless agent behind it as a fallback.
    todo_mode = "agent" goes straight to the agent, for the case where the
    extraction needs to go and look something up, which a single call cannot do.
    """
    if str(CFG["todo_mode"]).lower() == "agent":
        rc, out = run_todo_agent(row, summary)
        if rc != 0:
            return False, [], out
        return True, parse_todo_additions(out), ""

    api_error = ""
    try:
        added, _payload = call_todo_api(row, summary)
        return True, added, ""
    except Exception as exc:
        api_error = f"{type(exc).__name__}: {exc}"[:300]
        log(f"todo: api path failed: {api_error}")

    if not CFG["todo_fallback_agent"]:
        return False, [], api_error

    log(f"todo: falling back to the agent for {row['name']}")
    rc, out = run_todo_agent(row, summary)
    if rc != 0:
        return False, [], f"api: {api_error} | agent: {out}"[:300]
    return True, parse_todo_additions(out), ""


def todo_phase(redo_all: bool = False, only: str | None = None,
               limit: int | None = None, confirmed: bool = False) -> list[str]:
    if not CFG["todo_extract"]:
        log("todo: disabled")
        return []
    conn = db()
    rows = conn.execute(
        "SELECT * FROM recordings WHERE summary_path IS NOT NULL ORDER BY name"
    ).fetchall()
    pending = []
    for row in rows:
        if only and Path(row["name"]).stem != only:
            continue
        if row["todo_at"] and not redo_all:
            continue
        summary = Path(row["summary_path"])
        if summary.exists():
            pending.append((row, summary))
    if limit:
        pending = pending[:limit]
    if not pending:
        log("todo: nothing pending")
        return []
    if redo_all and not confirmed:
        refuse_all("todo", len(pending), sum(r["duration"] or 0 for r, _ in pending))
        return []

    added: list[str] = []
    for row, summary in pending:
        log(f"todo: {row['name']} -> {summary.name}")
        # The agent run is the slow step and can take a minute. Without this
        # the desktop goes quiet after "Summarized" and the pass looks hung.
        desktop_notify("Working on your todo list", summary.stem[:90], progress=True)
        ok, items, err = run_todo_extraction(row, summary)
        if not ok:
            log(f"todo: FAILED {row['name']}: {err}")
            conn.execute("UPDATE recordings SET error=? WHERE sha256=?",
                         (f"todo: {err}"[:500], row["sha256"]))
            conn.commit()
            continue
        conn.execute("UPDATE recordings SET todo_at=?, todo_added=?, error=NULL WHERE sha256=?",
                     (datetime.now().strftime("%Y-%m-%d %H:%M"),
                      "\n".join(items), row["sha256"]))
        conn.commit()
        if items:
            for item in items:
                log(f"todo: + {item}")
            added.extend(items)
        else:
            log(f"todo: {row['name']} had nothing that concerns her")
    if added:
        desktop_notify(f"Added {plural(len(added), 'action item')} to your todo list",
                       todo_note_path().name, progress=True)
    else:
        desktop_notify("Nothing for your todo list",
                       "no action items for you in this recording", progress=True)
    return added


# --------------------------------------------------------------------------
# phase 5: vault maintenance
# --------------------------------------------------------------------------

def vault_maintenance() -> None:
    vault = Path(CFG["vault"])
    for script in ("MANIFEST_GENERATOR.sh", "LINT.sh"):
        path = vault / "SCRIPTS" / script
        if not path.exists():
            continue
        res = subprocess.run([str(path)], cwd=str(vault), capture_output=True, text=True)
        tail = (res.stdout or res.stderr).strip().splitlines()
        log(f"vault: {script} exit={res.returncode} {tail[-1] if tail else ''}")
        if script == "LINT.sh" and res.returncode != 0:
            for line in tail:
                if line.startswith("[HARD]"):
                    log(f"vault: {line}")


# --------------------------------------------------------------------------
# phase 6: delete from device
# --------------------------------------------------------------------------

def delete_phase() -> int:
    if not CFG["delete_from_device"]:
        log("delete: disabled")
        return 0
    conn = db()
    # A no-speech recording has no note by design: the row itself carries the
    # decision, and the audio copy plus its hash is the thing that must exist
    # before the card is touched.
    rows = conn.execute(
        """SELECT * FROM recordings
           WHERE deleted_at IS NULL AND audio_path IS NOT NULL
             AND (note_path IS NOT NULL OR no_speech_at IS NOT NULL)
           ORDER BY name"""
    ).fetchall()
    if not rows:
        log("delete: nothing to clear")
        return 0
    dev = device_node()
    if not dev:
        log(f"delete: {len(rows)} file(s) waiting, recorder not attached")
        return 0
    mp = mount_device(dev)
    if not mp:
        log("delete: could not mount the recorder")
        return 0
    deleted = 0
    for row in rows:
        copy = Path(row["audio_path"])
        if not copy.exists() or sha256_of(copy) != row["sha256"]:
            log(f"delete: SKIP {row['name']}, local copy missing or changed")
            continue
        if row["note_path"] and not Path(row["note_path"]).exists():
            log(f"delete: SKIP {row['name']}, transcript note missing")
            continue
        if not row["note_path"] and not row["no_speech_at"]:
            log(f"delete: SKIP {row['name']}, neither a note nor a no-speech marker")
            continue
        target = mp / row["rel_path"]
        if not target.exists():
            conn.execute("UPDATE recordings SET deleted_at=? WHERE sha256=?",
                         (datetime.now().strftime("%Y-%m-%d %H:%M"), row["sha256"]))
            conn.commit()
            continue
        try:
            target.unlink()
            deleted += 1
            conn.execute("UPDATE recordings SET deleted_at=? WHERE sha256=?",
                         (datetime.now().strftime("%Y-%m-%d %H:%M"), row["sha256"]))
            conn.commit()
            log(f"delete: removed {row['rel_path']} from the recorder")
        except OSError as exc:
            log(f"delete: FAILED {row['rel_path']}: {exc}")
    subprocess.run(["/usr/bin/sync"], capture_output=True)
    if not unmount_device(dev):
        log("delete: recorder left mounted")
    else:
        log("delete: recorder unmounted")
    return deleted


# --------------------------------------------------------------------------
# notify
# --------------------------------------------------------------------------

def notify(message: str) -> None:
    """Send the digest as written. No wrapping happens here: the client wraps for
    the screen, and pre-wrapping at a column only produces stunted lines and
    bullets split away from their text."""
    if not CFG["notify"]:
        return
    try:
        res = subprocess.run(
            [str(CFG["hermes_bin"]), "send", "-t", CFG["notify_target"], message],
            capture_output=True, text=True, timeout=90,
        )
        log(f"notify: exit={res.returncode} {(res.stderr or res.stdout).strip()[:200]}")
    except Exception as exc:
        log(f"notify: failed {exc}")


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

# Section names a reply may prefix an item with. Kept in step with the todo
# note: a name missing here means its prefix survives into the phone message.
TODO_SECTIONS = ("other task files", "medical and disability", "money",
                 "school and work", "personal and errands", "security",
                 "general", "done")


def bullet_lines(text: str, emoji: str = "🔹") -> list[str]:
    """One bullet per item, and the emoji is the bullet.

    Earlier versions re-wrapped each item to a 30-column phone width and repeated
    the emoji on every fragment, which turned one thought into four bullets and
    made the message read as a ransom note. The client wraps; this does not.
    """
    items = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    return [f"{emoji} {item}" for item in items]


def digest_item(item: str) -> str:
    """Drop the "section: " prefix the agent reports, since the message already
    groups the items under one header. The separator varies run to run, so accept
    the forms seen in practice."""
    for sep in (": ", " — ", " - ", " – "):
        head, found, rest = item.partition(sep)
        if found and head.strip().lower() in TODO_SECTIONS:
            return rest.strip()
    return item


def build_digest(new_rows, todo_added: list[str], deleted: int) -> str:
    """The SimpleX message for one ingest pass, kept separate so it can be
    rendered without being sent."""
    count = len(new_rows)
    if count:
        lines = [
            "🎙️ RECORDER",
            f"{count} new recording{'s' if count != 1 else ''} pulled off and transcribed.",
        ]
        for row in new_rows[:6]:
            lines.append(f"🔹 {Path(row['name']).stem} {fmt_duration(row['duration'])}")
        if count > 6:
            lines.append(f"🔹 +{count - 6} more")
        if deleted:
            lines.append("✅ cleared from the device")
        elif not CFG["delete_from_device"]:
            lines.append("📄 files left on the device")
        else:
            lines.append("⚠️ device not cleared, will retry")
    else:
        lines = ["🎙️ RECORDER", "follow-up pass, no new recordings."]
    if todo_added:
        lines.append("📌 TODO LIST")
        for item in todo_added[:6]:
            lines.extend(bullet_lines(digest_item(item)))
        if len(todo_added) > 6:
            lines.append(f"🔹 +{len(todo_added) - 6} more")
    return "\n".join(lines)


def ingest_pass() -> None:
    lock = LOCK_FILE.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("ingest: another run holds the lock, skipping")
        return

    started = time.time()
    log("=== ingest pass start ===")
    new_rows = inbox_phase()
    new_rows += copy_phase()
    transcribed = transcribe_phase()
    summarized = summarize_phase()
    todo_added = todo_phase()
    if transcribed or summarized:
        vault_maintenance()
    deleted = delete_phase()
    log(f"=== ingest pass done in {fmt_duration(time.time() - started)}: "
        f"{len(new_rows)} copied, {transcribed} transcribed, {summarized} summarized, "
        f"{len(todo_added)} todo items, {deleted} cleared ===")

    if new_rows or todo_added:
        notify(build_digest(new_rows, todo_added, deleted))

    # The unplug signal. Read the pending count from the database rather than
    # trusting this pass: a failed mount or a delete that skipped a file leaves
    # recordings on the card, and "safe to unplug" would then be a lie.
    pending_clear = db().execute(
        "SELECT COUNT(*) FROM recordings WHERE deleted_at IS NULL AND note_path IS NOT NULL"
    ).fetchone()[0]
    if device_node():
        if pending_clear:
            desktop_notify("Recorder not clear",
                           f"{plural(pending_clear, 'recording')} still on the card, will retry",
                           urgency="critical", icon="media-eject")
        else:
            desktop_notify("Safe to unplug", "card is clear", urgency="critical",
                           icon="media-eject")
    elif new_rows or todo_added or deleted:
        desktop_notify("Done",
                       f"{plural(pending_clear, 'recording')} will clear next time you plug it in"
                       if pending_clear else "recorder not attached")


def watch_loop() -> None:
    folders = ", ".join(CFG["inbox_dirs"]) or "none"
    log(f"watch: starting, polling every {CFG['poll_seconds']}s for "
        f"{CFG['device_label']} and the drop folders ({folders})")
    was_present = False
    last_inbox_try = 0.0
    while True:
        try:
            dev = device_node()
            present = dev is not None
            attached = present and not was_present
            if attached:
                log(f"watch: {CFG['device_label']} attached at {dev}")
            elif was_present and not present:
                log(f"watch: {CFG['device_label']} detached")
            was_present = present

            dropped = inbox_candidates()
            now = time.time()
            if dropped and now - last_inbox_try > 20:
                log(f"watch: {plural(len(dropped), 'audio file')} in the drop folders")
                last_inbox_try = now
                ingest_pass()
            elif attached:
                ingest_pass()
            if present:
                time.sleep(5)
            else:
                time.sleep(CFG["poll_seconds"])
        except Exception as exc:
            log(f"watch: error {exc!r}, continuing")
            time.sleep(10)


def cmd_status() -> None:
    conn = db()
    rows = conn.execute("SELECT * FROM recordings").fetchall()
    print(f"{len(rows)} recordings known")
    stages = {
        "copied": sum(1 for r in rows if r["copied_at"]),
        "transcribed": sum(1 for r in rows if r["transcribed_at"]),
        "summarized": sum(1 for r in rows if r["summarized_at"]),
        "action items pulled": sum(1 for r in rows if r["todo_at"]),
        "no speech, no note": sum(1 for r in rows if r["no_speech_at"]),
        "multi-voice (labelled)": sum(1 for r in rows if (r["speakers"] or 0) >= 2),
        "cleared from device": sum(1 for r in rows if r["deleted_at"]),
        "errors": sum(1 for r in rows if r["error"]),
    }
    for key, value in stages.items():
        print(f"  {key}: {value}")
    total = sum(r["duration"] or 0 for r in rows)
    print(f"  audio on disk: {fmt_duration(total)}")
    print(f"  todo items added: {sum(len((r['todo_added'] or '').splitlines()) for r in rows)}")
    print(f"device: {device_node() or 'not attached'}")
    print(f"audio dir: {CFG['audio_dir']}")
    for folder in CFG["inbox_dirs"]:
        path = Path(folder)
        waiting = [p.name for p in inbox_candidates() if p.parent == path]
        print(f"drop folder: {folder} "
              f"{'missing' if not path.is_dir() else plural(len(waiting), 'file') + ' waiting'}")
        for name in waiting:
            print(f"    {name}")
    print(f"vault: {Path(CFG['vault']) / CFG['transcripts_subdir']}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="recorder", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("watch")
    sub.add_parser("ingest")
    sub.add_parser("copy")
    sub.add_parser("inbox")
    sub.add_parser("delete")
    sub.add_parser("status")
    def add_redo_flags(parser):
        parser.add_argument("--all", action="store_true",
                            help="reprocess everything, including work already done")
        parser.add_argument("--limit", type=int, metavar="N",
                            help="stop after N recordings")
        parser.add_argument("--yes", action="store_true",
                            help="required with --all: confirms the model spend")

    p_t = sub.add_parser("transcribe")
    add_redo_flags(p_t)
    p_t.add_argument("--only", metavar="STEM",
                     help="one recording stem, e.g. 261016_0054; implies a redo")
    p_s = sub.add_parser("summarize")
    add_redo_flags(p_s)
    p_todo = sub.add_parser("todo")
    add_redo_flags(p_todo)
    p_todo.add_argument("--only", metavar="STEM",
                        help="one recording stem, e.g. 261016_0054")
    args = parser.parse_args()

    ensure_cuda_env()
    BASE.mkdir(parents=True, exist_ok=True)

    if args.cmd == "watch":
        watch_loop()
    elif args.cmd == "ingest":
        ingest_pass()
    elif args.cmd == "copy":
        copy_phase()
    elif args.cmd == "inbox":
        rows = inbox_phase()
        print(f"{plural(len(rows), 'file')} picked up from the drop folders")
        for row in rows:
            print(f"  {row['name']}  {row['audio_path']}")
    elif args.cmd == "transcribe":
        transcribe_phase(redo_all=args.all, limit=args.limit, confirmed=args.yes,
                         only=args.only)
    elif args.cmd == "summarize":
        summarize_phase(redo_all=args.all, limit=args.limit, confirmed=args.yes)
    elif args.cmd == "todo":
        todo_phase(redo_all=args.all, only=args.only, limit=args.limit,
                   confirmed=args.yes)
    elif args.cmd == "delete":
        delete_phase()
    elif args.cmd == "status":
        cmd_status()
    return 0


if __name__ == "__main__":
    sys.exit(main())
