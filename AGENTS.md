# recorder: agent contract for this host

The deployed instance of the recorder pipeline, as opposed to the published project
described in `README.md`. Read the README for how the pipeline works and why; this
file is what an agent needs to operate the copy that is running here.

## Where things live

| what | path |
|---|---|
| code | `~/.local/share/recorder/recorder.py` |
| venv, on the uv-managed CPython 3.14 | `~/.local/share/recorder/venv`, see its `AGENTS.md` |
| whisper model | `~/.local/share/recorder/models/whisper-large-v3-turbo` |
| state | `~/.local/share/recorder/state.db`, one row per recording keyed by sha256 |
| speaker models | `~/.local/share/recorder/models/speaker/`, segmentation + CAM++ embedding, 35MB |
| staging | `~/.local/share/recorder/staging` |
| log | `~/.local/share/recorder/recorder.log` |
| settings | `~/.config/recorder/config.toml` |
| wrapper | `~/.local/bin/recorder`, sets `LD_LIBRARY_PATH` then execs |
| unit | `~/.config/systemd/user/recorder-watch.service`, runs `recorder watch` |
| lock | `~/.local/share/recorder/ingest.lock` |

Outputs land in the vault: transcripts under `~/Documents/OBSIDIAN/Transcripts`, action
items appended to `~/Documents/OBSIDIAN/To_Do/GENERAL_TODO.md`, audio in
`~/Recordings`.

## Operating it

```sh
systemctl --user status recorder-watch
~/.local/bin/recorder status      # what is waiting in each drop folder
~/.local/bin/recorder inbox       # run the drop-folder phase only
tail -f ~/.local/share/recorder/recorder.log
```

The watcher polls every `poll_seconds` and is safe to kill at any moment: every phase
stamps its own column in `state.db`, so re-plugging redoes only unfinished work.

## Invariants

1. A recording is deleted from the card only after its transcript note exists on disk
   and the local copy still hashes to the recorded sha256. Do not run a cleanup by
   hand, and do not clear the card.
2. `config.toml` carries personal vocabulary in `initial_prompt` and the name
   `subject`. The code itself carries none. Keep personal detail out of `recorder.py`.
3. `hermes_bin` and `todo_agent` must be absolute paths. The unit's PATH has no
   linuxbrew, so a bare `hermes` fails silently and the notification and agent fallback
   both stop working.
4. `todo_reasoning` stays `low` and `summary_max_tokens` stays high. The summariser is
   a reasoning model and a small budget is spent entirely on thinking, returning empty
   content with a success exit code.
5. After any vault write the maintenance loop runs: `SCRIPTS/MANIFEST_GENERATOR.sh`
   then `SCRIPTS/LINT.sh`, which must exit 0. The pipeline does this itself in its
   maintain phase. Do not hand-write a note without running it.
6. `GENERAL_TODO.md` has two writers, this pipeline and the human. Add in place and
   never reformat it wholesale.
7. `notify()` sends the digest exactly as `build_digest()` built it. Do not add a
   column width anywhere in the send path: the SimpleX client wraps for the screen,
   and pre-wrapping produced one bullet per fragment, which is not what a list is.
   `bullet_lines()` emits one emoji per item and nothing more.
8. Diarization is a labelling convenience and never a dependency. `diarize_audio()`
   returns `[]` on any fault, a missing model or an invalid config, and the note is
   then written unlabelled. Keep that: a diarization bug must not cost a recording.
   Labels are voice clusters, not identities, and `Speaker A` is not necessarily her.
9. `diar_threshold` (0.85) and `diar_max_speakers` (4) were tuned on this box's
   audio, where 0.5 turned one two-person call into six voices and a 15-minute room
   lesson into fourteen. Where the speaker count is known, `diar_num_speakers` beats
   both. Do not lower the threshold to "improve sensitivity".
10. `diar_chunk_seconds` (900) is a memory bound, not a quality setting. Diarization
    holds the whole decoded array in the segmenter and the footprint grows
    superlinearly: 38 min peaked at ~600 MB, 1h51m at ~4 GB, and the kernel OOM
    killer took that one with the desktop and gateway starved first because the
    kill was global. Above the cap the file is cut into windows with 20 s of
    context on each join, every window is labelled on its own, and the per-window
    voices are merged into one global set by embedding at `diar_merge_similarity`.
    Under the cap the whole array runs in one pass, unchanged.
11. `diar_merge_similarity` (0.78) is the cut between "same voice in the next
    window" and "different person". Measured on this box's audio: the same voice
    across a join scored 0.74 to 0.92 cosine, two different voices in one window
    topped out at 0.73. Lower it and voices merge into one; raise it and one
    person becomes two. Re-measure with a known two- and three-voice file before
    changing it. Measured against a single pass on files under an hour:
    `261203_212706_record-70` (2 voices) agrees 95.1% by frame and finds the same
    two voices; `261206_0062` (3 voices) finds the same three but agrees 77.6%,
    and clustering every turn globally instead of every window's centroids gave
    80.4% on that file, so the residual is two voices the embedding cannot tell
    apart rather than the merge. Do not chase that number by moving the
    threshold: it will only trade one kind of error for another.
12. Long files prune voices by absolute seconds, not share. `prune_small_clusters`
    keeps a cluster only above 5% of the speech, which on an hour-long file is
    several minutes; the chunked path passes `min_share` scaled to a 45 s floor so
    a real third voice talking for three minutes is not folded away.
13. The unit carries a drop-in, `~/.config/systemd/user/recorder-watch.service.d/limits.conf`,
    with `MemoryMax=3G` and a restart limiter (5 starts per 30 min). The cap keeps a
    runaway pass inside the cgroup instead of taking the machine down; the limiter
    stops an unfinishable loop rather than retrying it every 15 seconds. If a pass
    dies on the cap, fix the pass, do not lift the cap. A manual redo
    (`recorder transcribe --only STEM --yes`) runs outside that cgroup by default,
    so run it inside one when the file is long:
    `systemd-run --user --scope --property=MemoryMax=3G recorder transcribe --only STEM --yes`.
    That is also the only honest way to prove a long file still fits.
14. `transcribe_chunk_seconds` (1800) bounds the recognizer, not the diarizer. A
    1h51m file fed in one call peaked at 4.2 GB for the whole process, which is a
    kill loop under the 3 GB cap even with diarization windowed. Slices keep the
    working set flat; timestamps are shifted back onto the file clock, the language
    is detected once and reused, and files under the limit take a single slice whose
    output is byte-identical to the old whole-array call.
15. `decode_audio` sizes its buffer from `probe_duration` and copies ffmpeg's stream
    in 1 MB blocks. Do not go back to `capture_output`: it holds the decoded file
    twice (the captured bytes and the numpy view), which is 850 MB on a two-hour
    recording before the transcriber is involved.

## Secrets

`FIREWORKS_API_KEY` is read from `~/.hermes/.env` via `fireworks_env_file`. Never
print it, copy it, or put it in `config.toml`. The SimpleX notification path uses the
gateway, not a token in this repo.

## Failure shapes seen before

The venv dies with `ModuleNotFoundError` on its own packages after a brew python
upgrade; the rebuild is in `venv/AGENTS.md` and the package set is pinned in
`requirements.lock.txt`. The sharper version of the same failure is that
`venv/bin/python` becomes a symlink to a deleted interpreter, and then nothing
starts at all and the unit sits in `activating` with no error in the log. Check
`venv/bin/python -V` first when the watcher is up but idle.

`RuntimeError: Library libcublas.so.12 is not found or cannot be loaded` means
`LD_LIBRARY_PATH` is missing the three `nvidia/*/lib` directories; it is not a
missing GPU or a broken driver.

`Error connecting to the udisks daemon: Could not connect: No such file or
directory` while `udisksctl status` works fine in a shell means the wrapper is
poisoning a distro binary: with `/home/linuxbrew/.linuxbrew/lib` on
`LD_LIBRARY_PATH`, `/usr/bin/udisksctl` loads Homebrew's glib and cannot reach
the system bus. Reproduce it with
`env LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib /usr/bin/udisksctl status`.
`system_env()` in `recorder.py` strips `LD_LIBRARY_PATH` for `findmnt`,
`udevadm` and `udisksctl`; keep that strip on any new call to a system binary,
and do not diagnose this as a missing device or a dead udisksd.

`transcribe` needs `LD_LIBRARY_PATH` set before python starts, which is why the
wrapper exists and why running `recorder.py` directly can fail where the wrapper
works.

`todo: api path failed: HTTPError: HTTP Error 404: Not Found` is the model id,
not the network or the key. `accounts/fireworks/models/gpt-oss-120b` appears in
`/v1/models` on this account and still answers 404 "Model not found,
inaccessible, and/or not deployed". `config.toml` pins
`todo_model = accounts/fireworks/routers/deepseek-flash-latest` instead, the same
router the summariser uses. The phase does not retry a 404, so a recording
reaches its summary and then silently gets no todo items; re-run with
`recorder todo --only <stem>` after fixing the id.

A recording arriving over Syncthing can be ingested while it is still being
written, and a live call is streamed in chunks, so neither mtime nor a short
size window is trustworthy. A drop folder that Syncthing owns is now asked
directly: `syncthing_settled()` reads the API key from the running instance's
config.xml and rejects any file that still appears in `/rest/db/need`. If the
API cannot be reached the pipeline logs it once and falls back to the size gate
(`inbox_settle_seconds`, default 120 in her config) rather than wedging.

Files inside a Syncthing folder are also copy-only now. The pipeline copies
them into `~/Recordings` and leaves the original where it is, because deleting
it propagates to every device in the folder, the phone's recorder reads that as
a deletion, and the file comes straight back for another ingest. Dedupe by
sha256 keeps the left-behind file from being ingested twice. One recording was
transcribed three times this way before the gate existed; the symptom is several
transcripts and summaries of one call at different lengths. Keep the longest,
delete the rest, drop their state.db rows, and re-run the maintenance loop.
