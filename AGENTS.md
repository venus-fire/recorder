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
