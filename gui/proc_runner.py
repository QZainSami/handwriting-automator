"""
Chunked subprocess streaming, progress/ETA parser, cross-platform process-tree cancellation
(including Linux process-group killpg), and isolated persistent live-preview daemon client.
"""

import codecs
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple


_RE_TQDM = re.compile(
    r"(\d{1,3})%\|[^|]*\|\s*(\d+\s*/\s*\d+)?(?:\s*\[([^<\]]+)<([^\],\]]+))?"
)
_RE_STEP_PAIR = re.compile(
    r"\b(Page|Epoch|Step|Item|Batch|File|Sample)s?\s*\[?\s*(\d+)\s*/\s*(\d+)\s*\]?",
    re.IGNORECASE,
)
_RE_STAGE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.+)$")


def _no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def parse_progress_line(line: str) -> Optional[Tuple[int, str]]:
    """
    Extracts (percent_0_to_100, human_detail) from tqdm bars, '[Page X/Y]',
    'Epoch X/Y', or '[1/4] Stage...' lines. Returns None if no progress marker is present.
    """
    if not line:
        return None
    s = line.strip()
    if not s:
        return None

    m_tqdm = _RE_TQDM.search(s)
    if m_tqdm:
        pct = max(0, min(100, int(m_tqdm.group(1))))
        counts = (m_tqdm.group(2) or "").replace(" ", "")
        eta = (m_tqdm.group(4) or "").strip()
        parts = [f"{pct}%"]
        if counts:
            parts.append(counts)
        if eta and eta != "?":
            parts.append(f"ETA {eta}")
        return pct, " · ".join(parts)

    m_pair = _RE_STEP_PAIR.search(s)
    if m_pair:
        kind = m_pair.group(1).capitalize()
        cur = int(m_pair.group(2))
        tot = max(1, int(m_pair.group(3)))
        if 0 <= cur <= tot:
            pct = max(0, min(100, int(round(cur * 100.0 / tot))))
            return pct, f"{kind} {cur}/{tot} ({pct}%)"

    m_stage = _RE_STAGE.match(s)
    if m_stage:
        cur = int(m_stage.group(1))
        tot = max(1, int(m_stage.group(2)))
        if 1 <= cur <= tot <= 12:
            pct = max(0, min(99, int(round(((cur - 1) * 100.0) / tot))))
            return pct, f"Step {cur}/{tot} ({pct}%)"

    return None


def kill_process_tree(proc: Optional[subprocess.Popen]) -> bool:
    """
    Terminates a subprocess AND all of its child processes cleanly across Windows & Linux.
    On POSIX, targets the dedicated session/process group (os.killpg) so child GPU workers
    (such as DiffusionPen/train.py spawned by 2_finetune_model.py) never remain orphaned.
    """
    if proc is None:
        return False
    if proc.poll() is not None:
        return False

    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=_no_window_flags(),
            )
            return True

        # POSIX: terminate entire process group created via start_new_session=True
        pgid = None
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = None

        if pgid is not None and pgid > 1:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return True
            deadline = time.monotonic() + 0.6
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return True
                time.sleep(0.05)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return True

        proc.terminate()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return True
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        return True


def run_command_streaming(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    log: Callable[[str], None],
    register_proc: Callable[[Optional[subprocess.Popen]], None],
    on_progress: Optional[Callable[[int, str], None]] = None,
) -> int:
    """
    Streams stdout/stderr using chunked 4KB os.read() + incremental UTF-8 decoding,
    parsing progress/ETA markers and registering the process in its own POSIX session.
    """
    log(f"$ {' '.join(cmd)}")
    popen_kwargs = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = _no_window_flags()
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except Exception as exc:
        log(f"[Error] Failed to launch process: {exc}")
        return 1

    register_proc(proc)
    try:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        last_cr_emit = ""
        last_prog_ts = 0.0
        last_prog_pct = -1

        def _handle_segment(seg: str, is_cr: bool):
            nonlocal last_cr_emit, last_prog_ts, last_prog_pct
            clean = seg.strip() if is_cr else seg.rstrip()
            if not clean:
                return
            if on_progress is not None:
                parsed = parse_progress_line(clean)
                if parsed is not None:
                    pct, detail = parsed
                    now = time.monotonic()
                    if pct != last_prog_pct or (now - last_prog_ts) >= 0.12:
                        last_prog_pct = pct
                        last_prog_ts = now
                        on_progress(pct, detail)
            if is_cr:
                if clean != last_cr_emit:
                    last_cr_emit = clean
                    log(clean)
            else:
                log(clean)

        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                tail_dec = decoder.decode(b"", final=True)
                if tail_dec:
                    pending += tail_dec
                break

            pending += decoder.decode(chunk, final=False)
            while True:
                idx_n = pending.find("\n")
                idx_r = pending.find("\r")
                if idx_n == -1 and idx_r == -1:
                    break
                if idx_r != -1 and (idx_n == -1 or idx_r < idx_n):
                    # Check \r\n pair
                    if idx_r + 1 < len(pending) and pending[idx_r + 1] == "\n":
                        seg = pending[:idx_r]
                        pending = pending[idx_r + 2:]
                        _handle_segment(seg, is_cr=False)
                    elif idx_r + 1 == len(pending):
                        # Wait for next chunk in case \n follows \r unless process ended
                        if proc.poll() is not None:
                            seg = pending[:idx_r]
                            pending = ""
                            _handle_segment(seg, is_cr=True)
                        break
                    else:
                        seg = pending[:idx_r]
                        pending = pending[idx_r + 1:]
                        _handle_segment(seg, is_cr=True)
                else:
                    seg = pending[:idx_n]
                    pending = pending[idx_n + 1:]
                    _handle_segment(seg, is_cr=False)

        if pending.strip():
            _handle_segment(pending, is_cr=False)
        return proc.wait()
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        register_proc(None)


class PreviewDaemonClient:
    """
    Dedicated persistent client for `3_render_on_template.py --preview_daemon`.
    Completely isolated from AppBackend._active_proc and _cancel_requested so slider
    previews never interfere with active background tasks or Cancel Task.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._proc_key: Optional[Tuple[str, str]] = None
        self._req_seq = 0

    def _ensure_daemon_locked(self, venv_py: Path, workspace: Path, env: Dict[str, str]) -> Optional[subprocess.Popen]:
        key = (str(venv_py), str(workspace))
        if self._proc is not None and self._proc.poll() is None and self._proc_key == key:
            return self._proc

        self._shutdown_locked()
        script_p = workspace / "3_render_on_template.py"
        if not venv_py.exists() or not script_p.exists():
            return None

        popen_kwargs = {
            "cwd": str(workspace),
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = _no_window_flags()
        else:
            popen_kwargs["start_new_session"] = True

        try:
            self._proc = subprocess.Popen(
                [str(venv_py), "-u", str(script_p), "--preview_daemon"],
                **popen_kwargs,
            )
            self._proc_key = key
            return self._proc
        except Exception:
            self._proc = None
            self._proc_key = None
            return None

    def render(self, venv_py: Path, workspace: Path, env: Dict[str, str], payload: dict) -> Optional[Path]:
        """Requests a live preview strip from the warm daemon (with isolated one-shot fallback)."""
        out_p = Path(payload.get("preview_out") or (workspace / ".cache" / "live_preview_strip.png"))
        with self._lock:
            self._req_seq += 1
            req = dict(payload)
            req["id"] = self._req_seq
            req["preview_out"] = str(out_p)

            proc = self._ensure_daemon_locked(venv_py, workspace, env)
            if proc is not None and proc.stdin is not None and proc.stdout is not None:
                try:
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    resp_line = proc.stdout.readline()
                    if resp_line:
                        data = json.loads(resp_line.strip())
                        if data.get("ok") and out_p.exists():
                            return out_p
                        if "error" in data:
                            return None
                except Exception:
                    self._shutdown_locked()

            # Isolated one-shot fallback (still never touches _active_proc!)
            script_p = workspace / "3_render_on_template.py"
            if not venv_py.exists() or not script_p.exists():
                return None
            cmd = [
                str(venv_py), "-u", str(script_p),
                "--preview_line", str(req.get("preview_line") or "Sample handwriting text"),
                "--preview_out", str(out_p),
                "--pen_color", str(req.get("pen_color") or "original"),
                "--r_style", str(req.get("r_style") or "mix"),
                "--engine", str(req.get("engine") or "glyph"),
                "--ckpt_mode", str(req.get("ckpt_mode") or "auto"),
                "--cap_scale", f"{float(req.get('cap_scale', 1.0)):.2f}",
                "--word_spacing_scale", f"{float(req.get('word_spacing_scale', 1.0)):.2f}",
                "--ink_opacity", f"{float(req.get('ink_opacity', 1.0)):.2f}",
                "--slant_offset", f"{float(req.get('slant_offset', 0.0)):.1f}",
            ]
            if req.get("heading_pen_color"):
                cmd.extend(["--heading_pen_color", str(req["heading_pen_color"])])
            if req.get("scanner_mode"):
                cmd.append("--scanner_mode")
            try:
                run_kw = {"cwd": str(workspace), "capture_output": True, "env": env, "timeout": 30}
                if sys.platform == "win32":
                    run_kw["creationflags"] = _no_window_flags()
                res = subprocess.run(cmd, **run_kw)
                if res.returncode == 0 and out_p.exists():
                    return out_p
            except Exception:
                pass
            return None

    def _shutdown_locked(self):
        proc = self._proc
        self._proc = None
        self._proc_key = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write('{"cmd": "quit"}\n')
                    proc.stdin.flush()
                proc.wait(timeout=0.4)
            except Exception:
                kill_process_tree(proc)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def shutdown(self):
        with self._lock:
            self._shutdown_locked()
