# SPDX-License-Identifier: GPL-3.0-or-later
"""Start and watch the worker process."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import bpy

from .engine import worker

ENGINE_DIR = os.path.dirname(os.path.abspath(worker.__file__))


def missing_libraries():
    return [n for n in worker.library_names()
            if not os.path.isfile(os.path.join(ENGINE_DIR, n))]


def make_workdir():
    return tempfile.mkdtemp(prefix="bquad_", dir=bpy.app.tempdir or None)


def _command(job_path):
    script = os.path.join(ENGINE_DIR, "worker.py")
    python = sys.executable
    if python and os.path.basename(python).lower().startswith("python"):
        return [python, "-I", script, job_path]
    return [bpy.app.binary_path, "--background", "--factory-startup",
            "--python", script, "--", job_path]


class EngineError(RuntimeError):
    """QuadWild stopped, either by crashing or by reporting an error."""


class Job:
    def __init__(self, workdir, settings, target_faces, preprocess, size_file,
                 guide_file=None, loose=0, hand_marked=True, painted=False):
        self.workdir = workdir
        self.log_path = os.path.join(workdir, "log.txt")
        self.result_path = os.path.join(workdir, "result.json")
        job_path = os.path.join(workdir, "job.json")
        with open(job_path, "w", encoding="utf-8") as handle:
            json.dump({
                "mesh": os.path.join(workdir, "mesh.obj"),
                "sharp": os.path.join(workdir, "mesh.sharp"),
                "result": self.result_path,
                "preprocess": preprocess,
                "use_sharp": settings.use_sharp,
                "sharp_angle": settings.sharp_angle * 57.29577951308232,
                "smooth": settings.smooth,
                "target_faces": target_faces,
                "scale": 1.0,
                "size": size_file,
                "guides": guide_file,
                "hand_marked": hand_marked,
                "painted": painted,
            }, handle)
        self.deadline = time.monotonic() + settings.time_limit
        self._log = open(self.log_path, "wb")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ)
        if loose:
            env["BQUAD_TRACE_LOOSE"] = str(int(loose))
        try:
            self.process = subprocess.Popen(
                _command(job_path), stdout=self._log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=flags, env=env,
                # its own group, so that stop() ends what it started as well
                start_new_session=os.name != "nt")
        except OSError:
            self._log.close()
            raise

    def running(self):
        return self.process.poll() is None

    def timed_out(self):
        return time.monotonic() > self.deadline

    def stage(self):
        """Latest progress message printed by the worker."""
        with open(self.log_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(handle.tell() - 20000, 0))
            lines = handle.read().decode("utf-8", "replace").splitlines()
        for line in reversed(lines):
            if line.startswith("STAGE "):
                return line[6:]
        return "Starting"

    def stop(self):
        if self.running():
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                    capture_output=True, check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except OSError:
                    pass
            self.process.kill()
            self.process.wait()
        self._log.close()

    def result(self):
        """Return the worker's result, or raise RuntimeError with the reason."""
        self.stop()
        try:
            with open(self.result_path, encoding="utf-8") as handle:
                result = json.load(handle)
        except (OSError, ValueError):
            raise EngineError(
                f"QuadWild crashed (exit code {self.process.returncode}). "
                f"Blender is unaffected. Log: {self.log_path}") from None
        if "error" in result:
            raise EngineError(f"{result['error']}. Log: {self.log_path}")
        return result

    def cleanup(self):
        shutil.rmtree(self.workdir, ignore_errors=True)
