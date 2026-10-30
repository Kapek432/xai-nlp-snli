"""Standalone stdlib controller uploaded outside the immutable Colab XAI project."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MARKER = "XAI_CLI_RECEIPT "


def fingerprint(path):
    """Stream a file fingerprint without loading model archives into memory."""
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return {"size": path.stat().st_size, "sha256": h.hexdigest()}


def split_parts(path, directory, *, chunk_size=32 * 1024**2):
    """Split large CLI transfers: the upstream Contents client buffers each file."""
    if chunk_size < 1:
        raise ValueError("Positive transfer chunk size required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    with Path(path).open("rb") as stream:
        while block := stream.read(chunk_size):
            part = directory / f"{len(result):06d}.part"
            part.write_bytes(block)
            result.append({"path": str(part), **fingerprint(part)})
    return result


def join_parts(parts, destination, expected):
    """Validate every part and the whole file before replacing a transfer target."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".transfer-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            for part in parts:
                path = Path(part["path"])
                if fingerprint(path) != {k: part[k] for k in ("size", "sha256")}:
                    raise ValueError("Transfer part checksum mismatch")
                with path.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        out.write(block)
            out.flush()
            os.fsync(out.fileno())
        if fingerprint(name) != expected:
            raise ValueError("Complete transfer checksum mismatch")
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def stop_group(process, *, grace=30, terminate_grace=10):
    """Stop only the session/process group created for this controller invocation."""
    for sig, delay in (
        (signal.SIGINT, grace),
        (signal.SIGTERM, terminate_grace),
        (signal.SIGKILL, 2),
    ):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return process.wait()
            time.sleep(0.05)
    return process.wait()


def run_bounded(command, project, log_path, seconds):
    """Return exit code and timeout flag after work or a bounded graceful group stop."""
    if seconds <= 0:
        raise ValueError("Positive slice duration required")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=project, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=seconds)
            stop_group(process)  # A failed leader can leave descendants holding job locks.
            return code, False
        except subprocess.TimeoutExpired:
            return stop_group(process), True
        except BaseException:
            stop_group(process)
            raise


def _project_modules(project):
    # Only used in a fresh subprocess; no archive-supplied imports reach the CLI kernel.
    os.chdir(project)
    sys.path.insert(0, str(project))
    from eval.xai_colab import completion_state
    from scripts.package_colab_xai import control_directory, export_results, load_input

    return load_input, control_directory, export_results, completion_state


def run_slice(project, *, seconds, output, nonce, expected_runtime=None):
    """Perform one automatic phase fragment, then export after all writers have stopped."""
    import fcntl

    import torch

    project, output = Path(project).resolve(), Path(output)
    with (project.parent / f".{project.name}.controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        load_input, control_directory, export_results, completion_state = _project_modules(project)
        manifest = load_input(project, verify_files=True)
        from eval.explanation_runs import _runtime_context

        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("Real CUDA required; no CPU fallback")
        runtime = _runtime_context(torch.device("cuda"))
        status = completion_state(project, manifest)
        previous_runtime = expected_runtime or status["runtime"]
        if previous_runtime is not None and previous_runtime != runtime:
            raise ValueError(
                "CUDA environment changed; resume requires the same GPU type and library versions"
            )
        directory = control_directory(project, manifest)
        (directory / "checks").mkdir(parents=True, exist_ok=True)
        phase = (
            "check"
            if not status["cuda_check_passed"]
            else "pilot"
            if not status["pilot_complete"]
            else "all"
        )
        code, timed_out = 0, False
        if not status["complete"]:
            code, timed_out = run_bounded(
                [sys.executable, "-u", str(project / "scripts/run_colab_xai.py"), "--phase", phase],
                project,
                directory / "logs" / f"cli-{nonce}-{phase}.log",
                seconds,
            )
        # export_results also refuses a live worker's namespace lock.
        result = export_results(project, output, allow_partial=True, replace_output=True)
        return {
            "nonce": nonce,
            "phase": phase,
            "phase_exit_code": code,
            "timed_out": timed_out,
            "phase_error": code != 0 and not timed_out,
            "input_id": result["input_id"],
            "complete": result["complete"],
            "runtime": result["runtime"],
            **fingerprint(output),
        }


def bootstrap(project, input_zip, expected, input_id, *, restore=None, runtime=None):
    """Install and restore a fresh frozen project; reuse existing work without rollback."""
    import importlib.metadata
    import platform
    import tomllib
    import zipfile

    project, input_zip = Path(project), Path(input_zip)
    marker = project.parent / f".{project.name}.ready.json"
    if marker.exists():
        value = json.loads(marker.read_text())
        if (
            value["input_id"] != input_id
            or not (project / "xai_evaluation_input_manifest.json").exists()
        ):
            raise ValueError("Existing remote project does not match requested input")
        return {"project": str(project), "fresh": False, "input_id": input_id}
    if project.exists():
        raise ValueError(
            "Incomplete remote setup exists; choose a fresh session or inspect it before retrying"
        )
    if runtime and (
        runtime["python"] != platform.python_version()
        or runtime["versions"]["torch"] != importlib.metadata.version("torch")
    ):
        raise ValueError(
            "Resume Python/Torch versions differ; refusing to replace the Colab CUDA installation"
        )
    if fingerprint(input_zip) != expected:
        raise ValueError("Input ZIP transfer checksum mismatch")
    # Host verified safe inventory before upload; exact archive SHA binds those bytes.
    with zipfile.ZipFile(input_zip) as z:
        manifest = json.loads(z.read("xai_evaluation_input_manifest.json"))
        actual_id = hashlib.sha256(
            json.dumps(
                manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        if actual_id != input_id:
            raise ValueError("Input manifest binding mismatch")
        project.mkdir()
        z.extractall(project)
    config = tomllib.loads((project / "pyproject.toml").read_text())
    requirements = config["project"]["dependencies"] + config["dependency-groups"]["dev"]
    versions = runtime["versions"] if runtime else {"torch": importlib.metadata.version("torch")}
    constraint = project.parent / f".{project.name}.constraints.txt"
    constraint.write_text("".join(f"{name}=={version}\n" for name, version in versions.items()))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "-c", str(constraint), *requirements],
        cwd=project,
        check=True,
    )
    if restore:
        subprocess.run(
            [sys.executable, "scripts/package_colab_xai.py", "--restore", str(restore)],
            cwd=project,
            check=True,
        )
    marker.write_text(json.dumps({"input_id": input_id}) + "\n")
    return {"project": str(project), "fresh": True, "input_id": input_id}


def probe(project, input_id):
    """Inspect only our own ready marker; never replace an existing project."""
    project = Path(project)
    marker = project.parent / f".{project.name}.ready.json"
    ready = marker.exists() and json.loads(marker.read_text()).get("input_id") == input_id
    return {"ready": ready, "project": str(project), "input_id": input_id}


def inspect_transfer(parts, destination=None, expected=None):
    """Hash existing transfer bytes so retries reuse only verified remote files."""
    complete = bool(
        destination and Path(destination).is_file() and fingerprint(destination) == expected
    )
    valid = [
        part["path"]
        for part in parts
        if Path(part["path"]).is_file()
        and fingerprint(part["path"]) == {k: part[k] for k in ("size", "sha256")}
    ]
    return {"complete": complete, "valid_parts": valid}


def assemble(parts, destination, expected):
    """Reassemble uploaded parts before setup, then release just those transfer files."""
    join_parts(parts, destination, expected)
    for part in parts:
        Path(part["path"]).unlink()
    return {"path": str(destination), **expected}


def perform_slice(project, seconds, output, nonce, expected_runtime=None):
    """Produce a bounded snapshot and small downloadable pieces in an owned directory."""
    result = run_slice(
        project, seconds=seconds, output=output, nonce=nonce, expected_runtime=expected_runtime
    )
    directory = Path(output).with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    for old in directory.glob("*.part"):
        old.unlink()
    result["parts"] = split_parts(output, directory)
    return result
