"""Run frozen XAI inputs through an existing Colab CLI session with durable local backups."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.archives import verified_archive
from scripts.colab_xai_backups import BackupStore, input_digest
from scripts.colab_xai_remote import MARKER, fingerprint, join_parts, split_parts


def redact_credentials(text):
    """Remove CLI proxy credentials from errors before saving project diagnostics."""
    text = re.sub(
        r"(?i)([?&](?:colab-runtime-proxy-token|access_token|refresh_token|id_token|client_secret|token|code)=)[^&'\"<>)]*",
        r"\1[REDACTED]",
        text,
    )
    return re.sub(
        r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[A-Za-z0-9._~+/-]+", r"\1[REDACTED]", text
    )


def parse_receipt(text, nonce):
    """Require exactly one fresh machine-readable receipt, not just CLI exit status."""
    found = []
    for line in text.splitlines():
        if line.startswith(MARKER):
            value = json.loads(line[len(MARKER) :])
            if value.get("nonce") == nonce:
                found.append(value)
    if len(found) != 1:
        raise ValueError(
            "Missing or ambiguous fresh remote receipt; last local backup is unchanged"
        )
    return found[0]


class ColabClient:
    """Thin CLI transport; no token reading, GPU allocation or automatic session deletion."""

    def __init__(self, session, directory):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", session):
            raise ValueError("Use a simple named Colab session")
        self.session = session
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def call(self, arguments, *, timeout=300):
        """Execute one bounded CLI call and retain its local diagnostic log."""
        result = subprocess.run(
            ["colab", *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout, stderr = redact_credentials(result.stdout), redact_credentials(result.stderr)
        path = self.directory / f"{uuid4().hex}.log"
        path.write_text(stdout + stderr)
        if result.returncode:
            raise RuntimeError(f"Colab CLI failed; log: {path}\n{(stderr + stdout)[-3000:]}")
        return stdout

    def execute(self, operation, payload, *, timeout=3600):
        """Execute our external controller in a fresh remote interpreter."""
        nonce = uuid4().hex
        source = (ROOT / "scripts/colab_xai_remote.py").read_text()
        source += (
            f"\n_result = {operation}(**{payload!r})\n"
            f'_result["nonce"] = {nonce!r}\n'
            "print(MARKER + json.dumps(_result), flush=True)\n"
        )
        # A fresh interpreter avoids imports/library upgrades in the long-lived kernel.
        wrapper = (
            'import subprocess, sys\nchild = subprocess.run([sys.executable, "-u", "-c", '
            + repr(source)
            + "], capture_output=True, text=True)\n"
            + 'print(child.stdout, end="", flush=True)\n'
            + 'print(child.stderr, end="", file=sys.stderr, flush=True)\n'
            + "if child.returncode:\n"
            + '    raise RuntimeError(f"Remote controller failed: {child.returncode}")\n'
        )
        script = self.directory / f"{nonce}.py"
        script.write_text(wrapper)
        text = self.call(
            ["exec", "-s", self.session, "--timeout", str(timeout), "-f", str(script)],
            timeout=timeout + 120,
        )
        return parse_receipt(text, nonce)

    def upload(self, local, remote):
        """Upload one bounded-size file to the named runtime."""
        self.call(["upload", "-s", self.session, str(local), remote])

    def download(self, remote, local):
        """Download one bounded-size file into a temporary local transfer."""
        self.call(["download", "-s", self.session, remote, str(local)])


def upload_archive(client, path, input_id, role, work):
    """Use small Contents API requests; remote assembly checks parts and complete SHA."""
    expected = fingerprint(path)
    destination = f"/content/xai-{input_id}-{role}.zip"
    with tempfile.TemporaryDirectory(prefix="upload-", dir=work) as temporary:
        parts = split_parts(path, temporary)
        remote = [
            {
                **part,
                "path": f"/content/xai-{input_id}-{role}-{expected['sha256']}-{i:06d}.part",
            }
            for i, part in enumerate(parts)
        ]
        state = client.execute(
            "inspect_transfer", {"parts": remote, "destination": destination, "expected": expected}
        )
        if state["complete"]:
            print(f"Reuse verified {role} archive", flush=True)
            return destination
        valid = set(state["valid_parts"])
        for i, part in enumerate(parts):
            target = remote[i]
            if target["path"] in valid:
                print(f"Reuse verified {role}: {i + 1}/{len(parts)}", flush=True)
                continue
            print(f"Upload {role}: {i + 1}/{len(parts)}", flush=True)
            client.upload(part["path"], target["path"].lstrip("/"))
            checked = client.execute("inspect_transfer", {"parts": [target]})
            if checked["valid_parts"] != [target["path"]]:
                raise ValueError("Uploaded transfer part checksum mismatch")
        client.execute(
            "assemble", {"parts": remote, "destination": destination, "expected": expected}
        )
    return destination


def download_snapshot(client, receipt, store, remote_output):
    """Keep the last good backup until every received part and the ZIP are verified."""
    parts = receipt.get("parts", [])
    expected_directory = Path(remote_output).with_suffix(".parts")
    if not parts or sum(p["size"] for p in parts) != receipt["size"]:
        raise ValueError("Invalid snapshot transfer inventory")
    if shutil.disk_usage(store.directory).free < 2 * receipt["size"]:
        raise OSError("Insufficient local space for a new verified backup")
    with tempfile.TemporaryDirectory(prefix="download-", dir=store.directory) as temporary:
        local_parts = []
        for i, part in enumerate(parts):
            path = Path(part["path"])
            if path.parent != expected_directory or path.name != f"{i:06d}.part":
                raise ValueError("Unexpected remote snapshot path")
            target = Path(temporary) / path.name
            client.download(path.as_posix().lstrip("/"), target)
            local_parts.append({**part, "path": str(target)})
        candidate = Path(temporary) / "snapshot.zip"
        join_parts(local_parts, candidate, {k: receipt[k] for k in ("size", "sha256")})
        return store.accept(candidate, receipt, receipt["nonce"])


@contextmanager
def controller_lock(directory):
    """Prevent two local controllers from advancing the same input simultaneously."""
    import fcntl

    with (directory / ".controller.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another local controller is already running for this input"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_controller(client, store, input_zip, *, seconds=1200, max_slices=None):
    """Prepare/reuse a VM and automatically checkpoint phases until complete or failed."""
    latest = store.latest()
    status = store.validate(latest) if latest else None
    if status and status["complete"]:
        print(f"Already complete: {latest}", flush=True)
        return latest
    project = f"/content/xai-cli-project-{store.input_id}"
    output = f"/content/xai-{store.input_id}-progress.zip"
    ready = client.execute("probe", {"project": project, "input_id": store.input_id})
    if not ready["ready"]:
        remote_input = upload_archive(client, input_zip, store.input_id, "input", store.directory)
        remote_restore = (
            upload_archive(client, latest, store.input_id, "restore", store.directory)
            if latest
            else None
        )
        client.execute(
            "bootstrap",
            {
                "project": project,
                "input_zip": remote_input,
                "expected": fingerprint(input_zip),
                "input_id": store.input_id,
                "restore": remote_restore,
                "runtime": status.get("runtime") if status else None,
            },
            timeout=3600,
        )
    slices = 0
    while True:
        nonce = uuid4().hex
        result = client.execute(
            "perform_slice",
            {
                "project": project,
                "seconds": seconds,
                "output": output,
                "nonce": nonce,
                "expected_runtime": status.get("runtime") if status else None,
            },
            timeout=seconds + 1800,
        )
        latest = download_snapshot(client, result, store, output)
        status = store.last_output
        print(
            json.dumps(
                {
                    "backup": str(latest),
                    "complete": status["complete"],
                    "pilot_jobs": status.get("completed_pilot_jobs", 0),
                    "research_jobs": status.get("completed_research_jobs", 0),
                }
            ),
            flush=True,
        )
        slices += 1
        if result["phase_error"]:
            raise RuntimeError(
                f"XAI phase failed; progress saved in {latest}. "
                "Inspect the downloaded logs before continuing."
            )
        if status["complete"] or (max_slices is not None and slices >= max_slices):
            return latest


def main(argv=None):
    """Verify frozen input, then run or resume one explicitly named Colab session."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["sst2", "snli", "polemo2", "cdsc_e"], required=True)
    parser.add_argument("--session", help="Existing named CLI session; no automatic GPU allocation")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument(
        "--restore",
        type=Path,
        help="Import a previously downloaded ZIP without moving the original",
    )
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--max-slices", type=int)
    parser.add_argument(
        "--plan", action="store_true", help="Verify input and show paths without contacting Colab"
    )
    args = parser.parse_args(argv)
    if not 0 < args.minutes <= 120 or (args.max_slices is not None and args.max_slices < 1):
        parser.error("Use 0 < minutes <= 120 and a positive max-slices")
    path = (args.input or ROOT / "results/large" / f"{args.dataset}_xai_input.zip").resolve()
    with verified_archive(path, "xai_evaluation_input_manifest.json") as (_, manifest):
        if manifest.get("kind") != "xai_evaluation_input" or manifest["dataset_id"] != args.dataset:
            raise ValueError("Wrong input bundle dataset/kind")
    directory = (
        args.backup_dir or ROOT / "results/large/xai_cli" / args.dataset / input_digest(manifest)
    ).resolve()
    if args.plan:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "input": str(path),
                    "input_id": input_digest(manifest),
                    "backup_directory": str(directory),
                    "minutes": args.minutes,
                    "requires_existing_session": True,
                },
                indent=2,
            )
        )
        return
    if not args.session:
        parser.error("--session is required unless --plan is used")
    store = BackupStore(directory, manifest)
    with controller_lock(directory):
        if args.restore:
            # Import only into an empty store; never roll back newer automatic copies.
            if store.latest() is not None:
                raise ValueError(
                    "Local backups already exist; omit --restore to continue the latest copy"
                )
            with tempfile.TemporaryDirectory(prefix="import-", dir=directory) as temporary:
                candidate = Path(temporary) / "import.zip"
                shutil.copy2(args.restore, candidate)
                store.accept(candidate, {"nonce": "import", **fingerprint(candidate)}, "import")
        return run_controller(
            ColabClient(args.session, directory / "logs"),
            store,
            path,
            seconds=args.minutes * 60,
            max_slices=args.max_slices,
        )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
