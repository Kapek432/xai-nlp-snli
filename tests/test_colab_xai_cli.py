"""Local durable backups and bounded remote work survive interruption and bad transfers."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.archives import write_archive
from eval.explanation_store import digest
from scripts.colab_xai_backups import BackupStore, fingerprint
from scripts.colab_xai_remote import join_parts, run_bounded, split_parts


def input_manifest():
    return {"dataset_id": "sst2", "protocol_id": "stage3_v1", "files": {}}


def snapshot(tmp_path, manifest, name, *, complete=False):
    source = tmp_path / name
    source.mkdir()
    proof = source / f"results/xai_colab/sst2/{digest(manifest)}/proof.json"
    proof.parent.mkdir(parents=True)
    proof.write_text(json.dumps({"snapshot": name}))
    out = tmp_path / f"{name}.zip"
    write_archive(
        source,
        out,
        [proof],
        "xai_evaluation_output_manifest.json",
        {
            "kind": "xai_evaluation_output",
            "dataset_id": "sst2",
            "input_id": digest(manifest),
            "job_ids": [],
            "runtime": None,
            "complete": complete,
            "completed_research_jobs": 0,
            "completed_pilot_jobs": 0,
        },
    )
    return out


def receipt(path, nonce="fresh"):
    return {"nonce": nonce, **fingerprint(path)}


def test_backup_rejects_corruption_foreign_input_and_stale_receipt(tmp_path):
    manifest = input_manifest()
    store = BackupStore(tmp_path / "store", manifest)
    first = snapshot(tmp_path, manifest, "first")
    good = store.accept(first, receipt(first), "fresh")
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"broken transfer")
    with pytest.raises(ValueError):
        store.accept(bad, receipt(bad), "fresh")
    second = snapshot(tmp_path, manifest, "second")
    with pytest.raises(ValueError, match="nonce"):
        store.accept(second, receipt(second, "old"), "fresh")
    foreign = snapshot(tmp_path, {**manifest, "protocol_id": "other"}, "foreign")
    with pytest.raises(ValueError, match="input|binding"):
        store.accept(foreign, receipt(foreign), "fresh")
    assert store.latest() == good and good.exists()


def test_rotation_keeps_two_verified_copies_and_refuses_tampered_index(tmp_path):
    manifest = input_manifest()
    store = BackupStore(tmp_path / "store", manifest)
    paths = []
    for i in range(3):
        p = snapshot(tmp_path, manifest, f"copy{i}")
        # Different payload bytes make three distinct archives.
        paths.append(store.accept(p, receipt(p), "fresh"))
    assert len(list((store.directory / "snapshots").glob("*.zip"))) == 2
    assert store.latest() == paths[-1]
    index = json.loads((store.directory / "latest.json").read_text())
    index["history"][0]["name"] = "../../foreign.zip"
    (store.directory / "latest.json").write_text(json.dumps(index))
    with pytest.raises(ValueError):
        store.latest()


def test_chunk_transfer_checks_each_part_and_complete_archive(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(bytes(range(256)) * 100)
    parts = split_parts(source, tmp_path / "parts", chunk_size=1000)
    joined = tmp_path / "joined.zip"
    join_parts(parts, joined, fingerprint(source))
    assert joined.read_bytes() == source.read_bytes()
    Path(parts[-1]["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="part"):
        join_parts(parts, tmp_path / "bad.zip", fingerprint(source))
    assert not (tmp_path / "bad.zip").exists()


def test_bounded_process_finishes_normally_and_interrupts_own_child_group(tmp_path):
    log = tmp_path / "worker.log"
    assert run_bounded([sys.executable, "-c", 'print("done")'], tmp_path, log, 2) == (0, False)
    marker = tmp_path / "interrupted"
    code = (
        "import signal,time,pathlib; "
        f"p=pathlib.Path({str(marker)!r}); "
        'signal.signal(signal.SIGINT,lambda *_:(p.write_text("saved"),exit(0))); '
        "time.sleep(30)"
    )
    code_status, timed_out = run_bounded([sys.executable, "-c", code], tmp_path, log, 0.3)
    assert timed_out and code_status == 0 and marker.read_text() == "saved"


def test_command_failure_is_not_treated_as_a_timeout(tmp_path):
    assert run_bounded(
        [sys.executable, "-c", "raise SystemExit(7)"], tmp_path, tmp_path / "log", 2
    ) == (7, False)


def test_cli_receipt_requires_unique_fresh_nonce_even_if_exec_exits_zero():
    from scripts.run_colab_xai_cli import parse_receipt

    with pytest.raises(ValueError, match="receipt"):
        parse_receipt("Traceback: remote export failed", "now")
    with pytest.raises(ValueError, match="receipt"):
        parse_receipt('XAI_CLI_RECEIPT {"nonce":"old"}', "now")
    assert parse_receipt('noise\nXAI_CLI_RECEIPT {"nonce":"now","ok":true}\n', "now")["ok"]


def test_remote_slice_prepares_checks_and_exports_only_after_bounded_worker(tmp_path, monkeypatch):
    import torch

    import eval.explanation_runs
    import scripts.colab_xai_remote as remote

    runtime = {"device": "cuda", "device_name": "fixture"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(eval.explanation_runs, "_runtime_context", lambda _: runtime)
    project = tmp_path / "project"
    project.mkdir()
    directory = project / "results/control"
    state = {
        "cuda_check_passed": False,
        "pilot_complete": False,
        "complete": False,
        "runtime": None,
    }
    active = []

    def worker(command, root, log, seconds):
        assert (directory / "checks").is_dir()
        assert command[-1] == "check"
        active.append(True)
        active.pop()
        return 130, True

    def export(root, output, **kwargs):
        assert not active and kwargs["allow_partial"]
        Path(output).write_bytes(b"partial")
        return {"input_id": "fixture", **state}

    monkeypatch.setattr(
        remote,
        "_project_modules",
        lambda _: (
            lambda *a, **kw: {},
            lambda *a: directory,
            export,
            lambda *a: dict(state),
        ),
    )
    monkeypatch.setattr(remote, "run_bounded", worker)
    result = remote.run_slice(project, seconds=1, output=tmp_path / "partial.zip", nonce="test")
    assert result["timed_out"] and not result["phase_error"]
    with pytest.raises(ValueError, match="environment"):
        remote.run_slice(
            project,
            seconds=1,
            output=tmp_path / "partial.zip",
            nonce="next",
            expected_runtime={"device": "other"},
        )


def test_backup_accepts_existing_exporter_and_restores_partial_example(tmp_path):
    import shutil

    from scripts.package_colab_xai import export_results, restore_results
    from tests.test_xai_colab_gates import prepared
    from tests.test_xai_colab_progress import cuda_partial_fixture

    root, manifest, directory = prepared(tmp_path)
    namespace = cuda_partial_fixture(root, manifest)
    output = tmp_path / "real-partial.zip"
    export_results(root, output, allow_partial=True)
    store = BackupStore(tmp_path / "backups", manifest)
    saved = store.accept(output, receipt(output), "fresh")
    shutil.rmtree(namespace)
    restore_results(root, saved)
    assert namespace.exists()


def test_controller_automatically_repeats_slices_and_keeps_backup_on_disconnect(tmp_path):
    import shutil

    from scripts.run_colab_xai_cli import run_controller

    manifest = input_manifest()
    store = BackupStore(tmp_path / "store", manifest)
    calls = []
    downloads = {}
    output = f"/content/xai-{store.input_id}-progress.zip"

    class Client:
        def execute(self, operation, payload, **kwargs):
            calls.append(operation)
            if operation == "probe":
                return {"ready": True}
            assert operation == "perform_slice"
            if calls.count("perform_slice") == 2:
                raise RuntimeError("runtime disconnected")
            path = snapshot(tmp_path, manifest, "downloaded")
            pieces = split_parts(path, tmp_path / "remote-parts", chunk_size=400)
            remote = []
            for i, piece in enumerate(pieces):
                name = str(Path(output).with_suffix(".parts") / f"{i:06d}.part")
                downloads[name.lstrip("/")] = piece["path"]
                remote.append({**piece, "path": name})
            return {**receipt(path, payload["nonce"]), "parts": remote, "phase_error": False}

        def download(self, remote, local):
            shutil.copy2(downloads[remote], local)

    with pytest.raises(RuntimeError, match="disconnected"):
        run_controller(Client(), store, tmp_path / "unused-input.zip", seconds=1)
    assert store.latest().exists()
    assert calls == ["probe", "perform_slice", "perform_slice"]


def test_existing_remote_setup_never_restores_older_local_progress(tmp_path, monkeypatch):
    from scripts.colab_xai_remote import bootstrap

    project = tmp_path / "remote"
    project.mkdir()
    (project / "xai_evaluation_input_manifest.json").write_text("{}")
    marker = tmp_path / f".{project.name}.ready.json"
    marker.write_text(json.dumps({"input_id": "bound"}))

    def forbidden(*a, **kw):
        raise AssertionError("must not install or restore an older snapshot")

    monkeypatch.setattr(subprocess, "run", forbidden)
    result = bootstrap(project, tmp_path / "missing-input.zip", {}, "bound", restore="older.zip")
    assert result["fresh"] is False


def test_reaccepting_same_saved_copy_never_deletes_the_latest_backup(tmp_path):
    manifest = input_manifest()
    store = BackupStore(tmp_path / "store", manifest)
    path = snapshot(tmp_path, manifest, "saved")
    saved = store.accept(path, receipt(path), "fresh")
    again = store.accept(saved, receipt(saved), "fresh")
    assert again == saved and store.latest().exists()


def test_phase_leader_exit_still_stops_its_orphan_worker_before_return(tmp_path):
    import os
    import signal

    marker = tmp_path / "child-stopped"
    ready = tmp_path / "child-ready"
    pidfile = tmp_path / "leader-pid"
    child = (
        "import signal,time,pathlib; "
        f"m=pathlib.Path({str(marker)!r}); "
        'signal.signal(signal.SIGINT,lambda *_:(m.write_text("stopped"),exit(0))); '
        f'pathlib.Path({str(ready)!r}).write_text("ready"); '
        "time.sleep(30)"
    )
    parent = (
        "import os,subprocess,sys,time,pathlib; "
        f"pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid())); "
        f'subprocess.Popen([sys.executable,"-c",{child!r}]); '
        f"r=pathlib.Path({str(ready)!r})\n"
        "while not r.exists(): time.sleep(.01)\n"
        "raise SystemExit(7)"
    )
    try:
        assert run_bounded([sys.executable, "-c", parent], tmp_path, tmp_path / "log", 2) == (
            7,
            False,
        )
        assert marker.exists()
    finally:
        if pidfile.exists():
            try:
                os.killpg(int(pidfile.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_backup_rejects_per_example_rollback_with_unchanged_job_counters(tmp_path):
    manifest = input_manifest()
    job = "stage3_v1--xai--" + "0" * 64

    def partial(name, count):
        source = tmp_path / name
        directory = source / f"results/experiments/{job}/progress/examples"
        directory.mkdir(parents=True)
        state = directory.parent / "state.json"
        state.write_text("{}")
        files = [state]
        for i in range(count):
            p = directory / f"{i:06d}-example.json"
            p.write_text(json.dumps({"index": i}))
            files.append(p)
        out = tmp_path / (name + ".zip")
        write_archive(
            source,
            out,
            files,
            "xai_evaluation_output_manifest.json",
            {
                "kind": "xai_evaluation_output",
                "dataset_id": "sst2",
                "input_id": digest(manifest),
                "job_ids": [job],
                "runtime": None,
                "complete": False,
                "completed_research_jobs": 0,
                "completed_pilot_jobs": 0,
            },
        )
        return out

    store = BackupStore(tmp_path / "store", manifest)
    advanced = partial("advanced", 2)
    saved = store.accept(advanced, receipt(advanced), "fresh")
    older = partial("older", 1)
    with pytest.raises(ValueError, match="example|progress"):
        store.accept(older, receipt(older), "fresh")
    assert store.latest() == saved


def test_cli_wrapper_forwards_child_output_into_notebook_stream(tmp_path, monkeypatch):
    import contextlib
    import io

    from scripts.run_colab_xai_cli import ColabClient

    client = ColabClient("fixture", tmp_path / "logs")
    real_run = subprocess.run

    def run_child(command, **kwargs):
        # Child FD output bypasses Colab's IOPub stream unless explicitly forwarded.
        assert kwargs.get("capture_output") is True
        assert kwargs.get("text") is True
        return real_run(command, **kwargs)

    def local_kernel(arguments, **kwargs):
        source = Path(arguments[arguments.index("-f") + 1]).read_text()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(source, {})
        return out.getvalue()

    monkeypatch.setattr(subprocess, "run", run_child)
    monkeypatch.setattr(client, "call", local_kernel)
    value = client.execute("probe", {"project": str(tmp_path / "remote"), "input_id": "test"})
    assert value["ready"] is False and value["input_id"] == "test"


def test_cli_errors_never_copy_proxy_credentials_into_project_logs(tmp_path, monkeypatch):
    from scripts.run_colab_xai_cli import ColabClient

    secret = "private-proxy-credential"
    message = f"failed https://runtime.example/api?colab-runtime-proxy-token={secret}&content=1"
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr=message)
    )
    client = ColabClient("fixture", tmp_path / "logs")
    with pytest.raises(RuntimeError) as error:
        client.call(["usage"])
    assert secret not in str(error.value)
    assert all(secret not in p.read_text() for p in (tmp_path / "logs").glob("*.log"))


def test_upload_resumes_verified_parts_after_disconnect(tmp_path, monkeypatch):
    from scripts import colab_xai_remote as remote
    from scripts import run_colab_xai_cli as cli

    source = tmp_path / "input.zip"
    source.write_bytes(b"abcdefghijkl")
    original_split = cli.split_parts
    monkeypatch.setattr(
        cli, "split_parts", lambda path, directory: original_split(path, directory, chunk_size=4)
    )
    uploaded = []
    files = {}

    class Client:
        fail = True

        def upload(self, local, destination):
            uploaded.append(destination)
            if self.fail and len(uploaded) == 2:
                raise RuntimeError("Broken pipe")
            files["/" + destination] = Path(local).read_bytes()

        def execute(self, operation, payload):
            if operation == "inspect_transfer":
                valid = [
                    p["path"]
                    for p in payload["parts"]
                    if p["path"] in files
                    and fingerprint_bytes(files[p["path"]]) == {k: p[k] for k in ("size", "sha256")}
                ]
                destination = payload.get("destination")
                return {
                    "complete": destination in files
                    and fingerprint_bytes(files[destination]) == payload["expected"],
                    "valid_parts": valid,
                }
            assert operation == "assemble"
            data = b"".join(files[p["path"]] for p in payload["parts"])
            assert fingerprint_bytes(data) == payload["expected"]
            files[payload["destination"]] = data
            return {"path": payload["destination"], **payload["expected"]}

    def fingerprint_bytes(data):
        import hashlib

        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    client = Client()
    with pytest.raises(RuntimeError, match="Broken pipe"):
        cli.upload_archive(client, source, "fixture", "input", tmp_path)
    first = uploaded[0]
    client.fail = False
    destination = cli.upload_archive(client, source, "fixture", "input", tmp_path)
    assert uploaded.count(first) == 1
    assert files[destination] == source.read_bytes()
    count = len(uploaded)
    cli.upload_archive(client, source, "fixture", "input", tmp_path)
    assert len(uploaded) == count
    assert hasattr(remote, "inspect_transfer")


def test_transfer_inspection_rejects_partial_and_corrupt_parts(tmp_path):
    from scripts import colab_xai_remote as remote

    source = tmp_path / "source"
    source.write_bytes(b"abcdefghijkl")
    parts = split_parts(source, tmp_path / "parts", chunk_size=4)
    Path(parts[1]["path"]).write_bytes(b"xxxx")
    Path(parts[2]["path"]).unlink()
    inspect = getattr(remote, "inspect_transfer", None)
    assert inspect is not None, "Remote transfer validation is missing"
    result = inspect(parts, str(tmp_path / "absent.zip"), fingerprint(source))
    assert result == {"complete": False, "valid_parts": [parts[0]["path"]]}
