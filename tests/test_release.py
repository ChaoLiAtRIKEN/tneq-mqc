import importlib.util
import io
import secrets
import tarfile
import zipfile
from pathlib import Path

import pytest


def load_audit():
    path = Path(__file__).resolve().parents[1] / "tools" / "audit_release.py"
    spec = importlib.util.spec_from_file_location("audit_release", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ext", [".whl", ".tar.gz"])
def test_scanner_rejects_dummy_secret_without_echo(tmp_path, ext):
    audit = load_audit()
    secret = secrets.token_hex(24)
    data = ('MQC3_CLIENT_TOKEN="' + secret + '"').encode()
    artifact = tmp_path / ("package" + ext)
    if ext == ".whl":
        with zipfile.ZipFile(artifact, "w") as z:
            z.writestr("test.py", data)
    else:
        with tarfile.open(artifact, "w:gz") as t:
            member = tarfile.TarInfo("test.py")
            member.size = len(data)
            t.addfile(member, io.BytesIO(data))
    with pytest.raises(SystemExit, match="credential literal") as e:
        audit.scan("test", audit.members(artifact))
    assert secret not in str(e.value)


def test_local_paths_are_checked_by_member_name(tmp_path):
    audit = load_audit()
    archive = tmp_path / "package.whl"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("README.md", "Activate .venv/bin/activate and use .deps/tneq-qc.")
    audit.scan("documentation", audit.members(archive))
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr("nested/.deps/example.py", "")
    with pytest.raises(SystemExit, match="local dependency"):
        audit.scan("private", audit.members(archive))


@pytest.mark.parametrize(
    "name",
    [
        "src/MQC3_CLIENT_TOKEN.txt",
        "data/.env.local",
        "examples/credentials.json",
        "run/transport.pem",
        "raw_shots/samples.csv",
        "job/request.pb",
        "checkpoints/model.npz",
    ],
)
def test_reject_private_artifacts_even_without_recognizable_content(name):
    with pytest.raises(SystemExit, match="private file"):
        load_audit().entry_prefix(name)


def test_audit_refuses_to_scan_a_parent_repository(tmp_path, monkeypatch):
    audit = load_audit()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(audit, "__file__", str(project / "tools" / "audit_release.py"))
    monkeypatch.setattr(audit, "git", lambda *args: str(tmp_path).encode())
    with pytest.raises(SystemExit, match="standalone Git checkout"):
        list(audit.tracked())
