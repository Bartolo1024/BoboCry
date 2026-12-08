"""Acquisition with immutable revisions, safe archives and per-source failure isolation."""

import argparse
import contextlib
import datetime as dt
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from infant_cry.common import ROOT, checksum, write_json, write_jsonl

REGISTRY = ROOT / "configs/datasets.yaml"
STATUSES = {
    "downloaded",
    "partially_downloaded",
    "authentication_required",
    "manual_access_required",
    "license_restricted",
    "unavailable",
    "failed",
}


def registry():
    # JSON is a YAML 1.2 subset: acquisition can run before dependencies are installed.
    return json.loads(REGISTRY.read_text())


def space(path, required):
    free = shutil.disk_usage(path).free
    if required + 1024**3 > free:
        raise OSError(
            f"Need {required / 1024**3:.2f} GiB plus 1 GiB reserve; free {free / 1024**3:.2f} GiB"
        )


def request_json(url, headers=None):
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers or {}), timeout=30
    ) as r:
        return json.load(r)


def download(url, target, expected_sha256=None, attempts=3):
    """Resume only with a server validator; verify lengths before atomic publication."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and expected_sha256 and checksum(target) == expected_sha256:
        return
    part = target.with_suffix(target.suffix + ".part")
    meta = target.with_suffix(target.suffix + ".http.json")
    for attempt in range(attempts):
        try:
            old = json.loads(meta.read_text()) if meta.exists() else {}
            offset = part.stat().st_size if part.exists() and old.get("validator") else 0
            headers = {"User-Agent": "infant-cry-research/0.1"}
            if offset:
                headers.update({"Range": f"bytes={offset}-", "If-Range": old["validator"]})
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as r:
                append = r.status == 206 and offset > 0
                if append and not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected Content-Range")
                length = int(r.headers.get("Content-Length", 0))
                space(target.parent, length)
                write_json(
                    meta, {"validator": r.headers.get("ETag") or r.headers.get("Last-Modified")}
                )
                with part.open("ab" if append else "wb") as f:
                    shutil.copyfileobj(r, f, length=1024 * 1024)
                if length and part.stat().st_size != length + (offset if append else 0):
                    raise OSError("Incomplete HTTP body")
            if expected_sha256 and checksum(part) != expected_sha256:
                part.unlink()
                raise ValueError("SHA256 mismatch")
            part.replace(target)
            return
        except (OSError, ValueError, urllib.error.URLError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def safe_extract(archive, destination):
    """Reject traversal, symlinks, encryption, oversized expansion and CRC errors."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        total = sum(i.file_size for i in z.infolist())
        space(destination, total)
        for item in z.infolist():
            name = PurePosixPath(item.filename.replace("\\", "/"))
            mode = item.external_attr >> 16
            if (
                name.is_absolute()
                or ".." in name.parts
                or ":" in str(name)
                or stat.S_ISLNK(mode)
                or item.flag_bits & 1
            ):
                raise ValueError("Unsafe archive member")
            out = (destination / str(name)).resolve()
            if not out.is_relative_to(destination):
                raise ValueError("Archive escapes destination")
        bad = z.testzip()
        if bad:
            raise ValueError("Corrupt ZIP member")
        for item in z.infolist():
            out = destination / item.filename
            if item.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def inventory(path):
    return [
        {"path": str(p.relative_to(path)), "bytes": p.stat().st_size, "sha256": checksum(p)}
        for p in sorted(path.rglob("*"))
        if p.is_file()
        and not any(x in p.parts for x in (".git", ".cache"))
        and not p.name.endswith((".part", ".http.json"))
    ]


def github(entry, dest):
    repo = entry["repo_id"]
    api = "https://api.github.com/repos/" + repo
    meta = request_json(api)
    revision = (
        entry.get("github_revision")
        or request_json(api + "/commits/" + meta["default_branch"])["sha"]
    )
    entry["github_revision"] = revision
    entry["version"] = revision
    tree = request_json(api + f"/git/trees/{revision}?recursive=1")
    if tree.get("truncated"):
        raise ValueError("GitHub tree truncated; cannot establish complete inventory")
    size = sum(x.get("size", 0) for x in tree["tree"])
    entry["estimated_download_bytes"] = size
    space(dest, size * 3)
    write_json(dest / "github_metadata.json", meta)
    write_json(dest / "github_tree.json", tree)
    archive = dest / f"{revision}.zip"
    if archive.exists() and not zipfile.is_zipfile(archive):
        archive.replace(archive.with_suffix(".corrupt"))
    if not archive.exists():
        download(f"https://api.github.com/repos/{repo}/zipball/{revision}", archive)
    safe_extract(archive, dest / "repository")
    files = [x for x in tree["tree"] if x["type"] == "blob"]
    roots = list((dest / "repository").iterdir())
    if len(roots) != 1:
        raise ValueError("Ambiguous GitHub extraction root")
    for f in files:
        p = roots[0] / f["path"]
        if not p.is_file() or p.stat().st_size != f["size"]:
            raise ValueError("GitHub file size mismatch")
        if p.stat().st_size < 1024 and p.read_bytes().startswith(b"version https://git-lfs"):
            raise ValueError("Git LFS pointer requires object download; incomplete dataset")


def hf(entry, dest, repo_id=None):
    from huggingface_hub import HfApi, snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    repo_id = repo_id or entry["repo_id"]
    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=True, revision=entry.get("hf_revision"))
    entry["hf_revision"] = info.sha
    entry["version"] = info.sha
    files = [{"path": f.rfilename, "bytes": f.size} for f in info.siblings]
    size = sum(f["bytes"] or 0 for f in files)
    entry["estimated_download_bytes"] = size
    space(dest, size * 2)
    write_json(dest / "remote_inventory.json", {"sha": info.sha, "files": files})
    snapshot_download(
        repo_id, repo_type="dataset", revision=info.sha, local_dir=dest / "snapshot", max_workers=4
    )
    for f in files:
        p = dest / "snapshot" / f["path"]
        if not p.is_file() or (f["bytes"] is not None and p.stat().st_size != f["bytes"]):
            raise ValueError("Incomplete Hugging Face snapshot")
    for p in (dest / "snapshot").rglob("*.zip"):
        safe_extract(p, dest / "extracted" / p.stem)


def kaggle(entry, dest):
    # Import only after connectivity check; Kaggle may authenticate on import.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    request = ApiGetDatasetRequest()
    request.owner_slug, request.dataset_slug = entry["repo_id"].split("/")
    with api.build_kaggle_client() as client:
        meta = client.datasets.dataset_api_client.get_dataset(request)
    metadata_path = api.dataset_metadata(entry["repo_id"], str(dest))
    metadata = json.loads(Path(metadata_path).read_text())
    entry["license"] = metadata.get("licenses") or "unverified; inspect official metadata"
    write_json(dest / "official_metadata.json", json.loads(meta.to_json()))
    size = getattr(meta, "total_bytes", 0) or 0
    entry["estimated_download_bytes"] = size or None
    if not size:
        raise ValueError(
            "Kaggle did not supply total_bytes; inspect metadata before large download"
        )
    space(dest, int(size) * 3)
    version = entry.get("version") or getattr(meta, "current_version_number", None)
    if version is None:
        raise ValueError("Kaggle version unavailable; cannot pin acquisition")
    entry["version"] = version
    ref = entry["repo_id"] + "/" + str(version)
    # Force=False lets the official client reuse complete downloads and resume where supported.
    api.dataset_download_files(ref, path=str(dest), force=False, quiet=True, unzip=False)
    archives = list(dest.glob("*.zip"))
    if not archives:
        raise ValueError("No Kaggle archive returned")
    for p in archives:
        safe_extract(p, dest / "extracted")


def roboflow(entry, dest):
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        return (
            "authentication_required",
            "Set ROBOFLOW_API_KEY from your official account, then retry.",
        )
    # Official REST export; URLs containing credentials are never logged or persisted.
    base = f"https://api.roboflow.com/{entry['workspace']}/{entry['project']}/{entry['version_number']}/folder"
    result = request_json(base + "?" + urllib.parse.urlencode({"api_key": key}))
    export = result.get("export", {})
    link = export.get("link")
    if not link:
        raise ValueError("Roboflow export not ready; retry later")
    download(link, dest / "images.zip")
    safe_extract(dest / "images.zip", dest / "images")
    entry["version"] = entry["version_number"]
    return "downloaded", "Image export acquired; keep separate from audio."


def attempt(name, entry, retries=3):
    dest = ROOT / entry["path"]
    dest.mkdir(parents=True, exist_ok=True)
    if entry["provider"] == "local":
        receipt_path = dest / "import_receipt.json"
        if not receipt_path.exists():
            return (
                "manual_access_required",
                "Supply the local archive and run scripts/import_supplied_archives.py.",
            )
        receipt = json.loads(receipt_path.read_text())
        manifest = dest / "checksums.jsonl"
        if not manifest.exists() or checksum(manifest) != receipt["checksums_sha256"]:
            return "failed", "Local import inventory is missing or changed; inspect the import."
        return (
            "downloaded",
            "Local archive imported; annotation/license review remains separate from acquisition.",
        )
    if entry["provider"] == "manual":
        if (dest / "import_receipt.json").exists():
            return "downloaded", "Authorized local import; see receipt."
        return (
            "manual_access_required",
            "Request INAOE permission; use scripts/import_manual.py after authorization.",
        )
    if entry.get("status") == "downloaded" and entry.get("manifest_sha256"):
        m = ROOT / "data/manifests" / f"{name}_checksums.jsonl"
        if m.exists() and checksum(m) == entry["manifest_sha256"]:
            rows = [json.loads(x) for x in m.read_text().splitlines()]
            if rows and all(
                (dest / r["path"]).is_file() and checksum(dest / r["path"]) == r["sha256"]
                for r in rows
            ):
                return "downloaded", "Verified existing files; skipped download."
    host = {
        "github": "api.github.com",
        "github_hf": "api.github.com",
        "kaggle": "www.kaggle.com",
        "hf": "huggingface.co",
        "roboflow": "api.roboflow.com",
        "direct": urllib.parse.urlparse(entry["source"]).hostname,
    }[entry["provider"]]
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        return (
            "failed",
            f"Network DNS unavailable for {host}; rerun --resume in a network-enabled shell.",
        )
    for i in range(retries):
        try:
            provider = entry["provider"]
            if provider in ("github", "github_hf"):
                github(entry, dest)
                if provider == "github_hf":
                    hf(entry, dest / "audio", entry["hf_id"])
            elif provider == "hf":
                hf(entry, dest)
            elif provider == "kaggle":
                # Suppress SDK output, which can include authorization URLs or credentials.
                with (
                    open(os.devnull, "w") as null,
                    contextlib.redirect_stdout(null),
                    contextlib.redirect_stderr(null),
                ):
                    kaggle(entry, dest)
            elif provider == "direct":
                if not entry.get("expected_sha256") or entry.get("license") in (None, "unverified"):
                    return (
                        "license_restricted",
                        "Direct sources require verified license and upstream SHA256 in registry.",
                    )
                filename = entry.get("filename", "download.zip")
                if Path(filename).name != filename:
                    raise ValueError("Direct filename must be a basename")
                target = dest / filename
                download(entry["source"], target, entry["expected_sha256"])
                if zipfile.is_zipfile(target):
                    safe_extract(target, dest / "extracted")
            elif provider == "roboflow":
                return roboflow(entry, dest)
            return (
                (
                    "partially_downloaded",
                    "Complete public snapshot; full commercial collection not acquired.",
                )
                if entry.get("public_subset")
                else ("downloaded", "Remote snapshot and file inventory verified.")
            )
        except (Exception, SystemExit) as exc:
            code = getattr(
                getattr(exc, "response", None), "status_code", getattr(exc, "code", None)
            )
            kind = type(exc).__name__
            if isinstance(exc, SystemExit) and entry["provider"] == "kaggle":
                return (
                    "authentication_required",
                    "Use kaggle auth login or an official KAGGLE_API_TOKEN and retry.",
                )
            if code in (401, 403) or kind in ("GatedRepoError",):
                return (
                    "authentication_required",
                    "Use official authentication and accept/request access on the source page.",
                )
            if code == 404:
                return "unavailable", "Source returned 404; check source identifier and access."
            if isinstance(exc, ModuleNotFoundError):
                return "failed", "Required dependency missing; run scripts/setup_environment.py."
            if i + 1 == retries:
                # Do not log exception strings: SDK errors may include signed URLs/tokens.
                return (
                    "failed",
                    f"{kind} during acquisition. Check dependency versions, access, disk space and source metadata.",
                )
            time.sleep(2**i)


def report(data):
    lines = [
        "# Dataset acquisition",
        "",
        "Generated from actual acquisition attempts; zero files is not a successful download.",
        "",
        "| Dataset | Status | Local files | Bytes | Detail |",
        "|---|---|---:|---:|---|",
    ]
    for name, e in data["datasets"].items():
        lines.append(
            f"| {name} | {e['status']} | {e.get('observed_files', 0)} | {e.get('observed_bytes', 0)} | {e.get('last_message', 'Not attempted')} |"
        )
    lines += [
        "",
        "## Source evidence and access procedures",
        "",
        "See [source research](source_research.md) for verified source pages, licenses, restrictions, category uncertainty and access procedures.",
        "",
        "Run `python scripts/download_datasets.py --resume` after enabling shell DNS and HTTPS. No dataset credentials are included in this report.",
        "",
        "Versions, remote estimates and checksums are recorded when obtainable. Unknown sizes/counts/labels remain unknown; declared source counts are not local measurements.",
        "",
        "Local raw data, metadata and checksum manifests are ignored by Git. Run validation after acquisition to inspect audio and prepare labels.",
    ]
    (ROOT / "reports/dataset_acquisition.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--dataset", choices=list(registry()["datasets"]))
    g.add_argument("--list", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--resume", action="store_true")
    args = p.parse_args()
    data = registry()
    if args.list or args.status:
        for name, e in data["datasets"].items():
            print(f"{name}: {e['status']} | {e['source']}")
        return 0
    if (ROOT / ".env").is_file():
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env", override=False, interpolate=False)
    names = [args.dataset] if args.dataset else list(data["datasets"])
    for name in names:
        e = data["datasets"][name]
        state, message = attempt(name, e)
        files = inventory(ROOT / e["path"])
        if state == "failed" and any(
            Path(f["path"]).suffix.lower() in {".wav", ".flac", ".mp3", ".caf", ".3gp"}
            for f in files
        ):
            state = "partially_downloaded"
        e.update(
            status=state,
            last_message=message,
            attempted_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            observed_files=len(files),
            observed_bytes=sum(x["bytes"] for x in files),
        )
        manifest = ROOT / "data/manifests" / f"{name}_checksums.jsonl"
        write_jsonl(manifest, files)
        e["manifest_sha256"] = checksum(manifest)
        write_json(REGISTRY, data)
        log = ROOT / "artifacts/acquisition.jsonl"
        with log.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "dataset": name,
                        "status": state,
                        "message": message,
                        "time": e["attempted_at"],
                    }
                )
                + "\n"
            )
        print(f"{name}: {state} — {message}")
    report(data)
    return 0 if all(data["datasets"][n]["status"] == "downloaded" for n in names) else 2


if __name__ == "__main__":
    raise SystemExit(main())
