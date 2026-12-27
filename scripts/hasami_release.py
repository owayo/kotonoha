#!/usr/bin/env python3
"""公開済み HSD の更新検出、Release 用の版固定と検証付き取得。"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path

UPSTREAM = "owayo/hasami"
UPSTREAM_GIT = f"https://github.com/{UPSTREAM}"
RELEASE_TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+")
SNAPSHOT_FILE = "hasami-dictionaries.json"
DICTIONARIES = {"ipadic", "ipadic-neologd", "ipadic-neologd-sudachi"}
MAX_METADATA_BYTES = 1024 * 1024
MODEL_RELEASE_ASSETS = {
    SNAPSHOT_FILE,
    "kotonoha-models.tar.gz",
    "kotonoha-models.tar.gz.sha256",
    "SHA256SUMS",
    "kotonoha-x86_64-unknown-linux-gnu.tar.gz",
    "kotonoha-aarch64-unknown-linux-gnu.tar.gz",
    "kotonoha-aarch64-apple-darwin.tar.gz",
    "kotonoha-x86_64-apple-darwin.tar.gz",
    "kotonoha-x86_64-pc-windows-msvc.zip",
}


def gh_json(endpoint: str, *, missing_ok: bool = False):
    """GitHub API の JSON を取得する。

    Returns:
        応答 JSON。許容した 404 は None。

    Raises:
        ValueError: 404 以外の通信・認証エラー。

    """
    result = subprocess.run(["gh", "api", endpoint], capture_output=True, check=False)
    if result.returncode:
        if missing_ok and b"HTTP 404" in result.stderr:
            return None
        raise ValueError(f"GitHub API request failed: {endpoint}")
    return json.loads(result.stdout)


def metadata_asset(repository: str, asset: dict) -> bytes:
    """小さい公開添付を取得して検証する。

    Returns:
        検証した添付のバイト列。

    Raises:
        ValueError: 添付が未完成、過大、サイズ・ハッシュ不一致の場合。

    """
    if not 0 < asset["size"] <= MAX_METADATA_BYTES or asset["state"] != "uploaded":
        raise ValueError("Invalid or incomplete metadata asset")
    result = subprocess.run(
        [
            "gh",
            "api",
            f"repos/{repository}/releases/assets/{int(asset['id'])}",
            "-H",
            "Accept: application/octet-stream",
        ],
        capture_output=True,
        check=True,
    )
    data = result.stdout
    if len(data) != asset["size"]:
        raise ValueError("Metadata asset size mismatch")
    if (
        asset.get("digest")
        and asset["digest"] != "sha256:" + hashlib.sha256(data).hexdigest()
    ):
        raise ValueError("Metadata asset SHA-256 mismatch")
    return data


def validate_snapshot(snapshot: dict) -> dict:
    """版・ファイル名・ハッシュを通信せずに検証する。

    Returns:
        検証した HSD の公開目録。

    Raises:
        ValueError: 公開版、ファイル名、サイズ、ハッシュが不正な場合。

    """
    tag = snapshot["tag"]
    if (
        snapshot["schema_version"] != 1
        or snapshot["repository"] != UPSTREAM
        or not RELEASE_TAG.fullmatch(tag)
        or not re.fullmatch(r"[0-9a-f]{64}", snapshot["catalog_sha256"])
    ):
        raise ValueError("Invalid HSD release identity")
    catalog = snapshot["catalog"]
    entries = catalog["dictionaries"]
    if (
        catalog["hasami_version"] != tag[1:]
        or type(catalog["format_version"]) is not int
        or catalog["format_version"] < 1
        or catalog["recommended"] not in DICTIONARIES
        or len(entries) != len(DICTIONARIES)
        or {entry["name"] for entry in entries} != DICTIONARIES
    ):
        raise ValueError("Invalid HSD release catalog")
    for entry in entries:
        name = entry["name"]
        if (
            entry["file"] not in (f"{name}-{tag[1:]}.hsd", f"{name}.hsd")
            or type(entry["size"]) is not int
            or not 0 < entry["size"] <= 2**32
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Invalid HSD filename, size or SHA-256")
    return catalog


def published_snapshot(tag: str = "") -> dict:
    """Hasami の安定版 Release と公開済みの HSD 添付を照合する。

    Returns:
        公開タグ、目録とその SHA-256 を固定した記録。

    Raises:
        ValueError: タグが不正、未公開、目録と添付が不一致の場合。

    """
    if tag and not RELEASE_TAG.fullmatch(tag):
        raise ValueError("Invalid hasami tag")
    endpoint = f"repos/{UPSTREAM}/releases/" + (f"tags/{tag}" if tag else "latest")
    release = gh_json(endpoint)
    if release["draft"] or release["prerelease"]:
        raise ValueError("HSD updates require a published stable release")
    release_tag = release["tag_name"]
    if not RELEASE_TAG.fullmatch(release_tag) or (tag and tag != release_tag):
        raise ValueError("Invalid or unexpected hasami release tag")
    assets = {asset["name"]: asset for asset in release["assets"]}
    # 旧名は版付き目録がない場合に限って使い、検証失敗時には再試行しない。
    catalog_asset = assets.get(f"dictionaries-{release_tag[1:]}.json")
    if catalog_asset is None:
        catalog_asset = assets.get("dictionaries.json")
    if catalog_asset is None:
        raise ValueError(f"Missing HSD catalog for {release_tag}")
    data = metadata_asset(UPSTREAM, catalog_asset)
    snapshot = dict(
        schema_version=1,
        repository=UPSTREAM,
        tag=release_tag,
        catalog_sha256=hashlib.sha256(data).hexdigest(),
        catalog=json.loads(data),
    )
    catalog = validate_snapshot(snapshot)
    for entry in catalog["dictionaries"]:
        asset = assets.get(entry["file"])
        if (
            asset is None
            or asset["state"] != "uploaded"
            or asset["size"] != entry["size"]
            or (asset.get("digest") and asset["digest"] != "sha256:" + entry["sha256"])
        ):
            raise ValueError("Published HSD asset differs from the catalog")
    return snapshot


def pin_dependency(snapshot: dict, manifest: Path) -> None:
    """検証済み HSD のタグへ hasami のタグまたは固定コミットをそろえる。

    Raises:
        ValueError: HSD 記録や既存の hasami 指定が想定した形式でない場合。

    """
    validate_snapshot(snapshot)
    source = manifest.read_text(encoding="utf-8")
    expected = tomllib.loads(source)
    dependency = expected["workspace"]["dependencies"]["hasami"]
    selector = None
    if isinstance(dependency, dict):
        if isinstance(dependency.get("tag"), str) and "rev" not in dependency:
            selector = "tag"
        elif (
            isinstance(dependency.get("rev"), str)
            and re.fullmatch(r"[0-9a-fA-F]{40}", dependency["rev"])
            and "tag" not in dependency
        ):
            selector = "rev"
    if (
        not isinstance(dependency, dict)
        or dependency.get("git") != UPSTREAM_GIT
        or selector is None
        or {"branch", "path"}.intersection(dependency)
    ):
        raise ValueError("Expected a tagged or full-commit hasami git dependency")
    del dependency[selector]
    dependency["tag"] = snapshot["tag"]
    section = re.search(
        r"(?ms)^\[workspace\.dependencies\][^\S\n]*\n(?:(?!^\[).)*", source
    )
    if section is None:
        raise ValueError("Expected [workspace.dependencies]")
    entry = re.search(r"(?m)^hasami[ \t]*=[ \t]*\{[^\n]*", section[0])
    if entry is None:
        raise ValueError("Expected an inline hasami dependency")
    pinned, count = re.subn(
        rf'\b{selector}([ \t]*=[ \t]*)"[^"\n]*"',
        lambda match: f'tag{match[1]}"{snapshot["tag"]}"',
        entry[0],
    )
    start = section.start() + entry.start()
    end = section.start() + entry.end()
    updated = source[:start] + pinned + source[end:]
    if count != 1 or tomllib.loads(updated) != expected:
        raise ValueError("Failed to pin only the hasami tag")
    if updated != source:
        manifest.write_text(updated, encoding="utf-8", newline="\n")


def locked_dependency(lockfile: Path) -> dict:
    """Cargo.lock に記録された hasami のパッケージを取り出す。

    Returns:
        hasami のパッケージの記録。

    Raises:
        ValueError: hasami の記録がない、または複数ある場合。

    """
    lock = tomllib.loads(lockfile.read_text(encoding="utf-8"))
    packages = [p for p in lock.get("package", []) if p.get("name") == "hasami"]
    if len(packages) != 1:
        raise ValueError("Expected exactly one hasami package in Cargo.lock")
    return packages[0]


def locks_release(package: dict, snapshot: dict) -> bool:
    """ロックされた hasami が検証済みタグの公開版かを調べる。

    Returns:
        取得元のタグ・コミットとクレートの版が記録と一致する場合は True。

    """
    catalog = validate_snapshot(snapshot)
    source = (
        rf"git\+{re.escape(UPSTREAM_GIT)}"
        rf"\?tag={re.escape(snapshot['tag'])}#[0-9a-f]{{40}}"
    )
    return (
        package.get("version") == catalog["hasami_version"]
        and isinstance(package.get("source"), str)
        and re.fullmatch(source, package["source"]) is not None
    )


def pin_release_dependency(snapshot: dict, manifest: Path) -> None:
    """Cargo.toml と Cargo.lock の hasami を検証済みタグへそろえる。

    `cargo update --workspace` はワークスペース外のロックを保つので、
    新しいタグが共有依存の最低版を上げると解決できない。そこで lock が
    固定したタグを指していなければ `cargo update -p hasami` で hasami を
    保守的に更新し、新しいタグの解決に必要な共有依存の更新だけを許す。
    途中で失敗したら両ファイルを元の内容へ戻す。

    Raises:
        ValueError: 更新後の Cargo.lock が検証済みタグを指さない場合。

    """
    lockfile = manifest.with_name("Cargo.lock")
    originals = {path: path.read_bytes() for path in (manifest, lockfile)}
    current = locked_dependency(lockfile)
    try:
        pin_dependency(snapshot, manifest)
        if locks_release(current, snapshot):
            return
        manifest_path = manifest.resolve()
        # cargo の設定の探索を、呼び出し元の作業ディレクトリに左右させない。
        subprocess.run(
            ["cargo", "update", "--manifest-path", str(manifest_path), "-p", "hasami"],
            cwd=manifest_path.parent,
            check=True,
        )
        if not locks_release(locked_dependency(lockfile), snapshot):
            raise ValueError("Cargo.lock does not pin the verified hasami release")
    except BaseException:
        for path, data in originals.items():
            path.write_bytes(data)
        raise


def dictionary_identity(snapshot: dict) -> tuple:
    """HSD の内容に基づく識別値を作る。

    Returns:
        形式、推奨辞書、各辞書のサイズ・SHA-256 の組。

    """
    catalog = validate_snapshot(snapshot)
    return (
        catalog["format_version"],
        catalog["recommended"],
        tuple(
            sorted((e["name"], e["size"], e["sha256"]) for e in catalog["dictionaries"])
        ),
    )


def rebuild_required(candidate: dict, released: dict | None) -> bool:
    """最後に公開できたモデルと比較する。

    Returns:
        初回または HSD に変更がある場合は True。古い通知で辞書を巻き戻さない。
        失敗したビルドは処理済みにしない。

    """
    identity = dictionary_identity(candidate)
    if released is None:
        return True
    previous_identity = dictionary_identity(released)
    candidate_version = tuple(map(int, candidate["tag"][1:].split(".")))
    released_version = tuple(map(int, released["tag"][1:].split(".")))
    return candidate_version >= released_version and identity != previous_identity


def last_model_snapshot(repository: str) -> dict | None:
    """Kotonoha の最新公開 Release に添付した HSD の記録を読む。

    Returns:
        全添付が揃った Release の記録。初回・添付途中は None。

    Raises:
        ValueError: リポジトリ名または公開記録が不正な場合。

    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid model repository")
    release = gh_json(f"repos/{repository}/releases/latest", missing_ok=True)
    if release is None:
        return None
    asset = next((a for a in release["assets"] if a["name"] == SNAPSHOT_FILE), None)
    if asset is None:
        return None
    # 添付途中の Release を完了済みとして扱わない。
    if not MODEL_RELEASE_ASSETS.issubset(
        {a["name"] for a in release["assets"] if a["state"] == "uploaded"}
    ):
        return None
    snapshot = json.loads(metadata_asset(repository, asset))
    validate_snapshot(snapshot)
    return snapshot


def verify_dictionary(path: Path, entry: dict) -> bool:
    """辞書の実体を公開目録と照合する。

    Returns:
        サイズ・SHA-256 が一致するファイルがあれば True。

    """
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def download_dictionary(snapshot: dict, output: Path) -> Path:
    """推奨 HSD を固定タグから取得して検証する。

    Returns:
        取得または再利用した検証済み HSD のパス。

    Raises:
        ValueError: 既存ファイルが異なる、取得物の検証が失敗した場合。

    """
    catalog = validate_snapshot(snapshot)
    entry = next(
        e for e in catalog["dictionaries"] if e["name"] == catalog["recommended"]
    )
    output.mkdir(parents=True, exist_ok=True)
    target = output / entry["file"]
    if target.exists():
        if verify_dictionary(target, entry):
            return target
        raise ValueError("Existing HSD differs from the pinned release")
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        path = Path(temporary) / entry["file"]
        assert path.resolve().is_relative_to(output.resolve())
        subprocess.run(
            [
                "gh",
                "release",
                "download",
                snapshot["tag"],
                "--repo",
                UPSTREAM,
                "--pattern",
                entry["file"],
                "--output",
                str(path),
            ],
            check=True,
        )
        if not verify_dictionary(path, entry):
            raise ValueError("Downloaded HSD size or SHA-256 mismatch")
        path.replace(target)
    return target


def main():
    """更新確認は読み取りのみ。Release の起動はワークフロー側で行う。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY", "owayo/kotonoha")
    )
    check.add_argument("--tag", default="")
    snapshot = commands.add_parser("snapshot")
    snapshot.add_argument("--tag", default="")
    snapshot.add_argument("--output", type=Path, required=True)
    pin = commands.add_parser("pin-dependency")
    pin.add_argument("--snapshot", type=Path, required=True)
    pin.add_argument("--manifest", type=Path, required=True)
    download = commands.add_parser("download")
    download.add_argument("--snapshot", type=Path, required=True)
    download.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            candidate = published_snapshot(args.tag)
            changed = rebuild_required(candidate, last_model_snapshot(args.repository))
            print(f"changed={str(changed).lower()}")
            print(f"hasami_tag={candidate['tag']}")
        elif args.command == "snapshot":
            record = published_snapshot(args.tag)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        elif args.command == "pin-dependency":
            record = json.loads(args.snapshot.read_text(encoding="utf-8"))
            pin_release_dependency(record, args.manifest)
        else:
            record = json.loads(args.snapshot.read_text(encoding="utf-8"))
            path = download_dictionary(record, args.output_dir)
            print(f"dictionary_path={path.resolve().as_posix()}")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        StopIteration,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"HSD release verification failed: {error}\n")


if __name__ == "__main__":
    main()
