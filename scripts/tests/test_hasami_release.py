"""HSD 更新の検出と、破損・添付途中・通信障害での停止を検査する。"""

import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hasami_release as hsd


def snapshot():
    """独立に作成した小さい HSD 目録を作る。

    Returns:
        検証に使う公開記録の形式を持つ辞書。

    """
    return {
        "schema_version": 1,
        "repository": hsd.UPSTREAM,
        "tag": "v26.10.100",
        "catalog_sha256": "a" * 64,
        "catalog": {
            "hasami_version": "26.10.100",
            "format_version": 5,
            "recommended": "ipadic-neologd-sudachi",
            "dictionaries": [
                {
                    "name": name,
                    "file": name + ".hsd",
                    "size": 3,
                    "sha256": hashlib.sha256(b"abc").hexdigest(),
                }
                for name in sorted(hsd.DICTIONARIES)
            ],
        },
    }


def upstream_release(record: dict, catalog_file: str) -> dict:
    """目録と、その記載どおりの HSD を添付した公開版を作る。

    Returns:
        GitHub API の応答を模した Release の情報。

    """
    return {
        "tag_name": record["tag"],
        "draft": False,
        "prerelease": False,
        "assets": [{"name": catalog_file}]
        + [
            dict(
                name=e["file"],
                size=e["size"],
                state="uploaded",
                digest="sha256:" + e["sha256"],
            )
            for e in record["catalog"]["dictionaries"]
        ],
    }


def workspace_manifest(tag: str = "v26.10.99") -> str:
    """タグで hasami を固定したワークスペースの Cargo.toml を作る。

    Returns:
        [workspace.dependencies] だけを持つ manifest の内容。

    """
    return (
        "[workspace.dependencies]\n"
        f'hasami = {{ git = "{hsd.UPSTREAM_GIT}", tag = "{tag}" }}\n'
    )


def locked_hasami(tag: str = "v26.10.99", version: str | None = None) -> str:
    """Cargo.lock の hasami の記録を作る。

    Returns:
        指定のタグとコミットを取得元に持つ [[package]] の内容。

    """
    return (
        f'[[package]]\nname = "hasami"\nversion = "{version or tag[1:]}"\n'
        f'source = "git+{hsd.UPSTREAM_GIT}?tag={tag}#{"c" * 40}"\n'
    )


def lockfile(tag: str = "v26.10.99", version: str | None = None) -> str:
    """無関係な依存と hasami を 1 つずつ記録した小さい Cargo.lock を作る。

    Returns:
        hasami を指定のタグに固定した Cargo.lock の内容。

    """
    return (
        "version = 4\n\n"
        '[[package]]\nname = "app"\nversion = "0.1.0"\n'
        'dependencies = [\n "hasami",\n "other",\n]\n\n'
        f"{locked_hasami(tag, version)}\n"
        '[[package]]\nname = "other"\nversion = "1.0.0"\n'
        'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
    )


def publish_crate(registry: Path, name: str, version: str) -> None:
    """local-registry の索引へ、依存を持たない版を追記する。

    解決だけを確かめるので、取得時に使う .crate の実体は置かない。
    索引の配置は 4 文字以上の名前だけを扱う。

    """
    path = registry / "index" / name[:2] / name[2:4] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "name": name,
        "vers": version,
        "deps": [],
        "cksum": hashlib.sha256(f"{name}-{version}".encode()).hexdigest(),
        "features": {},
        "yanked": False,
    }
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entry) + "\n")


def tag_hasami(repository: Path, version: str, shared: str) -> str:
    """一時的な上流へ、共有依存の要求を変えた hasami の版をタグ付きで置く。

    Returns:
        タグが指すコミットの SHA。

    """
    (repository / "src").mkdir(parents=True, exist_ok=True)
    (repository / "src" / "lib.rs").write_text("", encoding="utf-8")
    (repository / "Cargo.toml").write_text(
        f'[package]\nname = "hasami"\nversion = "{version}"\nedition = "2024"\n\n'
        f'[dependencies]\nshared = "{shared}"\n\n[features]\nanalyzer = []\n',
        encoding="utf-8",
        newline="\n",
    )
    for command in (["add", "-A"], ["commit", "-m", version], ["tag", f"v{version}"]):
        subprocess.run(
            ["git", *command], cwd=repository, check=True, capture_output=True
        )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def create_workspace(workspace: Path, registry: Path, upstream: str) -> None:
    """共有依存・無関係な依存と hasami を使う最小のワークスペースを作る。"""
    files = {
        ".cargo/config.toml": (
            '[source.crates-io]\nreplace-with = "fixture"\n\n'
            f"[source.fixture]\nlocal-registry = {json.dumps(registry.as_posix())}\n"
        ),
        "Cargo.toml": (
            '[workspace]\nmembers = ["app"]\nresolver = "2"\n\n'
            "[workspace.dependencies]\n"
            f'hasami = {{ git = "{upstream}", tag = "v26.10.99", '
            'default-features = false, features = ["analyzer"] }\n'
        ),
        "app/Cargo.toml": (
            '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2024"\n\n'
            '[dependencies]\nhasami.workspace = true\nother = "1.0.0"\n'
            'shared = "1.0.1"\n'
        ),
        "app/src/lib.rs": "",
    }
    for name, content in files.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


class HasamiReleaseTests(unittest.TestCase):
    """自動 Release の判定と、固定した公開物の検証。"""

    def test_workspace_manifest_accepts_release_dependency_pin(self):
        """実際の依存設定をRelease準備へ渡し、タグ以外の設定を保持する。"""
        source_manifest = Path(__file__).resolve().parents[2] / "Cargo.toml"
        source = source_manifest.read_text(encoding="utf-8")
        record = snapshot()
        expected = tomllib.loads(source)
        expected["workspace"]["dependencies"]["hasami"].pop("rev", None)
        expected["workspace"]["dependencies"]["hasami"]["tag"] = record["tag"]

        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            manifest.write_text(source, encoding="utf-8")
            hsd.pin_dependency(record, manifest)
            self.assertEqual(
                tomllib.loads(manifest.read_text(encoding="utf-8")), expected
            )

        self.assertEqual(source_manifest.read_text(encoding="utf-8"), source)

    def test_dependency_pin_changes_only_the_workspace_hasami_tag(self):
        """別セクション・コメント・他の依存を保持し、検証済みのタグだけを採用する。"""
        source = (
            '[package]\nname = "example"\nversion = "0.1.0"\n'
            '[dependencies]\nhasami = { version = "1" }\n'
            "[workspace.dependencies]\n"
            '# hasami = { tag = "v0.0.0" }\n'
            'hasami = { git = "https://github.com/owayo/hasami", '
            'tag = "v26.10.99", default-features = false, features = ["analyzer"] }\n'
            'other = { git = "https://example.com/other", tag = "v1" }\n'
            '[workspace.metadata]\ntag = "unchanged"\n'
        )
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            manifest.write_text(source, encoding="utf-8")
            hsd.pin_dependency(snapshot(), manifest)
            updated = manifest.read_text(encoding="utf-8")
            self.assertEqual(updated, source.replace('"v26.10.99"', '"v26.10.100"'))
            self.assertEqual(
                tomllib.loads(updated)["workspace"]["dependencies"]["hasami"]["tag"],
                snapshot()["tag"],
            )
            # 同じタグなら書き直さない。
            with patch.object(Path, "write_text") as write:
                hsd.pin_dependency(snapshot(), manifest)
            write.assert_not_called()

    def test_full_commit_pin_returns_to_the_verified_release_tag(self):
        """完全なコミット固定からタグへ戻し、feature・別の依存・コメントを保つ。"""
        for revision in ["a1" * 20, "A1" * 20]:
            source = (
                "[workspace.dependencies]\n"
                f'# hasami = {{ rev = "{revision}" }}\n'
                'hasami = { git = "https://github.com/owayo/hasami", '
                f'rev = "{revision}", default-features = false, '
                'features = ["analyzer"] } # preserved\n'
                f'other = {{ rev = "{revision}" }}\n'
            )
            expected = source.replace(
                f'rev = "{revision}", default-features',
                f'tag = "{snapshot()["tag"]}", default-features',
            )
            with tempfile.TemporaryDirectory() as temporary:
                manifest = Path(temporary) / "Cargo.toml"
                manifest.write_text(source, encoding="utf-8")
                hsd.pin_dependency(snapshot(), manifest)
                self.assertEqual(manifest.read_text(encoding="utf-8"), expected)
                dependency = tomllib.loads(expected)["workspace"]["dependencies"][
                    "hasami"
                ]
                self.assertNotIn("rev", dependency)
                self.assertEqual(dependency["tag"], snapshot()["tag"])

    def test_invalid_dependency_pin_does_not_change_the_manifest(self):
        """別の取得元や競合する指定、想定外の TOML は書き換える前に拒否する。"""
        entries = [
            'hasami = "1"',
            'hasami = { git = "https://example.com/other", tag = "v1" }',
            'hasami = { git = "https://github.com/owayo/hasami", rev = "abc" }',
            'hasami = { git = "https://github.com/owayo/hasami", rev = "main" }',
            (
                'hasami = { git = "https://github.com/owayo/hasami", '
                f'rev = "{"a" * 40}", branch = "main" }}'
            ),
            (
                'hasami = { git = "https://github.com/owayo/hasami", '
                f'rev = "{"a" * 40}", path = "other" }}'
            ),
            (
                'hasami = { git = "https://github.com/owayo/hasami", '
                f'rev = "{"a" * 40}", tag = "v1" }}'
            ),
            'hasami = { git = "https://github.com/owayo/hasami", '
            'tag = "v1", branch = "main" }',
            'hasami = { git = "https://github.com/owayo/hasami", '
            'tag = "v1", rev = "abc" }',
            'hasami = { git = "https://github.com/owayo/hasami", '
            'tag = "v1", path = "other" }',
            "[workspace.dependencies.hasami]\n"
            'git = "https://github.com/owayo/hasami"\ntag = "v1"',
        ]
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            for entry in entries:
                with self.subTest(entry=entry):
                    source = "[workspace.dependencies]\n" + entry + "\n"
                    manifest.write_text(source, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        hsd.pin_dependency(snapshot(), manifest)
                    self.assertEqual(manifest.read_text(encoding="utf-8"), source)

    def test_dependency_pin_cli_uses_and_validates_the_saved_snapshot(self):
        """通信せず保存した HSD の版を採用し、不正な記録で manifest を更新しない。"""
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            lock = Path(temporary) / "Cargo.lock"
            record = Path(temporary) / "hsd.json"
            source = (
                "[workspace.dependencies]\n"
                'hasami = { git = "https://github.com/owayo/hasami", '
                'tag = "v26.10.99" }\n'
            )
            manifest.write_text(source, encoding="utf-8")
            lock.write_text(lockfile(), encoding="utf-8")
            record.write_text(json.dumps(snapshot()), encoding="utf-8")
            command = [
                "hasami_release.py",
                "pin-dependency",
                "--snapshot",
                str(record),
                "--manifest",
                str(manifest),
            ]

            def cargo(_command, **_kwargs):
                lock.write_text(lockfile(snapshot()["tag"]), encoding="utf-8")

            with (
                patch.object(sys, "argv", command),
                patch.object(hsd, "gh_json") as fetch,
                patch.object(hsd.subprocess, "run", side_effect=cargo) as run,
            ):
                hsd.main()
            fetch.assert_not_called()
            run.assert_called_once()
            self.assertIn('tag = "v26.10.100"', manifest.read_text(encoding="utf-8"))
            self.assertEqual(lock.read_text(encoding="utf-8"), lockfile("v26.10.100"))
            before = (manifest.read_bytes(), lock.read_bytes())
            invalid = snapshot()
            invalid["tag"] = "../main"
            record.write_text(json.dumps(invalid), encoding="utf-8")
            snapshot_before = record.read_bytes()
            with (
                patch.object(sys, "argv", command),
                patch.object(hsd.subprocess, "run") as run,
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit) as error,
            ):
                hsd.main()
            self.assertEqual(error.exception.code, 1)
            run.assert_not_called()
            self.assertEqual((manifest.read_bytes(), lock.read_bytes()), before)
            self.assertEqual(record.read_bytes(), snapshot_before)

    def test_release_pin_updates_the_lockfile_only_when_it_is_stale(self):
        """固定タグを指さない Cargo.lock だけを、hasami を指定して保守的に更新する。"""
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            lock = Path(temporary) / "Cargo.lock"
            pinned = snapshot()["tag"]

            def cargo(_command, **_kwargs):
                lock.write_text(lockfile(pinned), encoding="utf-8")

            # manifest が固定済みでも、古い lock は追従させる。
            for tag in ("v26.10.99", pinned):
                with self.subTest(manifest_tag=tag):
                    manifest.write_text(workspace_manifest(tag), encoding="utf-8")
                    lock.write_text(lockfile(), encoding="utf-8")
                    with patch.object(hsd.subprocess, "run", side_effect=cargo) as run:
                        hsd.pin_release_dependency(snapshot(), manifest)
                    path = manifest.resolve()
                    run.assert_called_once_with(
                        [
                            "cargo",
                            "update",
                            "--manifest-path",
                            str(path),
                            "-p",
                            "hasami",
                        ],
                        cwd=path.parent,
                        check=True,
                    )
                    self.assertEqual(
                        manifest.read_text(encoding="utf-8"), workspace_manifest(pinned)
                    )
                    # 固定済みの lock では cargo を呼ばず、どちらも書き換えない。
                    before = (manifest.read_bytes(), lock.read_bytes())
                    with patch.object(hsd.subprocess, "run") as run:
                        hsd.pin_release_dependency(snapshot(), manifest)
                    run.assert_not_called()
                    self.assertEqual((manifest.read_bytes(), lock.read_bytes()), before)

    def test_locked_release_requires_the_tag_commit_source_and_version(self):
        """取得元・タグ・40 桁のコミット・版がそろった記録だけを固定済みとみなす。"""
        tag = snapshot()["tag"]
        source = f"git+{hsd.UPSTREAM_GIT}?tag={tag}#{'c' * 40}"
        self.assertTrue(
            hsd.locks_release({"version": "26.10.100", "source": source}, snapshot())
        )
        for package in [
            {"version": "26.10.99", "source": source},
            {"version": "26.10.100", "source": source.replace(tag, "v26.10.99")},
            {"version": "26.10.100", "source": source.replace("owayo", "other")},
            {"version": "26.10.100", "source": source.replace("?tag=", "?branch=")},
            {"version": "26.10.100", "source": source[:-1]},
            {"version": "26.10.100", "source": source[:-40] + "C" * 40},
            {
                "version": "26.10.100",
                "source": "registry+https://github.com/rust-lang/crates.io-index",
            },
            {"version": "26.10.100", "source": None},
            {"version": "26.10.100"},
        ]:
            with self.subTest(package=package):
                self.assertFalse(hsd.locks_release(package, snapshot()))

    def test_release_pin_requires_one_locked_hasami_before_writing(self):
        """Cargo.lock が無い・壊れている・hasami が 1 件でなければ何も書き換えない。"""
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            lock = Path(temporary) / "Cargo.lock"
            for content, error in [
                (None, OSError),
                ("[[package]\n", ValueError),
                (lockfile().replace('"hasami"', '"hasami-core"'), ValueError),
                (lockfile() + "\n" + locked_hasami(snapshot()["tag"]), ValueError),
            ]:
                with self.subTest(lockfile=content):
                    manifest.write_text(workspace_manifest(), encoding="utf-8")
                    lock.unlink(missing_ok=True)
                    if content is not None:
                        lock.write_text(content, encoding="utf-8")
                    with (
                        patch.object(hsd.subprocess, "run") as run,
                        self.assertRaises(error),
                    ):
                        hsd.pin_release_dependency(snapshot(), manifest)
                    run.assert_not_called()
                    self.assertEqual(
                        manifest.read_text(encoding="utf-8"), workspace_manifest()
                    )
                    if content is not None:
                        self.assertEqual(lock.read_text(encoding="utf-8"), content)

    def test_failed_lock_update_restores_the_manifest_and_lockfile(self):
        """依存の解決に失敗したときや想定外の lock では、両ファイルを元に戻す。"""
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "Cargo.toml"
            lock = Path(temporary) / "Cargo.lock"
            pinned = snapshot()["tag"]

            def rewrite_then_fail(command, **_kwargs):
                lock.write_text(lockfile(pinned), encoding="utf-8")
                raise subprocess.CalledProcessError(101, command)

            def missing_cargo(command, **_kwargs):
                raise FileNotFoundError(command[0])

            def keep_old_lock(command, **_kwargs):
                return subprocess.CompletedProcess(command, 0)

            def lock_other_version(_command, **_kwargs):
                lock.write_text(lockfile(pinned, version="26.10.99"), encoding="utf-8")

            for effect, error in [
                (rewrite_then_fail, subprocess.CalledProcessError),
                (missing_cargo, FileNotFoundError),
                (keep_old_lock, ValueError),
                (lock_other_version, ValueError),
            ]:
                with self.subTest(cargo=effect.__name__):
                    manifest.write_text(workspace_manifest(), encoding="utf-8")
                    lock.write_text(lockfile(), encoding="utf-8")
                    before = (manifest.read_bytes(), lock.read_bytes())
                    with (
                        patch.object(hsd.subprocess, "run", side_effect=effect),
                        self.assertRaises(error),
                    ):
                        hsd.pin_release_dependency(snapshot(), manifest)
                    self.assertEqual((manifest.read_bytes(), lock.read_bytes()), before)

    @unittest.skipUnless(
        shutil.which("cargo") and shutil.which("git"), "cargo と git が必要"
    )
    def test_release_pin_updates_shared_dependencies_and_keeps_other_locks(self):
        """新しいタグが要求する共有依存だけを上げ、無関係なロック済み依存を保つ。

        通信しないよう、crates.io を local-registry に、hasami を一時リポジトリに
        置き換えて、実際の cargo で解決する。

        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            git_config = root / "gitconfig"
            git_config.write_text("", encoding="utf-8")
            environment = {
                "CARGO_HOME": str(root / "cargo-home"),
                "GIT_CONFIG_GLOBAL": str(git_config),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "kotonoha",
                "GIT_AUTHOR_EMAIL": "kotonoha@example.invalid",
                "GIT_COMMITTER_NAME": "kotonoha",
                "GIT_COMMITTER_EMAIL": "kotonoha@example.invalid",
            }
            with patch.dict(os.environ, environment):
                os.environ.pop("CARGO_NET_OFFLINE", None)
                registry = root / "registry"
                publish_crate(registry, "shared", "1.0.1")
                publish_crate(registry, "other", "1.0.0")
                upstream = root / "hasami"
                upstream.mkdir()
                subprocess.run(
                    ["git", "init"], cwd=upstream, check=True, capture_output=True
                )
                tag_hasami(upstream, "26.10.99", "1.0.1")
                commit = tag_hasami(upstream, "26.10.100", "1.0.2")
                url = upstream.as_uri()
                workspace = root / "workspace"
                create_workspace(workspace, registry, url)
                manifest = workspace / "Cargo.toml"

                def cargo(*arguments):
                    result = subprocess.run(
                        ["cargo", *arguments],
                        cwd=workspace,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

                def locked():
                    lock = (workspace / "Cargo.lock").read_text(encoding="utf-8")
                    return {p["name"]: p for p in tomllib.loads(lock)["package"]}

                cargo("generate-lockfile")
                initial = locked()
                # 旧タグとワークスペースが、同じ共有依存の旧版を使う状態から始める。
                self.assertEqual(initial["hasami"]["version"], "26.10.99")
                self.assertEqual(initial["hasami"]["dependencies"], ["shared"])
                self.assertEqual(initial["shared"]["version"], "1.0.1")
                self.assertEqual(initial["other"]["version"], "1.0.0")
                publish_crate(registry, "shared", "1.0.2")
                publish_crate(registry, "other", "1.0.1")

                with patch.object(hsd, "UPSTREAM_GIT", url):
                    hsd.pin_release_dependency(snapshot(), manifest)
                    pinned = locked()
                    self.assertEqual(
                        pinned["hasami"]["source"],
                        f"git+{url}?tag={snapshot()['tag']}#{commit}",
                    )
                    self.assertEqual(pinned["shared"]["version"], "1.0.2")
                    self.assertEqual(pinned["other"]["version"], "1.0.0")
                    with patch.object(
                        hsd.subprocess, "run", wraps=subprocess.run
                    ) as run:
                        hsd.pin_release_dependency(snapshot(), manifest)
                    run.assert_not_called()

                # Release の版上げと同じく、ワークスペースだけを更新しても保たれる。
                member = workspace / "app" / "Cargo.toml"
                member.write_text(
                    member.read_text(encoding="utf-8").replace('"0.1.0"', '"0.1.1"'),
                    encoding="utf-8",
                    newline="\n",
                )
                cargo("update", "--workspace")
                bumped = locked()
                self.assertEqual(bumped["app"]["version"], "0.1.1")
                for name in ("hasami", "shared", "other"):
                    self.assertEqual(bumped[name], pinned[name])

    def test_changes_use_hsd_content_and_not_just_release_tags(self):
        """同じ辞書ならタグだけの更新では再公開せず、どの辞書の変更も検出する。"""
        old = snapshot()
        latest = copy.deepcopy(old)
        latest["tag"] = "v26.10.101"
        latest["catalog"]["hasami_version"] = "26.10.101"
        self.assertFalse(hsd.rebuild_required(latest, old))
        self.assertTrue(hsd.rebuild_required(latest, None))
        for index in range(3):
            changed = copy.deepcopy(latest)
            changed["catalog"]["dictionaries"][index]["sha256"] = "b" * 64
            self.assertTrue(hsd.rebuild_required(changed, old))

    def test_invalid_release_identity_and_paths_are_rejected(self):
        """任意のリポジトリ・版不一致・パス脱出・不正ハッシュを受け付けない。"""
        for key, value in [("repository", "other/repository"), ("tag", "../main")]:
            record = snapshot()
            record[key] = value
            with self.assertRaises(ValueError):
                hsd.validate_snapshot(record)
        record = snapshot()
        record["catalog"]["hasami_version"] = "26.10.101"
        with self.assertRaises(ValueError):
            hsd.validate_snapshot(record)
        for field, value in [
            ("file", "../outside.hsd"),
            ("file", "ipadic-26.10.101.hsd"),
            ("file", "ipadic-neologd-26.10.100.hsd"),
            ("sha256", "wrong"),
            ("size", -1),
        ]:
            record = snapshot()
            record["catalog"]["dictionaries"][0][field] = value
            with self.assertRaises(ValueError):
                hsd.validate_snapshot(record)

    def test_delayed_notifications_do_not_roll_back_a_newer_hsd(self):
        """通知順序が逆転しても、公開済みの新しい辞書を古いものへ戻さない。"""
        old = snapshot()
        newer = copy.deepcopy(old)
        newer["tag"] = "v26.10.101"
        newer["catalog"]["hasami_version"] = "26.10.101"
        newer["catalog"]["dictionaries"][0]["sha256"] = "b" * 64
        self.assertFalse(hsd.rebuild_required(old, newer))
        self.assertTrue(hsd.rebuild_required(newer, old))
        same_tag = copy.deepcopy(old)
        same_tag["catalog"]["dictionaries"][0]["sha256"] = "b" * 64
        self.assertTrue(hsd.rebuild_required(same_tag, old))

    def test_notification_checks_the_exact_published_tag(self):
        """通知された版を検証し、処理中に別の最新版へすり替えない。"""
        with (
            patch.object(
                sys, "argv", ["hasami_release.py", "check", "--tag", "v26.10.100"]
            ),
            patch.object(
                hsd, "published_snapshot", return_value=snapshot()
            ) as published,
            patch.object(hsd, "last_model_snapshot", return_value=None),
            patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            hsd.main()
        published.assert_called_once_with("v26.10.100")
        self.assertIn("changed=true", output.getvalue())
        self.assertIn("hasami_tag=v26.10.100", output.getvalue())

    def test_metadata_corruption_is_rejected(self):
        """API が返した添付 SHA-256 と一致しない記録では Release を判断しない。"""
        asset = dict(id=1, size=3, state="uploaded", digest="sha256:" + "a" * 64)
        result = subprocess.CompletedProcess([], 0, stdout=b"abc")
        with patch.object(hsd.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                hsd.metadata_asset("example/models", asset)

    def test_versioned_assets_match_the_tag_and_compare_with_legacy_snapshots(self):
        """新版の目録を優先し、旧版から名前だけが変わった辞書は再公開しない。"""
        record = snapshot()
        record["tag"] = "v26.12.106"
        catalog = record["catalog"]
        catalog["hasami_version"] = "26.12.106"
        for entry in catalog["dictionaries"]:
            entry["file"] = f"{entry['name']}-26.12.106.hsd"
        release = upstream_release(record, "dictionaries-26.12.106.json")
        data = json.dumps(catalog).encode()
        with (
            patch.object(hsd, "gh_json", return_value=release),
            patch.object(hsd, "metadata_asset", return_value=data) as read,
        ):
            current = hsd.published_snapshot(record["tag"])
            read.assert_called_once_with(hsd.UPSTREAM, release["assets"][0])
            self.assertEqual(
                current["catalog_sha256"], hashlib.sha256(data).hexdigest()
            )
            self.assertEqual(current["catalog"], catalog)
            self.assertFalse(hsd.rebuild_required(current, snapshot()))
            previous = snapshot()
            previous["catalog"]["dictionaries"][0]["sha256"] = "b" * 64
            self.assertTrue(hsd.rebuild_required(current, previous))

            release["assets"].append({"name": "dictionaries.json"})
            self.assertEqual(hsd.published_snapshot(), current)
            read.assert_called_with(hsd.UPSTREAM, release["assets"][0])
            release["assets"][1]["name"] = "ipadic-26.12.105.hsd"
            with self.assertRaisesRegex(ValueError, "differs"):
                hsd.published_snapshot()
            release["assets"][1]["name"] = "ipadic-26.12.106.hsd"
            release["assets"][1]["digest"] = "sha256:" + "b" * 64
            with self.assertRaisesRegex(ValueError, "differs"):
                hsd.published_snapshot()

        with tempfile.TemporaryDirectory() as temporary:

            def download(command, **_kwargs):
                Path(command[-1]).write_bytes(b"abc")

            with patch.object(hsd.subprocess, "run", side_effect=download) as fetch:
                target = hsd.download_dictionary(current, Path(temporary))
            self.assertEqual(target.name, "ipadic-neologd-sudachi-26.12.106.hsd")
            command = fetch.call_args.args[0]
            self.assertEqual(command[command.index("--pattern") + 1], target.name)

    def test_wrong_release_tag_or_catalog_version_is_rejected_before_download(self):
        """要求した版と異なる公開タグや、別の版の目録では取得を始めない。"""
        release = upstream_release(snapshot(), "dictionaries-26.10.101.json")
        with (
            patch.object(hsd, "gh_json", return_value=release),
            patch.object(hsd, "metadata_asset") as read,
        ):
            with self.assertRaisesRegex(ValueError, "catalog"):
                hsd.published_snapshot("v26.10.100")
            release["assets"][0]["name"] = "dictionaries.json"
            with self.assertRaisesRegex(ValueError, "tag"):
                hsd.published_snapshot("v26.10.101")
            read.assert_not_called()

    def test_upstream_catalog_must_match_complete_stable_release_assets(self):
        """未公開・プレリリース・不一致の HSD を自動 Release の入力にしない。"""
        record = snapshot()
        data = json.dumps(record["catalog"]).encode()
        release = upstream_release(record, "dictionaries.json")
        with (
            patch.object(hsd, "gh_json", return_value=release),
            patch.object(hsd, "metadata_asset", return_value=data),
        ):
            self.assertEqual(hsd.published_snapshot()["catalog"], record["catalog"])
            release["assets"][1]["state"] = "uploading"
            with self.assertRaisesRegex(ValueError, "differs"):
                hsd.published_snapshot()
            release["assets"][1]["state"] = "uploaded"
            release["assets"][1]["size"] += 1
            with self.assertRaisesRegex(ValueError, "differs"):
                hsd.published_snapshot()
            release["draft"] = True
            with self.assertRaisesRegex(ValueError, "stable release"):
                hsd.published_snapshot()
            release["draft"] = False
            release["prerelease"] = True
            with self.assertRaisesRegex(ValueError, "stable release"):
                hsd.published_snapshot()

    def test_missing_release_is_distinct_from_api_failure(self):
        """初回の 404 は許容し、権限・通信エラーは更新とみなさず停止する。"""
        for stderr in (b"HTTP 404", b"HTTP 403", b"connection failed"):
            result = subprocess.CompletedProcess([], 1, stderr=stderr)
            with patch.object(hsd.subprocess, "run", return_value=result):
                if stderr == b"HTTP 404":
                    self.assertIsNone(
                        hsd.gh_json(
                            "repos/example/models/releases/latest", missing_ok=True
                        )
                    )
                else:
                    with self.assertRaises(ValueError):
                        hsd.gh_json(
                            "repos/example/models/releases/latest", missing_ok=True
                        )

    def test_only_fully_uploaded_model_release_counts_as_processed(self):
        """コミット済みの状態ではなく、全添付が揃った公開 Release だけを基準にする。"""
        release = {
            "assets": [
                dict(name=name, state="uploaded") for name in hsd.MODEL_RELEASE_ASSETS
            ]
        }
        with (
            patch.object(hsd, "gh_json", return_value=release),
            patch.object(
                hsd, "metadata_asset", return_value=json.dumps(snapshot()).encode()
            ),
        ):
            self.assertEqual(hsd.last_model_snapshot("example/models"), snapshot())
            release["assets"].pop()
            self.assertIsNone(hsd.last_model_snapshot("example/models"))

    def test_hsd_download_verification_reuse_and_existing_file_protection(self):
        """検証できた HSD だけを配置し、再利用と破損時の保護を確認する。"""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)

            def download(command, **_kwargs):
                Path(command[-1]).write_bytes(b"abc")

            with patch.object(hsd.subprocess, "run", side_effect=download) as fetch:
                target = hsd.download_dictionary(snapshot(), output)
                self.assertEqual(target.read_bytes(), b"abc")
                self.assertEqual(hsd.download_dictionary(snapshot(), output), target)
                self.assertEqual(fetch.call_count, 1)
                target.write_bytes(b"old")
                with self.assertRaisesRegex(ValueError, "Existing HSD"):
                    hsd.download_dictionary(snapshot(), output)
                self.assertEqual(target.read_bytes(), b"old")
            target.unlink()

            def corrupt(command, **_kwargs):
                Path(command[-1]).write_bytes(b"bad")

            with patch.object(hsd.subprocess, "run", side_effect=corrupt):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    hsd.download_dictionary(snapshot(), output)
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
