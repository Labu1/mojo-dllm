from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_STEP_IDS = [
    "hygiene",
    "format",
    "build",
    "build-id",
    "tests",
    "no-gpu",
    "visual",
    "env",
    "gpu-test-count",
    "gpu-tests",
    "gpu-build",
    "shellcheck",
    "yamllint",
    "markdownlint",
    "launcher-tests",
    "script-lock",
    "extra-tests",
    "ec2-selftest",
    "claims",
    "fixtures",
    "docs",
    "action-pins",
]


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script_text = (ROOT / "scripts" / "ci-local.sh").read_text(encoding="utf-8")
    (scripts / "ci-local.sh").write_text(script_text, encoding="utf-8", newline="\n")
    for name, contents in {
        "check_hygiene.sh": "exit 0\n",
        "check_format.sh": "exit 0\n",
        "build.sh": "exit 1\n",
    }.items():
        (scripts / name).write_text(contents, encoding="utf-8")
    return tmp_path


def run_ci_local(fake_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MOJO"] = "/bin/false"
    return subprocess.run(
        ["bash", str(fake_root / "scripts" / "ci-local.sh"), *args],
        cwd=fake_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_list_prints_every_step_id_without_running_steps(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--list")

    assert result.returncode == 0
    assert result.stdout.splitlines() == EXPECTED_STEP_IDS
    assert "==>" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--bogus",),
        ("--fast", "--bogus"),
        ("--bogus", "--list"),
    ],
)
def test_unknown_flag_in_any_position_fails_before_running_steps(
    fake_root: Path, args: tuple[str, ...]
) -> None:
    result = run_ci_local(fake_root, *args)

    assert result.returncode == 2
    assert result.stderr == "ci-local: unknown flag --bogus\n"
    assert "==>" not in result.stdout


def test_list_exits_before_later_arguments(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--list", "--bogus")

    assert result.returncode == 0
    assert result.stdout.splitlines() == EXPECTED_STEP_IDS


def test_fast_mode_still_runs_the_gates(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--fast")

    assert result.returncode == 1
    assert "==> hygiene" in result.stdout
    assert "==> mojo format" in result.stdout
    assert "==> build -Werror" in result.stdout
    assert "==> summary (fast)" in result.stdout


def test_help_shows_every_option_and_the_full_header(fake_root: Path) -> None:
    result = run_ci_local(fake_root, "--help")

    assert result.returncode == 0
    assert "--list" in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "# did not run and a gate that passed must not look the same."
    )


def test_step_calls_match_the_listed_ids(fake_root: Path) -> None:
    script = (ROOT / "scripts" / "ci-local.sh").read_text(encoding="utf-8")
    called_ids = re.findall(r"^\s*step ([a-z0-9-]+) ", script, re.MULTILINE)

    result = run_ci_local(fake_root, "--list")

    assert result.returncode == 0
    assert called_ids == EXPECTED_STEP_IDS
    assert result.stdout.splitlines() == called_ids
