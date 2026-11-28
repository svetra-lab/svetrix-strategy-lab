import subprocess

from svetrix_lab.cli import main


def _init_repo(path):
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "HOME": str(path),
    }
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "commit.gpgsign=false", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, env=env)


def test_cli_end_to_end(workspace, tmp_path, capsys):
    _init_repo(workspace)
    base = [
        "--registry",
        str(tmp_path / "r.sqlite"),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--repo",
        str(workspace),
    ]
    assert main([*base, "hypothesis", "register", str(workspace / "H-001.yaml")]) == 0
    assert main([*base, "run", str(workspace / "E-001.yaml")]) == 0
    run_dir = next((tmp_path / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 0
    assert main([*base, "trials", "H-001"]) == 0
    out = capsys.readouterr().out
    assert "REPRODUCED: identical outcome" in out and "1 trial(s) counted" in out


def test_cli_reproduce_fails_with_exit_1_when_data_changed(workspace, tmp_path, capsys):
    _init_repo(workspace)
    base = [
        "--registry",
        str(tmp_path / "r.sqlite"),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--repo",
        str(workspace),
    ]
    main([*base, "hypothesis", "register", str(workspace / "H-001.yaml")])
    main([*base, "run", str(workspace / "E-001.yaml")])
    (workspace / "snapshot" / "values.txt").write_text("1 2 3\n")
    run_dir = next((tmp_path / "runs").iterdir())
    assert main([*base, "reproduce", str(run_dir)]) == 1
    assert "NOT REPRODUCED" in capsys.readouterr().out


def test_cli_run_outside_a_git_repo_fails_closed(workspace, tmp_path, capsys):
    base = ["--registry", str(tmp_path / "r.sqlite"), "--runs-dir", str(tmp_path / "runs")]
    base += ["--repo", str(workspace)]  # a plain folder, not a git repository
    main([*base, "hypothesis", "register", str(workspace / "H-001.yaml")])
    assert main([*base, "run", str(workspace / "E-001.yaml")]) == 2
    assert "error:" in capsys.readouterr().err
