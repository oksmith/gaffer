import sys

from gaffer import run_dashboard


def test_the_dashboard_starts_with_marimo_run() -> None:
    calls: list[tuple[str, list[str]]] = []

    run_dashboard.main([], exec_program=lambda program, args: calls.append((program, args)))

    assert calls == [(sys.executable, [sys.executable, "-m", "marimo", "run", str(run_dashboard.DASHBOARD)])]


def test_extra_arguments_are_passed_to_marimo() -> None:
    calls: list[tuple[str, list[str]]] = []

    run_dashboard.main(["--port", "8080"], exec_program=lambda program, args: calls.append((program, args)))

    assert calls[0][1][-2:] == ["--port", "8080"]


def test_the_dashboard_path_is_the_marimo_app() -> None:
    assert run_dashboard.DASHBOARD.name == "dashboard.py"
    assert "marimo.App(" in run_dashboard.DASHBOARD.read_text()
