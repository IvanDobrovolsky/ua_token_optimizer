"""Each step imports only ua_token_optimizer's root modules and earlier steps; the root imports no step."""

import ast

from test_code_size import python_files

from ua_token_optimizer import config

STEPS = ["overhead", "romanization", "compression", "allocation", "lm"]  # the order the data flows


def steps_imported(source: str) -> set[str]:
    """Return the steps a file imports from."""
    nodes = list(ast.walk(ast.parse(source)))
    names = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in nodes if isinstance(n, ast.ImportFrom) and n.module]
    prefix = "ua_token_optimizer."
    return {name.split(".")[1] for name in names if name.startswith(prefix) and name.split(".")[1] in STEPS}


def test_a_step_imports_only_earlier_steps_and_the_root_imports_none():
    wrong = {}
    for path in python_files():
        parts = path.relative_to(config.REPO_ROOT).parts
        if parts[0] != "ua_token_optimizer":
            continue
        allowed = set(STEPS[: STEPS.index(parts[1]) + 1]) if len(parts) > 2 else set()
        if later := steps_imported(path.read_text(encoding="utf-8")) - allowed:
            wrong["/".join(parts)] = sorted(later)
    assert not wrong, f"these files import a later step: {wrong}"


def test_the_check_finds_an_import_from_a_step():
    source = (
        "import ua_token_optimizer.config\nfrom ua_token_optimizer.lm import model\n"
        "import ua_token_optimizer.allocation.config\nfrom ua_token_optimizer import log\n"
    )
    assert steps_imported(source) == {"lm", "allocation"}
