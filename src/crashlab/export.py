"""``crashlab export-test``: turn a recorded run into an offline pytest regression test.

The test replays the run's cassette (no keys, no network) and asserts what the
``@crashlab.check`` oracles said. With a fix, it also replays a *patched* run that passed
(a ``crashlab verify`` / ``--try`` child) with the fix re-applied, and asserts the fix is
pinned and the outcome stays ``pass``.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Any

from .models import Run
from .store import Store, export_run

DEFAULT_DIR = "tests/crashlab"


class ExportError(ValueError):
    pass


def _slug(run: Run) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", run.name.lower()).strip("_") or "run"
    return f"{name}_{run.run_id[:10].lower()}"


def _passing_fix_run(store: Store, run: Run, fix_id: str) -> Run | None:
    """The newest passing patched child of ``run`` for ``fix_id`` (verify, then --try)."""
    from .verify import verifications

    ids: list[str] = []
    for v in reversed(verifications(store, run.run_id)):
        if v.fix_id == fix_id:
            ids += [t.run_id for t in v.trials if t.role == "patched" and t.status == "pass"]
    for f in run.diagnosis.fixes if run.diagnosis else []:
        if f.fix_id == fix_id and f.tried and f.tried.get("outcome") == "pass":
            ids.append(f.tried["run_id"])
    for rid in ids:
        if rid:
            child = store.load_run(rid)
            if child.outcome == "pass" and child.patch is not None:
                return child
    return None


def _checks(run: Run) -> dict[str, str]:
    return {c.name: c.status for c in run.checks}


def _q_chunks(text: str, width: int = 92) -> list[str]:
    """``text`` as implicitly concatenated string literals, each at most ``width`` wide
    once quoted (no ``noqa`` needed: lint configs differ on E501 / RUF100)."""
    chunks: list[str] = []
    cur = ""
    for ch in text:
        if cur and len(_q(cur + ch)) > width:
            chunks.append(_q(cur))
            cur = ""
        cur += ch
    return [*chunks, _q(cur)] if cur or not chunks else chunks


def _q(text: str) -> str:
    """A Python string literal the way ruff format writes it (double quotes unless the
    text contains double quotes and no single ones)."""
    if '"' in text and "'" not in text:
        return repr(text)  # single quotes, backslashes escaped
    return json.dumps(text, ensure_ascii=False)


def _render(
    run: Run,
    cassette: str,
    fixed: Run | None,
    fixed_cassette: str | None,
    verdict: str | None,
) -> str:
    """The test module, already ruff-format / ruff-check clean."""
    slug = _slug(run)
    d = run.diagnosis
    about = [f"Exported by `crashlab export-test` from run {run.run_id} ({run.name})."]
    if d is not None and d.is_failure:
        about.append(f"Diagnosis: step {d.failing_step} {d.label.value}: {d.root_cause}")
        if d.secondary:
            about.append("Also: " + ", ".join(s.value for s in d.secondary))
    if fixed is not None:
        about.append(f"Fix: {fixed.patch_description}")
        if verdict:
            about.append(f"Verification verdict: {verdict}")
    about.append("Offline: replays recorded cassettes; no API keys and no network needed.")
    lines = [textwrap.fill(a, 88, subsequent_indent="    ") for a in about]
    doc = "\n".join(lines).replace('"""', "'''").replace("\\", "/")
    checks = "".join(f"    {_q(k)}: {_q(v)},\n" for k, v in _checks(run).items())
    secondary_vals = [s.value for s in d.secondary] if d is not None and d.secondary else []
    secondary_lit = ", ".join(_q(v) for v in secondary_vals)
    out = [
        f'"""{doc}\n"""',
        "",
        "from pathlib import Path",
        "",
        "import pytest",
        "",
        "pytestmark = pytest.mark.crashlab",
        'CASSETTES = Path(__file__).parent / "cassettes"',
        ("EXPECTED_CHECKS = {\n" + checks + "}") if checks else "EXPECTED_CHECKS = {}",
        (
            f"EXPECTED_SECONDARY = [{secondary_lit}]"
            if secondary_vals
            else "EXPECTED_SECONDARY = []"
        ),
    ]
    if fixed is not None:
        fix_line = f"FIX = {_q(fixed.patch_description or '')}"
        if len(fix_line) <= 100:
            out.append(fix_line)
        else:
            out.append(
                "FIX = (\n"
                + "\n".join(f"    {c}" for c in _q_chunks(fixed.patch_description or ""))
                + "\n)"
            )
    out += [
        "",
        "",
        f"def test_{slug}_reproduces(crashlab_replay):",
        f'    run = crashlab_replay(CASSETTES / "{cassette}")',
        f"    assert run.outcome == {_q(run.outcome)}",
        "    checks = {c.name: c.status for c in run.checks}",
        "    # checks added after the recording may join; the recorded ones must still agree",
        "    assert {k: checks.get(k) for k in EXPECTED_CHECKS} == EXPECTED_CHECKS, checks",
        "    if EXPECTED_SECONDARY and run.diagnosis is not None:",
        "        got = [s.value for s in run.diagnosis.secondary]",
        "        assert got == EXPECTED_SECONDARY, got",
    ]
    if fixed is not None:
        out += [
            "",
            "",
            f"def test_{slug}_fix_keeps_passing(crashlab_replay):",
            f'    run = crashlab_replay(CASSETTES / "{fixed_cassette}")',
            "    # the fix is pinned: the recorded patch is re-applied to every replayed request",
            "    assert run.patch_description == FIX",
            '    assert run.outcome == "pass"',
            '    assert all(c.status == "pass" for c in run.checks), run.checks',
        ]
    return "\n".join(out) + "\n"


def _local_roots(store: Store) -> list[tuple[str, str]]:
    """Absolute prefixes that must not land in a committed cassette (longest first)."""
    import crashlab as _pkg

    pkg_file = Path(_pkg.__file__).resolve()
    pkg_dir = pkg_file.parent
    install_parent = pkg_dir.parent
    roots = [
        (str(Path(store.root).resolve()), "$CRASHLAB_DIR"),
        (str(Path.home().resolve()), "~"),
        (str(Path.cwd().resolve()), "$PWD"),
        (str(pkg_dir), "$CRASHLAB"),
    ]
    # editable: .../src/crashlab → repo root; wheel/venv: .../site-packages/crashlab
    if install_parent.name in {"site-packages", "dist-packages"}:
        roots.append((str(install_parent), "$SITE_PACKAGES"))
    else:
        roots.append((str(pkg_file.parents[2]), "$CRASHLAB_REPO"))
    # longest first so /a/b wins over /a; on equal paths prefer a named install
    # token over $PWD (cwd often is the editable repo root).
    rank = {
        "$CRASHLAB_DIR": 0,
        "$CRASHLAB": 1,
        "$CRASHLAB_REPO": 2,
        "$SITE_PACKAGES": 2,
        "~": 3,
        "$PWD": 4,
    }
    best: dict[str, str] = {}
    for local, token in roots:
        if len(local) < 2:
            continue
        prev = best.get(local)
        if prev is None or rank.get(token, 9) < rank.get(prev, 9):
            best[local] = token
    return sorted(best.items(), key=lambda x: -len(x[0]))


def _export(store: Store, run_id: str, path: Path) -> Path:
    """``export_run`` with this machine's store / home / cwd / install paths replaced
    (run headers carry fix-file paths; error stack traces carry local files), so the
    cassette can be committed. The header lists the tokens introduced
    (``local_paths``) so :func:`crashlab.store.import_run` can put the importing
    machine's paths back; a recorded response that named a project file must still
    produce the same tool call on replay."""
    from .store import rehash_line

    out = export_run(store, run_id, path)
    lines = [json.loads(raw) for raw in out.read_text("utf-8").splitlines() if raw.strip()]
    original = "\n".join(json.dumps(x, ensure_ascii=False) for x in lines)
    roots = _local_roots(store)
    used: set[str] = set()
    result = []
    for n, line in enumerate(lines):
        text = json.dumps(line, ensure_ascii=False)
        for local, token in roots:
            for needle in (json.dumps(local)[1:-1], local):
                # a path prefix only: /work/app must not turn /work/app2 into $PWD2
                pat = re.compile(re.escape(needle) + r"(?![\w.-])")
                text, k = pat.subn(token.replace("\\", "\\\\"), text)
                if k:
                    used.add(token)
        new = json.loads(text)
        if n:
            rehash_line(line, new)
        result.append(new)
    # a token the recording already contained (a shell agent's literal $PWD) is left as
    # is on import: only tokens nobody could have typed get expanded
    tokens = sorted(t for t in used if not _token_re(t).search(original))
    if tokens:
        result[0]["local_paths"] = tokens
    out.write_text(
        "".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in result), "utf-8"
    )
    return out


def _token_re(token: str) -> re.Pattern[str]:
    return re.compile(re.escape(token) + r"(?![A-Za-z0-9_])")


def expand_local_paths(store: Store, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Inverse of :func:`_export` for an imported cassette: the header's ``local_paths``
    tokens become this machine's paths (``$PWD`` the current directory, ...), and step
    hashes that were computed from the token form follow the new text."""
    from .store import rehash_line

    tokens = lines[0].get("local_paths") if lines else None
    if not tokens:
        return lines
    local = {}
    for path, token in _local_roots(store):
        local.setdefault(token, path)
    subs = [(_token_re(t), json.dumps(local[t])[1:-1]) for t in tokens if t in local]
    out = []
    for n, line in enumerate(lines):
        text = json.dumps(line, ensure_ascii=False)
        for pat, value in subs:
            text = pat.sub(lambda _m, v=value: v, text)
        new = json.loads(text)
        if n:
            rehash_line(line, new)
        out.append(new)
    return out


def export_test(
    run: Run | str = "last",
    *,
    fix: str | None = None,
    out_dir: str | Path = DEFAULT_DIR,
    store_dir: Any = None,
) -> list[Path]:
    """Write ``test_<agent>_<id>.py`` and its cassettes under ``out_dir``; returns the
    written paths. ``fix``: a fix id on the run's diagnosis (``"fix-1"``) or ``"auto"``
    (the fix of the newest VERIFIED/LIKELY verification, if any)."""
    from .verify import verifications

    store = Store(store_dir)
    ref = run
    run = store.load_run(run.run_id if isinstance(run, Run) else run)
    # "last" right after `crashlab replay last` is the replay: export what it replayed
    # (a strict replay is the same run; a fork is an experiment, still refused)
    while ref == "last" and run.replay_of and not run.forked_from:
        run = store.load_run(run.replay_of)
    if run.forked_from or run.replay_of:
        raise ExportError(f"{run.run_id} is a fork/replay; export the original run")
    vs = verifications(store, run.run_id)
    if fix == "auto":
        good = [v for v in vs if v.verdict in ("VERIFIED", "LIKELY")]
        fix = good[-1].fix_id if good else None
    fixed = None
    verdict = None
    if fix:
        fixed = _passing_fix_run(store, run, fix)
        if fixed is None:
            raise ExportError(
                f"no passing patched run for {fix} on {run.run_id}: run "
                f"`crashlab verify {run.run_id[:10]} --fix {fix}` (or `fix --try`) first"
            )
        verdict = next((v.verdict for v in reversed(vs) if v.fix_id == fix), None)
    out = Path(out_dir)
    # `-o tests/test_x.py`: a .py path names the test file; cassettes go next to it
    test_file = out if out.suffix == ".py" else None
    if test_file is not None:
        out = test_file.parent
    out.mkdir(parents=True, exist_ok=True)
    slug = _slug(run)
    cass = out / "cassettes" / f"{slug}.jsonl"
    written = [_export(store, run.run_id, cass)]
    fixed_name = None
    if fixed is not None:
        fixed_name = f"{slug}_fixed.jsonl"
        written.append(_export(store, fixed.run_id, out / "cassettes" / fixed_name))
    test = test_file if test_file is not None else out / f"test_{slug}.py"
    test.write_text(_render(run, cass.name, fixed, fixed_name, verdict), "utf-8")
    written.append(test)
    return written
