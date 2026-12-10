"""Copy research evidence into a portable repository-layout handoff."""
from pathlib import Path
import csv
import hashlib
import re
import shutil
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "outputs/stage3_research_handoff_20261210"
ROOTS = (
    "docs", "results/stage3", "results/baseline3_v2_experiment",
    "results/dataset_v2_baseline_comparison", "results/p08_stage2_final", "results/integration",
    "results/p07_final_integration", "outputs/stage3", "outputs/size_development_v1",
    "datasets/mechanical_components_v2", "data/stage3/unet", "geometry_oracle_15JSON",
    "models", "src", "scripts", "tests", "review", "config", "archive/experiments",
)
ROOT_FILES = ("README.md", "Project-Man.pdf", "team_plan_ai.md", "app.py", "predict.py",
              "p08_run.py", "p08_object_observations.py", "requirements.txt",
              "requirements-p04.txt", "requirements-p05.txt", "requirements-p07.txt",
              "requirements-team.txt", ".gitignore", ".gitattributes", ".python-version")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed(path):
    rel = path.relative_to(ROOT)
    return not any(p in {"__pycache__", ".pytest_cache", ".matplotlib", "node_modules", "development_cache",
                        "clean_env", "clean_wheelhouse", "clean_mirror_wheels"}
                   or p.startswith(".venv") for p in rel.parts) and path.suffix not in {".pyc", ".lock"}


def main():
    if DEST.exists():
        raise FileExistsError(f"Handoff already exists: {DEST}")
    files = {ROOT / p for p in ROOT_FILES if (ROOT / p).is_file()}
    for folder in ROOTS:
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file() and allowed(p))
    legacy = ROOT / "data/sealed/mechanical_components_v2_legacy"
    files.update(p for p in legacy.rglob("*") if p.is_file() and allowed(p) and "images" not in p.parts)
    files.update((legacy / "yolo/images/test").glob("*.jpg"))
    print(f"Base evidence inventory: {len(files)} files", flush=True)
    pending = list(files)
    seen = set()
    path_roots = {p.parts[0] for p in files if len(p.relative_to(ROOT).parts) > 1}
    path_roots = {p.relative_to(ROOT).parts[0] for p in files}
    while pending:
        path = pending.pop()
        if path.suffix.lower() not in {".md", ".json", ".csv"}:
            continue
        source = path.read_text(encoding="utf-8-sig", errors="replace")
        candidates = []
        if path.suffix == ".md":
            candidates += [(path.parent / unquote(v.split("#")[0])).resolve()
                           for v in re.findall(r"\]\(([^()\n]+)\)", source)
                           if "://" not in v and v and not v.startswith("#")]
        values = re.findall(r'["\x60]([^"\x60\n]+/[^"\x60\n]+)["\x60]', source)
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                values.extend(v for row in csv.reader(stream) for v in row if "/" in v or "\\" in v)
        candidates.extend((ROOT / v.replace("\\", "/")).resolve() for v in set(values)
                          if v.replace("\\", "/").split("/")[0] in path_roots)
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if not candidate.is_relative_to(ROOT) or candidate.is_relative_to(DEST):
                continue
            found = [candidate] if candidate.is_file() else (
                [p for p in candidate.rglob("*") if p.is_file()] if candidate.is_dir()
                and len(candidate.relative_to(ROOT).parts) > 1 else [])
            for extra in found:
                if extra not in files and allowed(extra):
                    files.add(extra)
                    pending.append(extra)
    tracked = {p.replace("\\", "/") for p in subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0") if p}
    DEST.mkdir()
    inventory = []
    print(f"Copying {len(files)} files, {sum(p.stat().st_size for p in files)/2**30:.2f} GiB", flush=True)
    for i, source in enumerate(sorted(files), 1):
        rel = source.relative_to(ROOT)
        target = DEST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        expected = sha(source)
        if sha(target) != expected:
            raise ValueError(f"Copy hash mismatch: {rel}")
        inventory.append(dict(path=rel.as_posix(), bytes=source.stat().st_size, sha256=expected,
                              git_tracked=rel.as_posix() in tracked))
        if i % 1000 == 0:
            print(f"Verified {i}/{len(files)}", flush=True)
    with (DEST / "handoff_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=inventory[0])
        writer.writeheader()
        writer.writerows(inventory)
    print(f"Verified handoff: {len(inventory)} files; {sum(not r['git_tracked'] for r in inventory)} local-only files included.")


if __name__ == "__main__":
    main()
