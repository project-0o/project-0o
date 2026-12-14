#!/usr/bin/env python3
"""Download a HF checkpoint and convert it to an intermediate floating-point GGUF."""

import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import hf_hub_download, snapshot_download


DRAFT_ARCHITECTURES = ("DFlashDraftModel", "DFlash2DraftModel")


def base_models(repo):
    """List the base_model entries of a repository's model card, in order."""
    try:
        readme = hf_hub_download(repo_id=repo, filename="README.md")
    except Exception as exc:
        raise RuntimeError(f"{repo} is a DFlash draft but its README.md could not be downloaded: {exc}") from exc
    lines = Path(readme).read_text(encoding="utf-8").splitlines()
    targets = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("base_model:") and stripped != "base_model:":
            # single value: base_model: org/model
            value = stripped[len("base_model:"):].split("#", 1)[0].strip().strip("'\"")
            if value:
                targets.append(value)
            continue
        if stripped != "base_model:":
            continue
        for candidate in lines[index + 1 :]:
            entry = candidate.strip()
            if entry.startswith("- "):
                target = entry[2:].split("#", 1)[0].strip().strip("'\"")
                if target:
                    targets.append(target)
            elif entry and not candidate.startswith((" ", "\t")):
                break
    return targets


def is_draft(repo):
    try:
        with open(hf_hub_download(repo_id=repo, filename="config.json"), encoding="utf-8") as config_file:
            return any(arch in DRAFT_ARCHITECTURES for arch in json.load(config_file).get("architectures", []))
    except Exception:
        return False


def target_repository(repo, seen=None):
    """Find the target model of a draft from its model card. base_model entries that are
    themselves DFlash drafts (a draft fine-tuned from another draft) are followed to their
    own target instead of being used for the tokenizer."""
    seen = seen or {repo}
    candidates = base_models(repo)
    if not candidates:
        raise RuntimeError(
            f"{repo} is a DFlash draft but its model card has no base_model entry; "
            "the target tokenizer cannot be selected automatically"
        )
    for target in candidates:
        if target not in seen and not is_draft(target):
            return target
    for target in candidates:
        if target not in seen:
            seen.add(target)
            return target_repository(target, seen)
    raise RuntimeError(f"{repo}: no base_model entry leads to a non-draft target model")


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: hf_gguf_runner.py <repo> <converter-root> <output.gguf>")
    repo, converter_root, output = sys.argv[1:]
    converter_root = Path(converter_root)

    config_path = hf_hub_download(repo_id=repo, filename="config.json")
    with open(config_path, encoding="utf-8") as config_file:
        config = json.load(config_file)
    architectures = config.get("architectures", [])

    command = [
        sys.executable,
        str(converter_root / "convert_hf_to_gguf.py"),
        "--remote",
        repo,
        "--outtype",
        "f16",
        "--outfile",
        output,
        "--use-temp-file",
    ]
    if any(arch in DRAFT_ARCHITECTURES for arch in architectures):
        target = target_repository(repo)
        print(f"hf-gguf: using {target} for the draft tokenizer and target metadata", flush=True)
        target_dir = snapshot_download(
            repo_id=target,
            allow_patterns=[
                "LICENSE",
                "*.json",
                "*.jinja",
                "*.md",
                "*.model",
                "*.txt",
                "tokenizer-compat/*",
            ],
        )
        command.extend(("--target-model-dir", target_dir))

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
