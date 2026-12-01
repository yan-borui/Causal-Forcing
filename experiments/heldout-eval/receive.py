"""Copy this study's evidence over SSH without extracting links or replacing a differing local file."""

import argparse
import filecmp
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile


BASE = Path(__file__).resolve().parent


def receive(host, port, remote, first, cache, videos):
    if not re.fullmatch(r"[a-zA-Z0-9_@.:-]+", host) or host.startswith("-"):
        raise ValueError("Invalid SSH host")
    ssh = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-p",
        str(port),
        host,
    ]
    if first:
        prompt = json.loads(
            (BASE / "prompts_heldout.json").read_text(encoding="utf-8")
        )[0]
        pid = prompt["id"]
        names = [
            f"deep/output/{kind}/{pid:03d}-{arm}.{extension}"
            for arm in ("attention", "capped")
            for kind, extension in (("meta", "json"), ("videos", "mp4"))
        ]
        names.append(f"deep/output/meta/{pid:03d}-pair.json")
    elif cache:
        phase = subprocess.check_output(
            [*ssh, "cat " + shlex.quote(remote + "/run.status")], text=True
        ).strip()
        if phase not in (
            "generate sliding",
            "generate official",
            "score subject",
            "score quality",
            "score motion",
            "scored",
            "0",
        ):
            raise ValueError(
                f"Deep pair generation has not completed, observed {phase}"
            )
        names = ["deep/output/meta", "deep/output/traces"]
    elif videos:
        phase = subprocess.check_output(
            [*ssh, "cat " + shlex.quote(remote + "/run.status")], text=True
        ).strip()
        if phase not in (
            "score subject",
            "score quality",
            "score motion",
            "scored",
            "0",
        ):
            raise ValueError(f"Video generation has not completed, observed {phase}")
        names = [
            f"{branch}/output/videos" for branch in ("deep", "sliding", "official")
        ]
    else:
        status = subprocess.check_output(
            [*ssh, "cat " + shlex.quote(remote + "/run.status")], text=True
        ).strip()
        if status != "0":
            raise ValueError(
                f"Full result collection requires successful scoring, observed {status}"
            )
        names = [
            "run.status",
            "run.log",
            "phases.tsv",
            "evaluate_segments.py",
            "output",
        ]
        entries = {
            "deep": (
                "demo_utils",
                "generate.py",
                "cache_probe.py",
                "quota_selection.py",
                "paired_run.py",
            ),
            "sliding": ("demo_utils", "generate_sliding.py", "generate_long.py"),
            "official": ("generate_long.py",),
        }
        for branch, specific in entries.items():
            for item in (
                "output",
                "configs",
                "pipeline",
                "model",
                "trainer",
                "utils",
                "wan",
                *specific,
            ):
                names.append(f"{branch}/{item}")
    cmd = shlex.join(["tar", "-C", remote, "-cf", "-", "--", *names])
    copied = 0
    with subprocess.Popen([*ssh, cmd], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|") as bundle:
            for member in bundle:
                name = PurePosixPath(member.name)
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not any(
                        name == PurePosixPath(root)
                        or PurePosixPath(root) in name.parents
                        for root in names
                    )
                ):
                    raise ValueError(f"Unexpected archive member {member.name}")
                destination = (BASE / name).resolve()
                if not destination.is_relative_to(BASE) or not (
                    member.isdir() or member.isfile()
                ):
                    raise ValueError(
                        f"Unrecognized archive member type or destination {member.name}"
                    )
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent, prefix=".receive-", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                try:
                    with (
                        bundle.extractfile(member) as source,
                        temporary.open("wb") as dest,
                    ):
                        shutil.copyfileobj(source, dest, length=1 << 20)
                    if temporary.stat().st_size != member.size:
                        raise ValueError(f"Incomplete transfer of {name}")
                    if destination.exists():
                        if not filecmp.cmp(temporary, destination, shallow=False):
                            raise ValueError(
                                f"Existing local file differs: {destination}"
                            )
                    else:
                        os.replace(temporary, destination)
                    copied += 1
                finally:
                    temporary.unlink(missing_ok=True)
        process.stdout.close()
        if process.wait() != 0:
            raise RuntimeError(f"Remote tar or SSH exited {process.returncode}")
    print(f"Received or compared {copied} files from the independent run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument(
        "--remote", default="projects/causal-forcing-repro/runs/heldout-eval"
    )
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--first-pair", action="store_true")
    part.add_argument("--completed-cache", action="store_true")
    part.add_argument("--completed-videos", action="store_true")
    args = parser.parse_args()
    receive(
        args.host,
        args.port,
        args.remote,
        args.first_pair,
        args.completed_cache,
        args.completed_videos,
    )
