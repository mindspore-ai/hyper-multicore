#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Run one command on idle Ascend devices. Usage: npu_run.py -n 2 -- python train.py"""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

POLL_SECONDS = 2
WAIT_SECONDS = 300
VISIBLE = "ASCEND_RT_VISIBLE_DEVICES"


def log(message: str) -> None:
    """Record the acquisition window and selected devices on stderr."""
    print(time.strftime("%F %T"), message, file=sys.stderr, flush=True)


def idle_cards(report: str) -> list[int]:
    """Require a healthy device row and a positive indication of no processes."""
    healthy = set()
    busy = set()
    empty = set()
    for line in report.splitlines():
        fields = [part.strip() for part in line.split("|")]
        if len(fields) >= 5 and fields[1].isdigit():
            if fields[3] == "OK":
                healthy.add(int(fields[1]))
            if fields[2].isdigit():
                busy.add(int(fields[1]))
        match = re.search(r"No running processes found in NPU\s+(\d+)\b", line)
        if match:
            empty.add(int(match[1]))
    return sorted((healthy & empty) - busy)


def query(deadline: float) -> list[int] | None:
    """Distinguish an unreadable inventory from a valid report with no free cards."""
    left = deadline - time.monotonic()
    if left <= 0:
        return None
    try:
        result = subprocess.run(["npu-smi", "info"], text=True, capture_output=True,
                                timeout=min(left, POLL_SECONDS), check=True, errors="replace")
    except subprocess.TimeoutExpired:
        log("Device query timed out")
        return None
    except subprocess.CalledProcessError as error:
        log(f"Device query failed ({error.returncode}): {error.stderr.strip()[:160]}")
        return None
    if not re.search(r"\|\s*\d+\s*\|[^|]+\|\s*OK\s*\|", result.stdout):
        log("No healthy device rows in npu-smi output")
        return None
    if not re.search(r"No running processes found in NPU\s+\d+|\|\s*\d+\s*\|\s*\d+\s*\|", result.stdout):
        log("No process inventory in npu-smi output")
        return None
    return idle_cards(result.stdout)


def reserve(cards: list[int], count: int, directory: Path) -> dict[int, int]:
    """Acquire a full set or release all locks without holding a partial allocation."""
    leases = {}
    try:
        for card in cards:
            fd = os.open(directory / f"{card}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            leases[card] = fd
            if len(leases) == count:
                return leases
        return {}
    finally:
        if len(leases) < count:
            for fd in leases.values():
                os.close(fd)


def _launch(leases: dict[int, int], command: list[str], deadline: float) -> None:
    """Recheck under the lease and hold each lock through exec."""
    try:
        if not leases or not set(leases).issubset(query(deadline) or ()) or time.monotonic() >= deadline:
            return
        selected = ",".join(str(n) for n in leases)
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=selected)
        log(f"assigned {VISIBLE}={selected} command={command[0]}")
        for fd in leases.values():
            os.set_inheritable(fd, True)
        os.execvpe(command[0], command, env)
    finally:
        for fd in leases.values():
            os.close(fd)


def dispatch(count: int, command: list[str], allowed: set[int] | None, directory: Path) -> int:
    """Poll on a monotonic two-second cadence. The deadline only covers acquisition."""
    start = time.monotonic()
    deadline = start + WAIT_SECONDS
    tick = start
    last = None
    attempts = 0
    successful = 0
    while time.monotonic() < deadline:
        attempts += 1
        cards = query(deadline)
        if cards is not None:
            successful += 1
        free = [n for n in cards or () if allowed is None or n in allowed]
        if free != last or (attempts - 1) % 15 == 0:
            log(f"poll={attempts} need={count} idle={free} elapsed={time.monotonic()-start:.1f}s")
            last = free
        if len(free) >= count and time.monotonic() < deadline:
            _launch(reserve(free, count, directory), command, deadline)
        tick += POLL_SECONDS
        now = time.monotonic()
        # A timed-out probe can return just after its deadline. Start the next
        # immediately instead of sleeping through another polling interval.
        if now - tick >= POLL_SECONDS:
            tick = now
        time.sleep(max(0, min(tick, deadline) - now))
    if not successful:
        log("No successful device query, command not started")
        return 125
    log(f"timeout after {WAIT_SECONDS}s ({attempts} polls), need={count}, command not started")
    return 124


def main() -> int:
    """Validate the allocation request and replace this process with the assigned job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--cards", type=int, required=True, help="number of physical NPUs")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.cards < 1 or not command:
        parser.error("provide a positive --cards and a command after --")
    allowed = None
    if VISIBLE in os.environ:
        raw = os.environ[VISIBLE]
        if not re.fullmatch(r"\d+(,\d+)*", raw):
            parser.error(f"invalid {VISIBLE}")
        allowed = set(map(int, raw.split(",")))
        if len(allowed) < args.cards:
            parser.error(f"{VISIBLE} contains fewer devices than requested")
    for program in ("npu-smi", command[0]):
        if not shutil.which(program):
            log(f"program not found or not executable: {program}")
            return 127
    directory = Path("/tmp") / f"hmc-npu-run-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        parser.error("invalid lock directory")
    return dispatch(args.cards, command, allowed, directory)


if __name__ == "__main__":
    sys.exit(main())
