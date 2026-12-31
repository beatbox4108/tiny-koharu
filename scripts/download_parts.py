"""Download selected Danbooru2024 tar parts (e.g., 0950 -> 0100 step 50) and metadata.parquet.

Supports adaptive parallel HTTP Range requests to reach target throughput (default 200 Mbps)
while writing large contiguous chunks (16 MiB) to keep 5400RPM HDD seek overhead minimal.

Usage:
    python scripts/download_parts.py
    python scripts/download_parts.py --repo deepghs/danbooru2024
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from huggingface_hub import get_token, hf_hub_url

DEFAULT_HDD_LOCK_PATH = Path(r"W:\Danbooru2024\.hdd_read.lock")


def _wait_while_hdd_read_locked(lock_path: Path = DEFAULT_HDD_LOCK_PATH, poll_sec: float = 1.0) -> None:
    """Cooperatively pause disk writes while training/preprocessing is reading from the HDD."""
    warned = False
    while lock_path.exists():
        try:
            text = lock_path.read_text(encoding="utf-8").strip()
            if text.isdigit():
                pid = int(text)
                try:
                    os.kill(pid, 0)
                except PermissionError:
                    pass
                except OSError:
                    lock_path.unlink(missing_ok=True)
                    break
        except OSError:
            break
        if not warned:
            print(f"[io-yield] Pausing HDD write while {lock_path.name} is active...", flush=True)
            warned = True
        time.sleep(poll_sec)


def wait_for_file_unlocked(path: Path, poll_sec: float = 5.0) -> None:
    """Wait until an existing file is no longer exclusively locked (e.g. copy in progress)."""
    if not path.exists():
        return
    while True:
        try:
            with path.open("rb"):
                return
        except PermissionError:
            print(f"[wait] {path} is still being copied/locked. Retrying in {poll_sec:.0f}s...", flush=True)
            time.sleep(poll_sec)


def resolve_download_url(repo_id: str, remote_path: str, token: str) -> tuple[str, int, bool]:
    """Resolve HF URL redirect and return (final_url, total_size, supports_ranges)."""
    url = hf_hub_url(repo_id=repo_id, filename=remote_path, repo_type="dataset")
    headers = {"Authorization": f"Bearer {token}", "Range": "bytes=0-0"}
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            final_url = str(resp.url)
            content_range = resp.headers.get("content-range", "")
            if resp.status_code == 206 and "/" in content_range:
                total_size = int(content_range.split("/")[-1])
                supports_ranges = True
            else:
                total_size = int(resp.headers.get("content-length", "0"))
                supports_ranges = resp.headers.get("accept-ranges", "").lower() == "bytes"
            return final_url, total_size, supports_ranges


def measure_single_stream_mbps(url: str, token: str, sample_bytes: int = 8 * 1024 * 1024) -> float:
    """Measure single-stream download throughput over an initial sample chunk."""
    headers = {"Range": f"bytes=0-{sample_bytes - 1}"}
    if "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    t0 = time.perf_counter()
    got = 0
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url, headers=headers) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                got += len(chunk)
    dt = max(time.perf_counter() - t0, 1e-6)
    return (got * 8.0) / (dt * 1_000_000.0)


def download_parallel_range(
    repo_id: str,
    remote_path: str,
    dest_path: Path,
    token: str,
    chunk_mb: int = 16,
    target_mbps: float = 200.0,
    min_single_mbps: float = 100.0,
    max_workers: int = 8,
    forced_workers: int | None = None,
) -> None:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(
            f"[skip] Already exists: {dest_path.name} ({dest_path.stat().st_size / (1024**3):.2f} GB)",
            flush=True,
        )
        return

    final_url, total_size, supports_ranges = resolve_download_url(repo_id, remote_path, token)
    if total_size <= 0:
        raise RuntimeError(f"Could not determine content length for {repo_id}/{remote_path}")

    if forced_workers is not None:
        workers = max(1, min(max_workers, forced_workers))
    elif not supports_ranges or total_size < chunk_mb * 1024 * 1024 * 2:
        workers = 1
    else:
        single_mbps = measure_single_stream_mbps(final_url, token)
        if single_mbps >= min_single_mbps:
            workers = 1
        else:
            needed = int((target_mbps / max(single_mbps, 5.0)) + 0.999)
            workers = max(2, min(max_workers, needed))
        print(
            f"[probe] {dest_path.name}: single-stream {single_mbps:.1f} Mbps -> using {workers} worker(s)",
            flush=True,
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")

    chunk_bytes = chunk_mb * 1024 * 1024
    ranges: list[tuple[int, int]] = []
    for start in range(0, total_size, chunk_bytes):
        end = min(start + chunk_bytes - 1, total_size - 1)
        ranges.append((start, end))

    print(
        f"[download] {repo_id}/{remote_path} ({total_size / (1024**3):.2f} GB, "
        f"{len(ranges)} chunks x {chunk_mb} MiB, workers={workers})",
        flush=True,
    )

    # Pre-create temp file
    with tmp_path.open("wb") as f:
        f.truncate(total_size)

    write_lock = threading.Lock()
    progress_lock = threading.Lock()
    bytes_done = 0
    t_start = time.perf_counter()
    last_log = t_start

    # Pre-signed S3/CDN URLs may expire after some time; refresh if 403/401 occurs.
    url_state = {"url": final_url}
    url_lock = threading.Lock()

    def get_current_url() -> str:
        with url_lock:
            return url_state["url"]

    def refresh_url() -> str:
        with url_lock:
            new_url, _, _ = resolve_download_url(repo_id, remote_path, token)
            url_state["url"] = new_url
            return new_url

    # Keep a single open file handle protected by write_lock for large sequential/chunk writes
    out_file = tmp_path.open("r+b")
    try:
        def fetch_chunk(start: int, end: int) -> int:
            expected = end - start + 1
            for attempt in range(1, 6):
                cur_url = get_current_url()
                headers = {"Range": f"bytes={start}-{end}"}
                if "huggingface.co" in cur_url:
                    headers["Authorization"] = f"Bearer {token}"
                try:
                    buf = bytearray()
                    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                        with client.stream("GET", cur_url, headers=headers) as resp:
                            if resp.status_code in (401, 403):
                                refresh_url()
                                raise httpx.HTTPStatusError(
                                    f"Status {resp.status_code}, refreshed URL",
                                    request=resp.request,
                                    response=resp,
                                )
                            resp.raise_for_status()
                            for piece in resp.iter_bytes(chunk_size=512 * 1024):
                                buf.extend(piece)
                    if len(buf) != expected:
                        raise IOError(f"Short read: got {len(buf)}, expected {expected}")
                    with write_lock:
                        _wait_while_hdd_read_locked(dest_path.parent / ".hdd_read.lock")
                        out_file.seek(start)
                        out_file.write(buf)
                    return expected
                except Exception as exc:
                    if attempt == 5:
                        raise RuntimeError(f"Chunk {start}-{end} failed after 5 attempts: {exc}") from exc
                    time.sleep(min(2.0 * attempt, 10.0))
            return 0

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(fetch_chunk, s, e) for s, e in ranges]
            for fut in as_completed(futures):
                n = fut.result()
                with progress_lock:
                    bytes_done += n
                    now = time.perf_counter()
                    if now - last_log >= 10.0 or bytes_done == total_size:
                        dt = max(now - t_start, 1e-6)
                        mbps = (bytes_done * 8.0) / (dt * 1_000_000.0)
                        pct = (bytes_done / total_size) * 100.0
                        print(
                            f"  [{dest_path.name}] {pct:5.1f}% "
                            f"({bytes_done / (1024**3):.2f}/{total_size / (1024**3):.2f} GB) "
                            f"@ {mbps:.1f} Mbps",
                            flush=True,
                        )
                        last_log = now
    finally:
        out_file.flush()
        out_file.close()

    if tmp_path.stat().st_size != total_size:
        raise RuntimeError(
            f"Size mismatch for {tmp_path}: {tmp_path.stat().st_size} != {total_size}"
        )
    tmp_path.replace(dest_path)
    total_dt = max(time.perf_counter() - t_start, 1e-6)
    avg_mbps = (total_size * 8.0) / (total_dt * 1_000_000.0)
    print(
        f"[done] {dest_path.name}: {total_size / (1024**3):.2f} GB in {total_dt:.1f}s ({avg_mbps:.1f} Mbps)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Danbooru2024 tar parts from Hugging Face.")
    parser.add_argument(
        "--repo",
        default="deepghs/danbooru2024-webp-4Mpixel",
        help="HF dataset repo (default: deepghs/danbooru2024-webp-4Mpixel; or deepghs/danbooru2024)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"W:\Danbooru2024"),
        help="Output directory for tar parts and metadata.parquet",
    )
    parser.add_argument("--start", type=int, default=950, help="Starting part number (descending)")
    parser.add_argument("--end", type=int, default=100, help="Ending part number (descending)")
    parser.add_argument("--step", type=int, default=50, help="Step size between parts")
    parser.add_argument("--parts", type=int, nargs="*", default=None, help="Explicit list of part numbers (overrides start/end/step)")
    parser.add_argument("--chunk-mb", type=int, default=16, help="Range chunk size in MiB")
    parser.add_argument("--target-mbps", type=float, default=200.0, help="Target speed in Mbps")
    parser.add_argument("--max-workers", type=int, default=8, help="Maximum parallel range workers")
    parser.add_argument("--workers", type=int, default=None, help="Force fixed worker count")
    parser.add_argument("--skip-metadata", action="store_true", help="Skip metadata.parquet")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit(
            "Error: Hugging Face authentication is required for gated dataset repos.\n"
            "Run `hf auth login` (or set HF_TOKEN env var) and try again."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wait_for_file_unlocked(args.out_dir / "0050.tar")

    if not args.skip_metadata:
        download_parallel_range(
            repo_id="deepghs/danbooru2024",
            remote_path="metadata.parquet",
            dest_path=args.out_dir / "metadata.parquet",
            token=token,
            chunk_mb=args.chunk_mb,
            target_mbps=args.target_mbps,
            max_workers=args.max_workers,
            forced_workers=args.workers,
        )

    parts = list(args.parts) if args.parts else list(range(args.start, args.end - 1, -args.step))
    print(f"Planned parts ({len(parts)}) from {args.repo}: {[f'{p:04d}.tar' for p in parts]}", flush=True)
    for p in parts:
        fname = f"{p:04d}.tar"
        download_parallel_range(
            repo_id=args.repo,
            remote_path=f"images/{fname}",
            dest_path=args.out_dir / fname,
            token=token,
            chunk_mb=args.chunk_mb,
            target_mbps=args.target_mbps,
            max_workers=args.max_workers,
            forced_workers=args.workers,
        )


if __name__ == "__main__":
    main()
