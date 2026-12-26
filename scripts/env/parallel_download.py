#!/usr/bin/env python3
"""Resumable multi-connection HTTP Range downloader for large release assets."""
import argparse
import concurrent.futures
import json
import os
import ssl
import threading
import time
import urllib.request

write_lock = threading.Lock()
done_bytes = 0
total_bytes = 0
SSL_CTX = None


def _urlopen(req, timeout=180):
    if SSL_CTX is None:
        return urllib.request.urlopen(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX)


def load_state(path):
    try:
        with open(path) as f:
            return set(json.load(f))
    except Exception:
        return set()


def save_state(path, done):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sorted(done), f)
    os.replace(tmp, path)


def fetch_range(url, idx, start, end, path, done, state_path, retries=20):
    global done_bytes
    expected = end - start + 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
            with _urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != expected:
                raise IOError(f"short read {len(data)} != {expected}")
            with write_lock:
                with open(path, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                    f.flush()
                done.add(idx)
                save_state(state_path, done)
                done_bytes += len(data)
                if done_bytes % (64 << 20) < len(data):
                    print(f"{done_bytes / (1 << 20):.0f}/{total_bytes / (1 << 20):.0f} MB", flush=True)
            return
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"chunk {idx} ({start}-{end}) failed: {e}")
            time.sleep(min(15, 1 + attempt))


def main():
    global total_bytes, SSL_CTX, done_bytes
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--connections", type=int, default=12)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS verification if system CA lacks vendor chain")
    args = ap.parse_args()
    if args.insecure:
        SSL_CTX = ssl._create_unverified_context()

    for attempt in range(8):
        try:
            req = urllib.request.Request(args.url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with _urlopen(req, timeout=60) as r:
                total_bytes = int(r.headers["Content-Length"])
            break
        except Exception as e:
            print(f"HEAD retry {attempt + 1}: {e}", flush=True)
    else:
        raise SystemExit("failed to get Content-Length")

    state_path = args.out + ".state"
    done = load_state(state_path)
    if not os.path.exists(args.out) or os.path.getsize(args.out) != total_bytes:
        with open(args.out, "wb") as f:
            f.truncate(total_bytes)
        done = set()
        save_state(state_path, done)

    chunk = args.chunk_mb << 20
    ranges = [(i, s, min(s + chunk - 1, total_bytes - 1))
              for i, s in enumerate(range(0, total_bytes, chunk))]
    done_bytes = sum(e - s + 1 for i, s, e in ranges if i in done)
    pending = [r for r in ranges if r[0] not in done]
    print(f"Downloading {total_bytes} bytes: {len(pending)}/{len(ranges)} chunks pending "
          f"({done_bytes / (1 << 20):.0f} MB already done), {args.connections} connections", flush=True)
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.connections) as pool:
            futs = [pool.submit(fetch_range, args.url, i, s, e, args.out, done, state_path)
                    for i, s, e in pending]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    print(f"DONE {args.out} ({total_bytes} bytes)", flush=True)


if __name__ == "__main__":
    main()
