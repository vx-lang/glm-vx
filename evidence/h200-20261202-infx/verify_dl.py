"""Check a local copy of zai-org/GLM-5.3 against the Hub: every file at its Hub size, and with --hash-recent S the
LFS files modified within S seconds of the newest one also by SHA-256. A bad file is deleted with its download
metadata, so the next `hf download` fetches it again. Exit status 0 when every file is good.

    verify_dl.py DIR [--hash-recent SECONDS]
"""
import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile

REPO = 'zai-org/GLM-5.3'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def drop(d, rel):
    for p in (d / rel, d / '.cache' / 'huggingface' / 'download' / (rel + '.metadata')):
        if p.exists():
            p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('--hash-recent', type=float)
    a = ap.parse_args()
    files = [f for f in HfApi().list_repo_tree(REPO, recursive=True) if isinstance(f, RepoFile)]
    bad = []
    for f in files:
        p = a.dir / f.path
        size = p.stat().st_size if p.exists() else -1
        if size != f.size:
            bad.append((f.path, f'size {size}, not {f.size}'))
    if a.hash_recent is not None:
        have = [(f, a.dir / f.path) for f in files if f.lfs and (a.dir / f.path).exists()]
        if have:
            newest = max(p.stat().st_mtime for _, p in have)
            recent = [(f, p) for f, p in have if p.stat().st_mtime >= newest - a.hash_recent]
            with ProcessPoolExecutor(16) as ex:
                for (f, p), h in zip(recent, ex.map(sha256, [p for _, p in recent])):
                    want = f.lfs.sha256 if hasattr(f.lfs, 'sha256') else f.lfs['sha256']
                    if h != want:
                        bad.append((f.path, 'sha256 differs'))
            print(f'hashed {len(recent)} recent files')
    for rel, why in bad:
        drop(a.dir, rel)
    print(f'verify: {len(files)} files, {len(bad)} bad: {bad[:6]}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
