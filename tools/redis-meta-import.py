#!/usr/bin/env python3
"""Populate the read-only Redis metadata used by mountpoint-s3's Redis fallback.

This mirrors the schema documented in
`mountpoint-s3-fs/src/superblock/redis_meta.rs` so that `lookup`/`readdir` can be
served from Redis instead of S3 HeadObject + ListObjectsV2.

Schema (one Redis HASH per directory):
  KEY   = the directory's FULL S3 key, i.e. "<mount-prefix><dir-path>/"
          (includes the mount prefix, always ends with "/").
  FIELD = the immediate child name (no "/").
  VALUE = "F\x1f<etag>\x1f<size>" for a file, or "D" for a subdirectory,
          where \x1f is the ASCII unit separator (0x1F).

The etag is stored VERBATIM as S3 returns it, INCLUDING the surrounding double
quotes -- mountpoint pins reads with `if_match`, so a wrong etag => ESTALE.
boto3's ListObjectsV2 already returns the quoted form, so we store it as-is.

Mountpoint treats this as a read-only cache and falls back to S3 on any miss, so
this importer only ever needs to ADD entries; it never has to be perfectly live.

Usage:
  pip install boto3 redis
  ./redis-meta-import.py --bucket BUCKET --prefix checkpoints/<run>/<iter>/ \
      --redis-url redis://HOST:6379 [--replace] [--dry-run]

Notes:
- --prefix MUST be the same prefix you pass to `mount-s3 --prefix` and MUST end
  with "/". It becomes the mount root; its HASH key is the prefix itself.
- --replace first deletes existing HASHes under the prefix (SCAN MATCH) so stale
  entries don't linger. Omit it to only add/overwrite.
"""

import argparse
import sys

US = "\x1f"  # field separator, must match FIELD_SEPARATOR in redis_meta.rs


def iter_objects(s3, bucket, prefix):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["ETag"], obj["Size"]


def build_hashes(prefix, objects):
    """Return {dir_full_key: {child_name: value}} covering every directory level
    from the mount-prefix root down to each object."""
    hashes = {}

    def ensure(d):
        return hashes.setdefault(d, {})

    for key, etag, size in objects:
        if key.endswith("/"):
            # explicit "directory marker" object; the directory itself is created
            # as a D entry in its parent below, so skip the zero-byte marker.
            rel = key[len(prefix):]
            if not rel:
                continue
        rel = key[len(prefix):]
        if not rel:
            continue
        parts = rel.split("/")
        # walk directories: parent of each path segment
        cur = prefix
        for seg in parts[:-1]:
            ensure(cur)[seg] = "D"
            cur = cur + seg + "/"
        leaf = parts[-1]
        if leaf == "":  # path ended with "/", already handled as a dir
            continue
        ensure(cur)[leaf] = f"F{US}{etag}{US}{size}"
    return hashes


def main():
    ap = argparse.ArgumentParser(description="Populate Redis metadata for mountpoint-s3.")
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", required=True, help='mount prefix, must end with "/"')
    ap.add_argument("--redis-url", required=True, help="redis://host:port[/db]")
    ap.add_argument("--region", default=None)
    ap.add_argument("--replace", action="store_true",
                    help="DEL existing HASHes under the prefix before loading")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.prefix.endswith("/"):
        ap.error('--prefix must end with "/" (it is the mount root)')

    import boto3
    import redis

    s3 = boto3.client("s3", region_name=args.region)
    hashes = build_hashes(args.prefix, iter_objects(s3, args.bucket, args.prefix))

    n_dirs = len(hashes)
    n_entries = sum(len(v) for v in hashes.values())
    print(f"{n_dirs} directories, {n_entries} entries under s3://{args.bucket}/{args.prefix}")

    if args.dry_run:
        for d in sorted(hashes)[:20]:
            print(f"  HASH {d!r}: {len(hashes[d])} fields  e.g. {next(iter(hashes[d].items()))!r}")
        if n_dirs > 20:
            print(f"  ... and {n_dirs - 20} more")
        return

    r = redis.Redis.from_url(args.redis_url)
    if args.replace:
        cursor, deleted = 0, 0
        while True:
            cursor, keys = r.scan(cursor, match=f"{args.prefix}*", count=1000)
            # only delete keys that are HASHes we manage (full dir keys)
            for k in keys:
                if r.type(k) == b"hash":
                    r.delete(k)
                    deleted += 1
            if cursor == 0:
                break
        print(f"replace: deleted {deleted} existing HASHes")

    pipe = r.pipeline(transaction=False)
    for d, fields in hashes.items():
        pipe.hset(d, mapping=fields)
    pipe.execute()
    print(f"loaded {n_entries} entries into {n_dirs} HASHes")


if __name__ == "__main__":
    sys.exit(main())
