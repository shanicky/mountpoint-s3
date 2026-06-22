#!/usr/bin/env python3
"""Populate the read-only Redis metadata used by mountpoint-s3's Redis fallback.

This mirrors the schema documented in
`mountpoint-s3-fs/src/superblock/redis_meta.rs` so that `lookup`/`readdir` can be
served from Redis instead of S3 HeadObject + ListObjectsV2.

Schema (one Redis HASH per directory):
  KEY   = "<bucket>/<mount-prefix><dir-path>/"
  FIELD = "child/<immediate-child-name>" for an entry, plus "complete" as the
          completeness marker.
  VALUE = "F|<size>|<etag>" for a file, "D" for a subdirectory, or
          "<child_count>" for "complete".

The etag is stored VERBATIM as S3 returns it, INCLUDING the surrounding double
quotes -- mountpoint pins reads with `if_match`, so a wrong etag => ESTALE.
boto3's ListObjectsV2 already returns the quoted form, so we store it as-is.

Mountpoint treats Redis as read-only and falls back to S3 on any miss. It only
trusts a directory hash after "complete" is present and matches the child count,
so this importer writes that marker last.

Usage:
  pip install boto3 redis
  ./redis-meta-import.py --bucket BUCKET --prefix checkpoints/<run>/<iter>/ \
      --redis-url redis://HOST:6379 [--replace] [--dry-run]

Notes:
- --prefix MUST be the same prefix you pass to `mount-s3 --prefix` and MUST end
  with "/". It becomes the mount root; its HASH key is "<bucket>/<prefix>".
- --replace deletes existing HASHes under the bucket/prefix before loading so
  stale entries don't linger. Omit it to only add/overwrite; stale extra fields
  are safe, but mountpoint will see the count mismatch and fall back to S3.
"""

import argparse
import sys

CHILD_FIELD_PREFIX = "child/"
COMPLETE_FIELD = "complete"


def redis_key(bucket, dir_key):
    return f"{bucket}/{dir_key}"


def child_field(name):
    return f"{CHILD_FIELD_PREFIX}{name}"


def redis_glob_escape(value):
    return "".join("\\" + c if c in "\\*?[]" else c for c in value)


def iter_objects(s3, bucket, prefix):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["ETag"], obj["Size"]


def build_hashes(prefix, objects):
    """Return {dir_full_key: {child_field: value}} covering every directory level
    from the mount-prefix root down to each object."""
    hashes = {prefix: {}}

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
            ensure(cur)[child_field(seg)] = "D"
            cur = cur + seg + "/"
        leaf = parts[-1]
        if leaf == "":  # path ended with "/", already handled as a dir
            ensure(cur)
            continue
        ensure(cur)[child_field(leaf)] = f"F|{size}|{etag}"
    return hashes


def main():
    ap = argparse.ArgumentParser(description="Populate Redis metadata for mountpoint-s3.")
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", required=True, help='mount prefix, must end with "/"')
    ap.add_argument("--redis-url", required=True, help="redis://host:port[/db]")
    ap.add_argument("--region", default=None)
    ap.add_argument("--replace", action="store_true",
                    help="DEL existing HASHes under the bucket/prefix before loading")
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
            sample = next(iter(hashes[d].items()), None)
            print(f"  HASH {redis_key(args.bucket, d)!r}: {len(hashes[d])} fields  e.g. {sample!r}")
        if n_dirs > 20:
            print(f"  ... and {n_dirs - 20} more")
        return

    r = redis.Redis.from_url(args.redis_url)
    if args.replace:
        cursor, deleted = 0, 0
        pattern = redis_glob_escape(redis_key(args.bucket, args.prefix)) + "*"
        while True:
            cursor, keys = r.scan(cursor, match=pattern, count=1000)
            # only delete keys that are HASHes we manage (full dir keys)
            for k in keys:
                if r.type(k) == b"hash":
                    r.delete(k)
                    deleted += 1
            if cursor == 0:
                break
        print(f"replace: deleted {deleted} existing HASHes")

    pipe = r.pipeline(transaction=False)
    for d in hashes:
        pipe.hdel(redis_key(args.bucket, d), COMPLETE_FIELD)
    pipe.execute()

    pipe = r.pipeline(transaction=False)
    wrote_fields = False
    for d, fields in hashes.items():
        if fields:
            pipe.hset(redis_key(args.bucket, d), mapping=fields)
            wrote_fields = True
    if wrote_fields:
        pipe.execute()

    pipe = r.pipeline(transaction=False)
    for d, fields in hashes.items():
        pipe.hset(redis_key(args.bucket, d), COMPLETE_FIELD, len(fields))
    pipe.execute()
    print(f"loaded {n_entries} entries into {n_dirs} HASHes")


if __name__ == "__main__":
    sys.exit(main())
