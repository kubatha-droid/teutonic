"""R2 durability layer for Teutonic-VIII.

Best-effort sync of full checkpoints, submission checkpoints, and logs to
Cloudflare R2 via the authenticated S3 API endpoint (NOT the public
r2.dev path which is throttled). Failures log-and-continue; never block
training. This mirrors the Hippius triple-endpoint failover precedent
already in shard_loader.py.

This module is the R2 layer skeleton; the Step 16 driver wires it up to
checkpoint-write hooks and to a background uploader subprocess. Step 15
verifies the layer exists, log-and-continue semantics hold under simulated
failures, and the YAML config schema can express R2 settings.

R2 credentials are read from /root/env.sh (see BRANCH_STATE.md):
    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
    R2_ENDPOINT (https://<account>.r2.cloudflarestorage.com),
    R2_BUCKET (default: teutonic).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


class R2Uploader:
    """Best-effort R2 sync. Every public method catches exceptions and
    logs at WARNING; never raises into the training loop.

    The boto3 client is created lazily on first use so a CPU box / a
    box without R2 creds can still import this module.
    """

    def __init__(self, bucket: str, endpoint: str,
                 access_key_id: Optional[str] = None,
                 secret_access_key: Optional[str] = None,
                 multipart_chunksize_mb: int = 64,
                 multipart_threshold_mb: int = 64,
                 upload_concurrency: int = 16):
        self.bucket = bucket
        self.endpoint = endpoint
        self.access_key_id = access_key_id or os.environ.get("R2_ACCESS_KEY_ID")
        self.secret_access_key = secret_access_key or os.environ.get("R2_SECRET_ACCESS_KEY")
        self.multipart_chunksize_mb = multipart_chunksize_mb
        self.multipart_threshold_mb = multipart_threshold_mb
        self.upload_concurrency = upload_concurrency
        self._client = None
        self._client_init_failed = False

    @classmethod
    def from_config(cls, cfg: dict) -> Optional["R2Uploader"]:
        """Build an uploader from a parsed run-config dict. Returns None
        if `durability.r2.enabled` is false or the section is missing."""
        r2 = (cfg.get("durability") or {}).get("r2") or {}
        if not r2.get("enabled"):
            return None
        return cls(
            bucket=r2.get("bucket", "teutonic"),
            endpoint=r2.get("endpoint", ""),
            multipart_chunksize_mb=r2.get("multipart_chunksize_mb", 64),
            multipart_threshold_mb=r2.get("multipart_threshold_mb", 64),
            upload_concurrency=r2.get("upload_concurrency", 16),
        )

    def _client_or_none(self):
        """Lazy boto3 client. Returns None on creds-missing or import-failure
        to keep the rest of the API best-effort."""
        if self._client is not None:
            return self._client
        if self._client_init_failed:
            return None
        try:
            import boto3
            from botocore.config import Config as BotoConfig
            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint,
                aws_access_key_id=self.access_key_id,
                aws_secret_access_key=self.secret_access_key,
                config=BotoConfig(
                    s3={"addressing_style": "path"},
                    max_pool_connections=self.upload_concurrency,
                ),
            )
            return self._client
        except Exception as e:
            log.warning("R2 client init failed (%s); R2 sync disabled for this run", e)
            self._client_init_failed = True
            return None

    def sync_file(self, local_path: str | Path, key: str) -> bool:
        """Upload a single file. Returns True on success, False otherwise.
        Never raises."""
        client = self._client_or_none()
        if client is None:
            return False
        try:
            from boto3.s3.transfer import TransferConfig
            cfg = TransferConfig(
                multipart_threshold=self.multipart_threshold_mb * 1024 * 1024,
                multipart_chunksize=self.multipart_chunksize_mb * 1024 * 1024,
                max_concurrency=self.upload_concurrency,
                use_threads=True,
            )
            client.upload_file(str(local_path), self.bucket, key, Config=cfg)
            return True
        except Exception as e:
            log.warning("R2 sync_file failed for %s -> %s: %s", local_path, key, e)
            return False

    def sync_dir(self, local_dir: str | Path, key_prefix: str) -> tuple[int, int]:
        """Upload every regular file under `local_dir` to `key_prefix/<rel>`.
        Returns (n_succeeded, n_failed). Never raises."""
        local_dir = Path(local_dir)
        if not local_dir.is_dir():
            log.warning("R2 sync_dir: %s is not a directory", local_dir)
            return 0, 0
        ok = fail = 0
        for p in sorted(local_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(local_dir).as_posix()
            key = f"{key_prefix.rstrip('/')}/{rel}"
            if self.sync_file(p, key):
                ok += 1
            else:
                fail += 1
        return ok, fail

    def download_file(self, key: str, local_path: str | Path) -> bool:
        """Download a single object to `local_path`. Returns True on
        success, False otherwise. Never raises. Creates parent dirs."""
        client = self._client_or_none()
        if client is None:
            return False
        try:
            local_path = Path(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(self.bucket, key, str(local_path))
            return True
        except Exception as e:
            log.warning("R2 download_file failed for %s -> %s: %s",
                        key, local_path, e)
            return False

    def delete_prefix(self, key_prefix: str) -> int:
        """Best-effort delete of every object under `key_prefix`. Returns
        count deleted; 0 on any error. Never raises. Used by the
        candidate-pool LRU eviction + dead-candidate cleanup."""
        client = self._client_or_none()
        if client is None:
            return 0
        try:
            paginator = client.get_paginator("list_objects_v2")
            keys: list[str] = []
            for page in paginator.paginate(Bucket=self.bucket, Prefix=key_prefix):
                for obj in (page.get("Contents") or []):
                    if "Key" in obj:
                        keys.append(obj["Key"])
            if not keys:
                return 0
            # delete_objects caps at 1000 per call.
            deleted = 0
            for i in range(0, len(keys), 1000):
                batch = keys[i:i + 1000]
                client.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": k} for k in batch]},
                )
                deleted += len(batch)
            return deleted
        except Exception as e:
            log.warning("R2 delete_prefix failed for prefix=%s: %s", key_prefix, e)
            return 0

    def prune(self, key_prefix: str, keep_n: int) -> int:
        """Keep the most-recent `keep_n` objects under key_prefix; delete
        the rest. Returns count deleted; 0 on any error."""
        client = self._client_or_none()
        if client is None:
            return 0
        try:
            paginator = client.get_paginator("list_objects_v2")
            objects = []
            for page in paginator.paginate(Bucket=self.bucket, Prefix=key_prefix):
                objects.extend(page.get("Contents") or [])
            objects.sort(key=lambda o: o.get("LastModified"), reverse=True)
            to_delete = objects[keep_n:]
            if not to_delete:
                return 0
            client.delete_objects(
                Bucket=self.bucket,
                Delete={"Objects": [{"Key": o["Key"]} for o in to_delete]},
            )
            return len(to_delete)
        except Exception as e:
            log.warning("R2 prune failed for prefix=%s: %s", key_prefix, e)
            return 0
