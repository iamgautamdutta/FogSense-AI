"""Amazon S3 integration for storing datasets, trained ML models, and artifacts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from aws.session import get_boto3_session

logger = logging.getLogger(__name__)


class S3Service:
    """Wrapper around Amazon S3 operations for FogSense AI."""

    def __init__(self, bucket: str, region: Optional[str] = None, client=None):
        self.bucket = bucket
        self.region = region
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = get_boto3_session(self.region).client("s3")
        return self._client

    def upload_file(
        self,
        local_path: Path,
        object_key: str,
        content_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upload a local file (dataset or Joblib model) to S3."""
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Local file does not exist: {path}")
        extra_args = {"ContentType": content_type} if content_type else None
        if extra_args:
            self.client.upload_file(str(path), self.bucket, object_key, ExtraArgs=extra_args)
        else:
            self.client.upload_file(str(path), self.bucket, object_key)
        logger.info("Uploaded %s to s3://%s/%s", path, self.bucket, object_key)
        return {
            "bucket": self.bucket,
            "key": object_key,
            "s3_uri": f"s3://{self.bucket}/{object_key}",
            "size_bytes": path.stat().st_size,
        }

    def download_file(self, object_key: str, local_path: Path) -> Path:
        """Download an S3 object to a local path."""
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, object_key, str(dest))
        logger.info("Downloaded s3://%s/%s to %s", self.bucket, object_key, dest)
        return dest

    def list_objects(self, prefix: str = "") -> List[Dict[str, Any]]:
        """List objects in the configured bucket under the given prefix."""
        resp = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        items = []
        for obj in resp.get("Contents", []):
            items.append(
                {
                    "key": obj["Key"],
                    "size_bytes": int(obj["Size"]),
                    "last_modified": obj["LastModified"].isoformat(),
                }
            )
        return items

    def object_exists(self, object_key: str) -> bool:
        """Return True if the object key exists in the bucket."""
        try:
            self.client.head_object(Bucket=self.bucket, Key=object_key)
            return True
        except Exception:
            return False
