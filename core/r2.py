import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3


def get_r2_client():
    account_id = os.environ["R2_ACCOUNT_ID"]
    return boto3.client(
        service_name="s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def upload_files_parallel(items: list[tuple[str, str, str, int]], max_workers: int = 8) -> None:
    """
    items: [(local_path, r2_key, content_type, max_age_seconds), ...]
    """
    bucket = os.environ["R2_BUCKET"]
    s3 = get_r2_client()

    def _upload(item):
        local_path, r2_key, content_type, max_age = item
        s3.upload_file(
            local_path,
            bucket,
            r2_key,
            ExtraArgs={
                "ContentType": content_type,
                "CacheControl": f"public, max-age={max_age}",
            },
        )
        return r2_key

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_upload, it) for it in items]
        for f in as_completed(futures):
            f.result()


def upload_json(r2_key: str, payload: dict, max_age: int = 300) -> None:
    bucket = os.environ["R2_BUCKET"]
    s3 = get_r2_client()
    s3.put_object(
        Bucket=bucket,
        Key=r2_key,
        Body=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        ContentType="application/json",
        CacheControl=f"public, max-age={max_age}",
    )
