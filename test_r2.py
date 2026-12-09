import json
import os
from datetime import datetime, timezone
import boto3


def main():
    account_id = os.environ["R2_ACCOUNT_ID"]
    bucket = os.environ["R2_BUCKET"]

    s3 = boto3.client(
        service_name="s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )

    payload = {
        "service": "kriyomet-pipeline",
        "status": "ok",
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    s3.put_object(
        Bucket=bucket,
        Key="v1/health.json",
        Body=json.dumps(payload, indent=2).encode("utf-8"),
        ContentType="application/json",
        CacheControl="public, max-age=60",
    )
    print("BASARILI: v1/health.json R2'ye yuklendi.")


if __name__ == "__main__":
    main()
