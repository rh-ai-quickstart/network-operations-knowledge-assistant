"""Training-data source resolution: local path or s3:// URI.

The chart passes an ``s3://`` URI (the SDG output in S4, fetched with the
S4 credentials from the ``S4_*`` env vars the chart sets on the TrainJob);
a local path keeps the trainer runnable from a Workbench against a
downloaded file.
"""

import logging

from common.s4 import S4Settings, parse_s3_uri, s4_client

logger = logging.getLogger(__name__)


def read_train_data(path: str, settings: S4Settings | None = None, client=None) -> str:
    """The training JSONL as text, from a local file or an s3:// URI."""
    if path.startswith("s3://"):
        bucket, key = parse_s3_uri(path)
        client = client or s4_client(settings or S4Settings.from_env(default_bucket=""))
        logger.info("reading training data from s3://%s/%s", bucket, key)
        return client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    with open(path, encoding="utf-8") as handle:
        logger.info("reading training data from %s", path)
        return handle.read()
