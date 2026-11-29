# Troubleshooting ingestion

## Finding dropped events

Ingestion > Health shows how many events were rejected in the last 7 days, grouped by reason.

## Clock skew

If many events are rejected for their timestamps, check the clock of the sending machines. Devices with a wrong clock often send events dated in the future.

## Storage permissions

For Amazon S3, the role used by Orbitra needs s3:GetObject and s3:ListBucket on the bucket. For Google Cloud Storage, grant the Storage Object Viewer role to the Orbitra service account.

## File formats

Object storage sources accept JSON lines, Parquet and CSV files, optionally gzip-compressed. Files larger than 5 GB are skipped and reported in Ingestion > Health.
