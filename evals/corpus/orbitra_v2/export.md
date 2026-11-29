# Data export

## Availability

Data export is available on Pro and Enterprise. Starter workspaces cannot export data.

## Formats and destinations

Exports are written as CSV or Parquet to an Amazon S3 bucket or a Google Cloud Storage bucket, or offered as a download from the browser.

## Schedules

Pro workspaces can schedule exports daily. Enterprise workspaces can schedule exports daily or hourly.

## Size limits

Each export file is at most 5 GB; larger exports are split into several files. An export can only include raw events that are still within the retention period.
