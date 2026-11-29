# Data ingestion

## Sources

Orbitra can ingest events from the HTTP Events API, Amazon S3, Google Cloud Storage and PostgreSQL change data capture. Object storage sources are polled every 15 minutes.

## Batch limits

Each request to the HTTP Events API may contain up to 10 MB of JSON or 5,000 events, whichever is reached first. Individual events larger than 1 MB are rejected.

## Timestamps

Events with a timestamp more than 7 days in the past or more than 1 hour in the future are rejected.

## Schema evolution

New event properties are added to the schema automatically. Changing the type of an existing property requires creating a new property, because existing columns are never altered in place.

## Deduplication

Events that share the same event_id within a 24-hour window are deduplicated, so retries after a timeout do not create duplicates.
