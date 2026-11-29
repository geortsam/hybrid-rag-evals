# Error codes

## Authentication errors

ORB-4011 means the API token is missing or malformed. ORB-4012 means the API token has expired; create a new token in Settings > API tokens. ORB-4031 means the token is valid but lacks the permission required for this endpoint.

## Throttling errors

ORB-4290 means the per-token rate limit was exceeded. Wait for the number of seconds given in the Retry-After header before retrying.

## Ingestion errors

ORB-4130 means the request body exceeded the 10 MB batch size limit; split the batch into smaller requests. ORB-5031 means the ingestion queue is temporarily full; retry with exponential backoff starting at 2 seconds.

## Server errors

ORB-5000 is an unexpected internal error. If it persists for more than 5 minutes, check the status page and contact support with the request ID.
