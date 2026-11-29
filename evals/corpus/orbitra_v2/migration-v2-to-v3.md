# Migrating from API v2 to v3

## Timeline

The v2 API stops accepting requests on 2026-12-31. Plan the migration before then; requests to v2 endpoints after that date return HTTP 410.

## Authentication changes

Replace the api_key query parameter with a workspace API token in the Authorization header. Unlike v2 keys, v3 tokens expire, so schedule token rotation.

## Pagination changes

Replace offset pagination with cursor pagination: read next_cursor from each response and stop when it is null.

## Event identifiers

In v3, every event should carry an event_id. Events without one cannot be deduplicated, so retries may create duplicates.

## Error handling

v3 returns errors as JSON with an ORB error code in the error.code field. Map the old plain-text messages to the codes listed on the error codes page.
