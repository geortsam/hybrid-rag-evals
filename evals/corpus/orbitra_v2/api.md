# REST API (v3)

## Authentication

All API requests must include a workspace API token in the Authorization header using the Bearer scheme. Tokens are created by Admins in Settings > API tokens and expire after 180 days unless a shorter lifetime is chosen.

## Rate limits

The API allows 1,200 requests per minute per token on Pro and 3,000 requests per minute per token on Enterprise. The Starter plan is limited to 60 requests per minute. When the limit is exceeded the API responds with HTTP 429 and a Retry-After header.

## Pagination

List endpoints use cursor-based pagination. Each response includes a next_cursor field; pass it as the cursor query parameter to fetch the next page. The maximum page size is 500 items.

## Idempotency

POST requests accept an Idempotency-Key header. Orbitra remembers each key for 24 hours and returns the original response when the same key is sent again with the same body.

## Versioning

The current API version is v3. Breaking changes are only introduced in a new major version, and each major version is supported for at least 18 months after its successor is released.
