# Legacy API (v2) reference

## Status

This page documents the legacy v2 API. It was deprecated in release v3.2 and will be shut down on 2026-12-31. New integrations must use the v3 API.

## Authentication in v2

In v2, the API key is passed as the api_key query parameter. Keys are created by the workspace Owner and never expire.

## Limits in v2

The v2 API allows 300 requests per minute per key on every plan. List endpoints use offset pagination with a maximum of 100 items per page.

## Errors in v2

Errors are returned as a plain-text message with an HTTP status code. The v2 API does not return ORB error codes.
