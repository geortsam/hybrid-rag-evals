# Webhooks

## Events

Webhooks notify an HTTPS endpoint about alert.triggered, export.completed and member.invited events. Admins configure endpoints in Settings > Webhooks.

## Signatures

Every delivery includes an X-Orbitra-Signature header containing an HMAC-SHA256 signature of the timestamp and the request body, computed with the endpoint's signing secret. Reject deliveries whose timestamp is more than 5 minutes old to prevent replay attacks.

## Delivery and retries

An endpoint must respond with a 2xx status within 10 seconds. Failed deliveries are retried up to 8 times over 24 hours with exponential backoff.

## Disabled endpoints

If all retries of a delivery fail, the endpoint is disabled and the workspace Admins are notified by email. Re-enable it in Settings > Webhooks once it is fixed.
