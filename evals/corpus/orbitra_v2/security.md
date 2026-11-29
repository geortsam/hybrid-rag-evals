# Security

## Encryption

All customer data is encrypted at rest using AES-256 and in transit using TLS 1.2 or higher. Encryption keys are managed in a dedicated key management service and rotated every 90 days.

## Two-factor authentication

Every member can enable two-factor authentication with a TOTP authenticator app. On Pro and Enterprise, Admins can require two-factor authentication for everyone in the workspace.

## Sessions

Web sessions expire after 12 hours of inactivity. Enterprise Admins can set a different idle timeout between 15 minutes and 30 days.

## Audit logs

Audit logs record sign-ins, permission changes and API token events. Audit logs are retained for 400 days on Enterprise and 90 days on Pro, and Enterprise customers can export them as JSON lines.

## Vulnerability disclosure

Security issues can be reported to the security team through the responsible disclosure form. Orbitra aims to acknowledge reports within 2 business days and does not run a paid bug bounty programme.
