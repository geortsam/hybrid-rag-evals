# Security and Compliance

## Encryption

All customer data is encrypted at rest using AES-256 and in transit using TLS 1.2 or higher. Encryption keys are managed in a dedicated key management service and rotated every 90 days.

## Single sign-on

Enterprise workspaces can enforce single sign-on through SAML 2.0 identity providers. When SSO enforcement is enabled, password logins are disabled for all members except the workspace Owner. User provisioning and deprovisioning are supported through SCIM 2.0.

## Data residency

Workspaces can be hosted in one of two regions: eu-central (Frankfurt) or us-east (Virginia). The region is chosen when the workspace is created and cannot be changed afterwards.

## Audit logs

Audit logs record sign-ins, permission changes and API token events. Audit logs are retained for 400 days on Enterprise and 90 days on Pro.

## Vulnerability disclosure

Security issues can be reported to the security team through the responsible disclosure form. Orbitra aims to acknowledge reports within 2 business days.
