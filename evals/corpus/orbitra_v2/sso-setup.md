# Setting up single sign-on

## Availability

SAML single sign-on is available on the Enterprise plan. It has been tested with Okta, Microsoft Entra ID and Google Workspace, and any identity provider that supports SAML 2.0 should work.

## Configuration

In Settings > Security, an Admin enters the identity provider's metadata URL or uploads its metadata file. The assertion consumer service URL to register with the identity provider is https://auth.orbitra.io/saml/{workspace_id}/acs.

## Just-in-time provisioning

When just-in-time provisioning is enabled, people who sign in through the identity provider for the first time are added to the workspace with the Viewer role. Admins can change the default role for new members to Analyst.

## Enforcement

When SSO enforcement is enabled, password logins are disabled for all members except the workspace Owner, who keeps password access as a break-glass account.

## SCIM provisioning

Enterprise workspaces can create and remove members automatically through SCIM 2.0. A member deprovisioned through SCIM loses access within 5 minutes.

## Certificate rotation

Upload the identity provider's new signing certificate before the old one expires. Orbitra accepts both certificates for up to 14 days so that rotation does not lock members out.
