# Security and hardware access

The examples and automated tests run offline after installation. The hardware preview prepares a graph locally. Live execution requires an explicitly enabled executor and an independently provisioned [transport](docs/hardware.md).

Keep credentials outside the checkout. Never attach environment dumps, raw requests, job receipts, serialized device messages, raw shots or private endpoints to issues, pull requests or test fixtures. Use synthetic inputs and dummy credentials.

## Report a vulnerability

Use **Security → Report a vulnerability** on GitHub when private reporting is available. Otherwise, ask a maintainer for a private contact channel without describing the vulnerability in public. Include the affected version, impact and a minimal reproduction with synthetic data.

If a credential was exposed, revoke or rotate it at the provider and notify the maintainer privately. Removing a file in a later commit leaves earlier copies in Git history.
