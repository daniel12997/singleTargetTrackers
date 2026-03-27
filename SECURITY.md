# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly:

1. **Do not** open a public GitHub issue
2. Email the maintainers or use [GitHub's private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
3. Include a description of the vulnerability and steps to reproduce

We will acknowledge receipt within 72 hours and provide a timeline for a fix.

## Scope

This is a numerical computing library with no network, file I/O, or user authentication. Security concerns are most likely to involve:
- Numerical issues that could cause incorrect tracking results in safety-critical applications
- Denial of service via crafted inputs causing excessive computation or memory use
- Build system or dependency chain issues
