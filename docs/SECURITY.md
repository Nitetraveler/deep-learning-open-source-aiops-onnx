# Security and Operational Controls

Author: Tariq Hussain

- Non-root inference user UID 10001.
- Read-only container root filesystem.
- CPU and memory resource limits.
- Loopback-only published service ports.
- PyTorch-free inference images.
- Input validation and health checks.
- Registry artifact checksum verification.
- Dependency locks and licence inventory.
- Isolated fault injection.

Production deployments require additional authentication,
TLS, authorisation, network controls and security scanning.

The licence inventory is not a legal compliance certification.
