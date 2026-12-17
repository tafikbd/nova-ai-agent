---
name: deployment
description: Prepare and verify secure deployments across local, static, and hosted environments.
---

# Deployment

- Separate frontend static hosting from the API service and set the API base URL explicitly.
- Require HTTPS, strong unique authentication and encryption keys, restrictive CORS, and managed secret storage in production.
- Use PostgreSQL through DATABASE_URL for durable hosted workloads; SQLite is for local development.
- Do not run privileged commands or expose internal MCP servers unless the operator explicitly enables that boundary.
- Verify health, database initialization, and provider connection after deployment without printing credentials.
