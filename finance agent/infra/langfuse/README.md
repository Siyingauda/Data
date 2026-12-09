# Local Langfuse

`docker-compose.yml` is the official Langfuse self-hosting compose file, unmodified. Secrets and the initial project API keys live in `infra/langfuse/.env`, which is generated and git-ignored.

```bash
make langfuse-up     # start (first run pulls several GB of images)
make langfuse-down   # stop (data is kept in docker volumes)
```

UI: http://localhost:3000. Sign up locally the first time; the account exists only in your local Postgres. Then open the project "finance-agent".
