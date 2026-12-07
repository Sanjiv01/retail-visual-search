#!/usr/bin/env bash
# Container entrypoint: start a private Postgres + pgvector next to the app, then launch it.
# Postgres listens on localhost only and lives for the life of the container; the app
# loads the gallery vectors into it and builds the HNSW indexes on startup.
set -euo pipefail

# The base image points PGDATA at a root-owned volume; use one this user can write.
export PGDATA="$HOME/pgdata"
if [ ! -s "$PGDATA/PG_VERSION" ]; then
  initdb -D "$PGDATA" -U postgres --auth=trust >/dev/null
fi
pg_ctl -D "$PGDATA" -w -l /tmp/postgres.log \
  -o "-c listen_addresses=127.0.0.1 -c unix_socket_directories=/tmp -c shared_buffers=256MB -c maintenance_work_mem=512MB" start
createdb -h 127.0.0.1 -U postgres rvs 2>/dev/null || true

export PGVECTOR_DSN="postgresql://postgres@127.0.0.1:5432/rvs"
export GRADIO_SERVER_NAME=0.0.0.0
exec python app.py
