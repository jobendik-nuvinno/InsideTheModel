# Decisions

Use pinned official BF16 snapshots of both models with one MLX worker process at a time. Avoid precision and conversion differences. Use FastAPI, SQLite WAL and native browser modules. Ship all interface assets locally. Generated Python can only run inside an explicitly available, resource-limited container.
