from importlib import import_module
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection


async def run_migrations(connection: AsyncConnection) -> None:
    await connection.execute(
        text("CREATE TABLE IF NOT EXISTS nova_schema_migrations (revision VARCHAR(80) PRIMARY KEY, applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    )
    existing = set((await connection.execute(text("SELECT revision FROM nova_schema_migrations"))).scalars())
    revisions = sorted(path.stem for path in Path(__file__).parent.glob("[0-9]*.py"))
    for revision in revisions:
        if revision in existing:
            continue
        migration = import_module(f"{__name__}.{revision}")
        await migration.upgrade(connection)
        await connection.execute(
            text("INSERT INTO nova_schema_migrations (revision) VALUES (:revision)"),
            {"revision": revision},
        )
