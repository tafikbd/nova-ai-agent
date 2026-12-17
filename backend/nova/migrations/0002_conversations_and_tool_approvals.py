from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncConnection

from ..db import Base
from .. import models as _models


def _add_missing_columns(connection) -> None:
    inspector = inspect(connection)
    existing = {table: {column["name"] for column in inspector.get_columns(table)} for table in inspector.get_table_names()}
    definitions = {
        "tasks": {"conversation_id": "VARCHAR(36) REFERENCES conversations(id) ON DELETE SET NULL"},
        "mcp_servers": {
            "session_id": "VARCHAR(500)",
            "tools_json": "JSON NOT NULL DEFAULT '[]'",
        },
        "approvals": {"task_id": "VARCHAR(36) REFERENCES tasks(id) ON DELETE SET NULL"},
    }
    for table, columns in definitions.items():
        for name, definition in columns.items():
            if name not in existing.get(table, set()):
                connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


async def upgrade(connection: AsyncConnection) -> None:
    await connection.run_sync(Base.metadata.create_all)
    await connection.run_sync(_add_missing_columns)
