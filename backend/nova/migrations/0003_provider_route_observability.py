from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncConnection


def _add_missing_columns(connection) -> None:
    columns = {column["name"] for column in inspect(connection).get_columns("tasks")}
    definitions = {
        "requested_provider_id": "VARCHAR(36)",
        "requested_model_id": "VARCHAR(160)",
        "model_id": "VARCHAR(160)",
    }
    for name, definition in definitions.items():
        if name not in columns:
            connection.exec_driver_sql(f"ALTER TABLE tasks ADD COLUMN {name} {definition}")


async def upgrade(connection: AsyncConnection) -> None:
    await connection.run_sync(_add_missing_columns)
