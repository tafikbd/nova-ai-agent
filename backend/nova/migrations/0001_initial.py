from sqlalchemy.ext.asyncio import AsyncConnection

from ..db import Base
from .. import models as _models


async def upgrade(connection: AsyncConnection) -> None:
    await connection.run_sync(Base.metadata.create_all)
