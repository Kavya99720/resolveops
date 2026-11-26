import os
import sys
from logging.config import fileConfig
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import engine_from_config
from sqlalchemy import pool

from alembic import context

# Put the project root on sys.path so "services.commerce.app" can be imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv()

from services.agent.db import models as agent_models  # noqa: E402,F401  (registers tables)
from services.agent.db.base import Base as AgentBase  # noqa: E402
from services.commerce.app import models  # noqa: E402,F401  (registers tables)
from services.commerce.app.db import Base  # noqa: E402

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Take the database URL from the environment. Never print it.
_url = os.getenv("DATABASE_URL")
if not _url:
    raise RuntimeError("DATABASE_URL is not set (see .env.example).")
# "%" must be doubled because Alembic's config reader treats it specially.
config.set_main_option("sqlalchemy.url", _url.replace("%", "%%"))

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Our tables, so 'autogenerate' can compare them with the database.
target_metadata = [Base.metadata, AgentBase.metadata]


def include_name(name, type_, parent_names) -> bool:
    """Only manage the "commerce" and "agent" schemas; ignore everything else (eval)."""
    if type_ == "schema":
        return name in ("commerce", "agent")
    return True


# Options shared by offline and online runs.
context_options = {
    "target_metadata": target_metadata,
    "include_schemas": True,
    "include_name": include_name,
    "version_table_schema": "commerce",
}

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **context_options,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, **context_options)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
