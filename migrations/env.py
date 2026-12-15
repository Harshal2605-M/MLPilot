
from logging.config import fileConfig

from sqlalchemy import engine_from_config
from sqlalchemy.engine import make_url
from sqlalchemy import pool

from alembic import context

from app.db.base import Base
import app.models
from app.config import settings


# Alembic configuration
config = context.config

# Configure PostgreSQL URL with psycopg v3 driver
database_url = make_url(settings.database_url)

if database_url.drivername == "postgresql":
    database_url = database_url.set(
        drivername="postgresql+psycopg"
    )

config.set_main_option(
    "sqlalchemy.url",
    database_url.render_as_string(hide_password=False).replace("%", "%%")
)


# Configure logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


# Register SQLAlchemy model metadata
target_metadata = Base.metadata


# Ignore database tables that are not part of MLPilot models
def include_object(object, name, type_, reflected, compare_to):
    if type_ == "table" and reflected and compare_to is None:
        return False

    return True


# Run migrations in offline mode
def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )

    with context.begin_transaction():
        context.run_migrations()


# Run migrations in online mode
def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
        )

        with context.begin_transaction():
            context.run_migrations()


# Execute migrations
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
