"""idempotency keys for reshipments and courier tickets

Adds a nullable UNIQUE idempotency_key to commerce.reshipments and
commerce.courier_tickets (many NULLs are allowed by Postgres, so old rows are fine).

Revision ID: d7a2e4b91c06
Revises: c3f1a9d27e54
Create Date: 2026-11-26 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'd7a2e4b91c06'
down_revision: Union[str, Sequence[str], None] = 'c3f1a9d27e54'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('reshipments', sa.Column('idempotency_key', sa.String(length=128), nullable=True), schema='commerce')
    op.create_unique_constraint(op.f('uq_reshipments_idempotency_key'), 'reshipments', ['idempotency_key'], schema='commerce')
    op.add_column('courier_tickets', sa.Column('idempotency_key', sa.String(length=128), nullable=True), schema='commerce')
    op.create_unique_constraint(op.f('uq_courier_tickets_idempotency_key'), 'courier_tickets', ['idempotency_key'], schema='commerce')


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(op.f('uq_courier_tickets_idempotency_key'), 'courier_tickets', schema='commerce', type_='unique')
    op.drop_column('courier_tickets', 'idempotency_key', schema='commerce')
    op.drop_constraint(op.f('uq_reshipments_idempotency_key'), 'reshipments', schema='commerce', type_='unique')
    op.drop_column('reshipments', 'idempotency_key', schema='commerce')
