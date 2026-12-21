"""operator accounts

Adds agent.operators and agent.operator_sessions (per-person ops login, replacing the
shared OPS_API_KEY). The audit_log table and its append-only trigger are not touched.

Revision ID: g2d4e6f8a1b3
Revises: f1c9d3a7b852
Create Date: 2026-12-20 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = 'g2d4e6f8a1b3'
down_revision: Union[str, Sequence[str], None] = 'f1c9d3a7b852'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'operators',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('username', sa.String(length=60), nullable=False),
        sa.Column('password_hash', sa.String(length=255), nullable=False),
        sa.Column('role', sa.Enum('viewer', 'approver', name='operator_role', native_enum=False, create_constraint=True, length=32), nullable=False),
        sa.Column('is_active', sa.Boolean(), nullable=False),
        sa.Column('failed_attempts', sa.Integer(), nullable=False),
        sa.Column('locked_until', TS, nullable=True),
        sa.Column('created_at', TS, nullable=False),
        sa.Column('last_login_at', TS, nullable=True),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_operators')),
        sa.UniqueConstraint('username', name=op.f('uq_operators_username')),
        schema='agent',
    )
    op.create_table(
        'operator_sessions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('token_hash', sa.String(length=64), nullable=False),
        sa.Column('operator_id', sa.Integer(), nullable=False),
        sa.Column('created_at', TS, nullable=False),
        sa.Column('expires_at', TS, nullable=False),
        sa.Column('revoked_at', TS, nullable=True),
        sa.ForeignKeyConstraint(['operator_id'], ['agent.operators.id'], name=op.f('fk_operator_sessions_operator_id_operators'), ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_operator_sessions')),
        sa.UniqueConstraint('token_hash', name=op.f('uq_operator_sessions_token_hash')),
        schema='agent',
    )
    op.create_index('ix_operator_sessions_operator_id', 'operator_sessions', ['operator_id'], unique=False, schema='agent')


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('ix_operator_sessions_operator_id', table_name='operator_sessions', schema='agent')
    op.drop_table('operator_sessions', schema='agent')
    op.drop_table('operators', schema='agent')
