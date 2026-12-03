"""llm ops tables

Adds agent.llm_calls, agent.tool_calls and agent.turns (M7-1). They are measurements:
no append-only trigger and no foreign keys. Existing tables are not touched.

Revision ID: f1c9d3a7b852
Revises: e5b8c1f40a37
Create Date: 2026-12-03 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'f1c9d3a7b852'
down_revision: Union[str, Sequence[str], None] = 'e5b8c1f40a37'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')
TS = sa.DateTime(timezone=True)


def _created_at() -> sa.Column:
    return sa.Column('created_at', TS, server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'llm_calls',
        sa.Column('id', sa.Integer(), nullable=False),
        _created_at(),
        sa.Column('turn_id', sa.String(length=100), nullable=True),
        sa.Column('session_id', sa.String(length=100), nullable=True),
        sa.Column('node', sa.String(length=64), nullable=True),
        sa.Column('provider', sa.String(length=100), nullable=True),
        sa.Column('model', sa.String(length=100), nullable=True),
        sa.Column('route_index', sa.Integer(), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('internal_reason', sa.String(length=64), nullable=True),
        sa.Column('http_status', sa.Integer(), nullable=True),
        sa.Column('provider_code', sa.String(length=64), nullable=True),
        sa.Column('fallback_reason', sa.String(length=32), nullable=True),
        sa.Column('attempts', sa.Integer(), nullable=False),
        sa.Column('latency_ms', sa.Integer(), nullable=False),
        sa.Column('input_tokens', sa.Integer(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('started_at', TS, nullable=False),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_llm_calls')),
        schema='agent',
    )
    op.create_index('ix_llm_calls_session_id', 'llm_calls', ['session_id'], unique=False, schema='agent')
    op.create_index('ix_llm_calls_turn_id', 'llm_calls', ['turn_id'], unique=False, schema='agent')
    op.create_index('ix_llm_calls_started_at', 'llm_calls', ['started_at'], unique=False, schema='agent')

    op.create_table(
        'tool_calls',
        sa.Column('id', sa.Integer(), nullable=False),
        _created_at(),
        sa.Column('turn_id', sa.String(length=100), nullable=True),
        sa.Column('session_id', sa.String(length=100), nullable=True),
        sa.Column('tool_name', sa.String(length=64), nullable=False),
        sa.Column('args', JSON_TYPE, nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('internal_reason', sa.String(length=64), nullable=True),
        sa.Column('latency_ms', sa.Integer(), nullable=False),
        sa.Column('http_call_count', sa.Integer(), nullable=False),
        sa.Column('started_at', TS, nullable=False),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_tool_calls')),
        schema='agent',
    )
    op.create_index('ix_tool_calls_session_id', 'tool_calls', ['session_id'], unique=False, schema='agent')
    op.create_index('ix_tool_calls_turn_id', 'tool_calls', ['turn_id'], unique=False, schema='agent')
    op.create_index('ix_tool_calls_started_at', 'tool_calls', ['started_at'], unique=False, schema='agent')

    op.create_table(
        'turns',
        sa.Column('id', sa.Integer(), nullable=False),
        _created_at(),
        sa.Column('turn_id', sa.String(length=100), nullable=True),
        sa.Column('session_id', sa.String(length=100), nullable=True),
        sa.Column('ended_reason', sa.String(length=64), nullable=True),
        sa.Column('llm_calls', sa.Integer(), nullable=False),
        sa.Column('tool_steps', sa.Integer(), nullable=False),
        sa.Column('tool_calls', sa.Integer(), nullable=False),
        sa.Column('latency_ms', sa.Integer(), nullable=False),
        sa.Column('started_at', TS, nullable=False),
        sa.Column('promise_replaced', sa.Boolean(), nullable=False),
        sa.Column('decision_made', sa.Boolean(), nullable=False),
        sa.Column('provider_attempts', sa.Integer(), nullable=False),
        sa.Column('fallbacks', sa.Integer(), nullable=False),
        sa.Column('final_provider', sa.String(length=100), nullable=True),
        sa.Column('final_model', sa.String(length=100), nullable=True),
        sa.Column('gateway_decision', sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_turns')),
        schema='agent',
    )
    op.create_index('ix_turns_session_id', 'turns', ['session_id'], unique=False, schema='agent')
    op.create_index('ix_turns_turn_id', 'turns', ['turn_id'], unique=False, schema='agent')
    op.create_index('ix_turns_started_at', 'turns', ['started_at'], unique=False, schema='agent')


def downgrade() -> None:
    """Downgrade schema (drops the three measurement tables and their rows)."""
    op.drop_index('ix_turns_started_at', table_name='turns', schema='agent')
    op.drop_index('ix_turns_turn_id', table_name='turns', schema='agent')
    op.drop_index('ix_turns_session_id', table_name='turns', schema='agent')
    op.drop_table('turns', schema='agent')
    op.drop_index('ix_tool_calls_started_at', table_name='tool_calls', schema='agent')
    op.drop_index('ix_tool_calls_turn_id', table_name='tool_calls', schema='agent')
    op.drop_index('ix_tool_calls_session_id', table_name='tool_calls', schema='agent')
    op.drop_table('tool_calls', schema='agent')
    op.drop_index('ix_llm_calls_started_at', table_name='llm_calls', schema='agent')
    op.drop_index('ix_llm_calls_turn_id', table_name='llm_calls', schema='agent')
    op.drop_index('ix_llm_calls_session_id', table_name='llm_calls', schema='agent')
    op.drop_table('llm_calls', schema='agent')
