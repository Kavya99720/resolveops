"""action request execution fields

Adds nullable columns to agent.action_requests (session_id, policy_config_hash,
evidence, details, commerce_result, execution_error) and agent.approvals
(case_summary). All new columns are nullable, so existing rows stay valid. Also relaxes
the reshipment_needs_amount check so a DENIED row (refused by code) may have no amount.

Revision ID: e5b8c1f40a37
Revises: d7a2e4b91c06
Create Date: 2026-11-26 15:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'e5b8c1f40a37'
down_revision: Union[str, Sequence[str], None] = 'd7a2e4b91c06'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), 'postgresql')


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('action_requests', sa.Column('session_id', sa.String(length=64), nullable=True), schema='agent')
    op.add_column('action_requests', sa.Column('policy_config_hash', sa.String(length=64), nullable=True), schema='agent')
    op.add_column('action_requests', sa.Column('evidence', JSON_TYPE, nullable=True), schema='agent')
    op.add_column('action_requests', sa.Column('details', JSON_TYPE, nullable=True), schema='agent')
    op.add_column('action_requests', sa.Column('commerce_result', JSON_TYPE, nullable=True), schema='agent')
    op.add_column('action_requests', sa.Column('execution_error', sa.String(length=200), nullable=True), schema='agent')
    op.add_column('approvals', sa.Column('case_summary', sa.Text(), nullable=True), schema='agent')
    # A DENIED row for a proposal refused by code has no amount, even for a reshipment.
    op.drop_constraint(op.f('ck_action_requests_reshipment_needs_amount'), 'action_requests', schema='agent', type_='check')
    op.create_check_constraint(
        op.f('ck_action_requests_reshipment_needs_amount'),
        'action_requests',
        "action_type <> 'REQUEST_RESHIPMENT' OR amount_paise IS NOT NULL OR status = 'DENIED'",
        schema='agent',
    )


def downgrade() -> None:
    """Downgrade schema (fails if a DENIED reshipment row without an amount exists)."""
    op.drop_constraint(op.f('ck_action_requests_reshipment_needs_amount'), 'action_requests', schema='agent', type_='check')
    op.create_check_constraint(
        op.f('ck_action_requests_reshipment_needs_amount'),
        'action_requests',
        "action_type <> 'REQUEST_RESHIPMENT' OR amount_paise IS NOT NULL",
        schema='agent',
    )
    op.drop_column('approvals', 'case_summary', schema='agent')
    op.drop_column('action_requests', 'execution_error', schema='agent')
    op.drop_column('action_requests', 'commerce_result', schema='agent')
    op.drop_column('action_requests', 'details', schema='agent')
    op.drop_column('action_requests', 'evidence', schema='agent')
    op.drop_column('action_requests', 'policy_config_hash', schema='agent')
    op.drop_column('action_requests', 'session_id', schema='agent')
