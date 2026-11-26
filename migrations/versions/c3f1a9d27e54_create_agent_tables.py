"""create agent tables

Adds action_requests, approvals and audit_log to the "agent" schema, the partial
unique index on active idempotency keys, and the trigger that makes audit_log
append-only.

Revision ID: c3f1a9d27e54
Revises: b8a5bc1648f8
Create Date: 2026-11-26 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'c3f1a9d27e54'
down_revision: Union[str, Sequence[str], None] = 'b8a5bc1648f8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

ACTIVE_WHERE = "status IN ('PENDING_APPROVAL','APPROVED','EXECUTING','EXECUTED')"

BLOCK_FUNCTION = """
CREATE FUNCTION agent.audit_log_block_change() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'agent.audit_log is append-only (% is not allowed)', TG_OP;
END;
$$
"""

ROW_TRIGGER = """
CREATE TRIGGER audit_log_no_update_delete
BEFORE UPDATE OR DELETE ON agent.audit_log
FOR EACH ROW EXECUTE FUNCTION agent.audit_log_block_change()
"""

TRUNCATE_TRIGGER = """
CREATE TRIGGER audit_log_no_truncate
BEFORE TRUNCATE ON agent.audit_log
FOR EACH STATEMENT EXECUTE FUNCTION agent.audit_log_block_change()
"""


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('action_requests',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('customer_id', sa.Integer(), nullable=False),
    sa.Column('conversation_id', sa.String(length=64), nullable=True),
    sa.Column('turn_id', sa.String(length=64), nullable=True),
    sa.Column('action_type', sa.Enum('REQUEST_REFUND', 'RETRY_FAILED_REFUND', 'REQUEST_RESHIPMENT', 'CREATE_COURIER_TICKET', 'ESCALATE_TO_HUMAN', name='action_type', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('order_id', sa.String(length=20), nullable=True),
    sa.Column('amount_paise', sa.BigInteger(), nullable=True),
    sa.Column('reason', sa.String(length=40), nullable=True),
    sa.Column('refund_id', sa.String(length=40), nullable=True),
    sa.Column('gateway_decision', sa.Enum('EXECUTE', 'NEEDS_APPROVAL', 'DENY', name='gateway_decision', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('reason_codes', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=False),
    sa.Column('status', sa.Enum('PROPOSED', 'DENIED', 'PENDING_APPROVAL', 'APPROVED', 'REJECTED', 'EXECUTING', 'EXECUTED', 'FAILED', name='action_status', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('idempotency_key', sa.String(length=64), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.CheckConstraint('amount_paise IS NULL OR amount_paise > 0', name=op.f('ck_action_requests_amount_positive')),
    sa.CheckConstraint("action_type <> 'REQUEST_RESHIPMENT' OR amount_paise IS NOT NULL", name=op.f('ck_action_requests_reshipment_needs_amount')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_action_requests')),
    schema='agent'
    )
    op.create_index('uq_action_requests_active_idempotency_key', 'action_requests', ['idempotency_key'], unique=True, schema='agent', postgresql_where=sa.text(ACTIVE_WHERE))
    op.create_index('ix_action_requests_customer_id_created_at', 'action_requests', ['customer_id', 'created_at'], unique=False, schema='agent')

    op.create_table('approvals',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('action_request_id', sa.Integer(), nullable=False),
    sa.Column('status', sa.Enum('PENDING', 'APPROVED', 'REJECTED', name='approval_status', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('requested_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('decided_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('decided_by', sa.String(length=60), nullable=True),
    sa.Column('note', sa.Text(), nullable=True),
    sa.CheckConstraint("(status = 'PENDING' AND decided_at IS NULL AND decided_by IS NULL) OR (status <> 'PENDING' AND decided_at IS NOT NULL AND decided_by IS NOT NULL)", name=op.f('ck_approvals_decision_consistent')),
    sa.ForeignKeyConstraint(['action_request_id'], ['agent.action_requests.id'], name=op.f('fk_approvals_action_request_id_action_requests')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_approvals')),
    sa.UniqueConstraint('action_request_id', name=op.f('uq_approvals_action_request_id')),
    schema='agent'
    )
    op.create_index('ix_approvals_status', 'approvals', ['status'], unique=False, schema='agent')

    op.create_table('audit_log',
    sa.Column('id', sa.Integer(), nullable=False),
    sa.Column('actor', sa.Enum('agent', 'gateway', 'executor', 'ops', 'system', name='audit_actor', native_enum=False, create_constraint=True, length=32), nullable=False),
    sa.Column('event', sa.String(length=60), nullable=False),
    sa.Column('entity', sa.String(length=80), nullable=False),
    sa.Column('payload', sa.JSON().with_variant(postgresql.JSONB(), 'postgresql'), nullable=False),
    sa.Column('ts', sa.DateTime(timezone=True), nullable=False),
    sa.Column('action_request_id', sa.Integer(), nullable=True),
    sa.Column('session_id', sa.String(length=64), nullable=True),
    sa.Column('turn_id', sa.String(length=64), nullable=True),
    sa.Column('customer_id', sa.Integer(), nullable=True),
    sa.ForeignKeyConstraint(['action_request_id'], ['agent.action_requests.id'], name=op.f('fk_audit_log_action_request_id_action_requests'), ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_audit_log')),
    schema='agent'
    )
    op.create_index('ix_audit_log_entity', 'audit_log', ['entity'], unique=False, schema='agent')
    op.create_index('ix_audit_log_session_id', 'audit_log', ['session_id'], unique=False, schema='agent')
    op.create_index('ix_audit_log_action_request_id', 'audit_log', ['action_request_id'], unique=False, schema='agent')

    # Append-only: the database itself refuses to change or delete audit rows.
    op.execute(BLOCK_FUNCTION)
    op.execute(ROW_TRIGGER)
    op.execute(TRUNCATE_TRIGGER)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TRIGGER audit_log_no_truncate ON agent.audit_log")
    op.execute("DROP TRIGGER audit_log_no_update_delete ON agent.audit_log")
    op.execute("DROP FUNCTION agent.audit_log_block_change()")
    op.drop_index('ix_audit_log_action_request_id', table_name='audit_log', schema='agent')
    op.drop_index('ix_audit_log_session_id', table_name='audit_log', schema='agent')
    op.drop_index('ix_audit_log_entity', table_name='audit_log', schema='agent')
    op.drop_table('audit_log', schema='agent')
    op.drop_index('ix_approvals_status', table_name='approvals', schema='agent')
    op.drop_table('approvals', schema='agent')
    op.drop_index('ix_action_requests_customer_id_created_at', table_name='action_requests', schema='agent')
    op.drop_index('uq_action_requests_active_idempotency_key', table_name='action_requests', schema='agent', postgresql_where=sa.text(ACTIVE_WHERE))
    op.drop_table('action_requests', schema='agent')
