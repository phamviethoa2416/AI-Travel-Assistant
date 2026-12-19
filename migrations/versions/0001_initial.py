from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")

    op.create_table('model_registry',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('target_name', sa.String(length=80), nullable=False),
                    sa.Column('model_id', sa.String(length=200), nullable=False),
                    sa.Column('endpoint', sa.String(length=300), nullable=True),
                    sa.Column('capabilities', postgresql.JSONB(astext_type=sa.Text()),
                              server_default=sa.text("'[]'::jsonb"), nullable=False),
                    sa.Column('pricing', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
                    sa.Column('enabled', sa.Boolean(), server_default=sa.text('true'), nullable=False),
                    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_model_registry')),
                    sa.UniqueConstraint('target_name', name=op.f('uq_model_registry_target_name'))
                    )
    op.create_table('provider_profiles',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('category', sa.String(length=40), nullable=False),
                    sa.Column('name', sa.String(length=80), nullable=False),
                    sa.Column('status', sa.String(length=20), nullable=False),
                    sa.Column('individual_signup', sa.Text(), nullable=True),
                    sa.Column('coverage_notes', sa.Text(), nullable=True),
                    sa.Column('quota_notes', sa.Text(), nullable=True),
                    sa.Column('pricing_notes', sa.Text(), nullable=True),
                    sa.Column('caching_terms', sa.Text(), nullable=True),
                    sa.Column('attribution', sa.Text(), nullable=True),
                    sa.Column('booking_support', sa.Text(), nullable=True),
                    sa.Column('sources', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"),
                              nullable=False),
                    sa.Column('checked_at', sa.Date(), nullable=True),
                    sa.Column('verified_by_account', sa.Boolean(), server_default=sa.text('false'), nullable=False),
                    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_provider_profiles')),
                    sa.UniqueConstraint('category', 'name', name='uq_provider_profiles_category_name')
                    )
    op.create_table('roles',
                    sa.Column('id', sa.SmallInteger(), nullable=False),
                    sa.Column('name', sa.String(length=32), nullable=False),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_roles')),
                    sa.UniqueConstraint('name', name=op.f('uq_roles_name'))
                    )
    op.create_table('provider_quota_usage',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('provider_profile_id', sa.Uuid(), nullable=False),
                    sa.Column('period_start', sa.Date(), nullable=False),
                    sa.Column('unit', sa.String(length=40), nullable=False),
                    sa.Column('used', sa.Numeric(precision=18, scale=4), server_default=sa.text('0'), nullable=False),
                    sa.Column('limit_value', sa.Numeric(precision=18, scale=4), nullable=True),
                    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.CheckConstraint('used >= 0', name=op.f('ck_provider_quota_usage_used_non_negative')),
                    sa.ForeignKeyConstraint(['provider_profile_id'], ['provider_profiles.id'],
                                            name=op.f('fk_provider_quota_usage_provider_profile_id_provider_profiles'),
                                            ondelete='CASCADE'),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_provider_quota_usage')),
                    sa.UniqueConstraint('provider_profile_id', 'period_start', 'unit',
                                        name='uq_provider_quota_usage_period_unit')
                    )
    op.create_table('users',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('email', sa.String(length=255), nullable=False),
                    sa.Column('display_name', sa.String(length=128), nullable=False),
                    sa.Column('password_hash', sa.Text(), nullable=False),
                    sa.Column('role_id', sa.SmallInteger(), nullable=False),
                    sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
                    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('version', sa.Integer(), server_default=sa.text('1'), nullable=False),
                    sa.CheckConstraint('email = lower(email)', name=op.f('ck_users_email_lowercase')),
                    sa.ForeignKeyConstraint(['role_id'], ['roles.id'], name=op.f('fk_users_role_id_roles')),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_users')),
                    sa.UniqueConstraint('email', name=op.f('uq_users_email'))
                    )
    op.create_table('conversations',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('owner_id', sa.Uuid(), nullable=False),
                    sa.Column('title', sa.String(length=200), nullable=False),
                    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('version', sa.Integer(), server_default=sa.text('1'), nullable=False),
                    sa.ForeignKeyConstraint(['owner_id'], ['users.id'], name=op.f('fk_conversations_owner_id_users'),
                                            ondelete='CASCADE'),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_conversations'))
                    )
    op.create_index('ix_conversations_owner_id_updated_at', 'conversations', ['owner_id', 'updated_at'], unique=False)
    op.create_table('cost_ledger',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('occurred_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('type', sa.String(length=20), nullable=False),
                    sa.Column('target', sa.String(length=80), nullable=False),
                    sa.Column('model', sa.String(length=200), nullable=True),
                    sa.Column('user_id', sa.Uuid(), nullable=True),
                    sa.Column('run_id', sa.Uuid(), nullable=True),
                    sa.Column('task_type', sa.String(length=40), nullable=True),
                    sa.Column('input_tokens', sa.Integer(), server_default=sa.text('0'), nullable=False),
                    sa.Column('output_tokens', sa.Integer(), server_default=sa.text('0'), nullable=False),
                    sa.Column('quantity', sa.Numeric(precision=18, scale=6), server_default=sa.text('0'),
                              nullable=False),
                    sa.Column('amount', sa.Numeric(precision=14, scale=6), nullable=False),
                    sa.Column('currency', sa.String(length=3), nullable=False),
                    sa.Column('note', sa.Text(), nullable=True),
                    sa.CheckConstraint('amount >= 0', name=op.f('ck_cost_ledger_amount_non_negative')),
                    sa.CheckConstraint('input_tokens >= 0 AND output_tokens >= 0',
                                       name=op.f('ck_cost_ledger_tokens_non_negative')),
                    sa.CheckConstraint('quantity >= 0', name=op.f('ck_cost_ledger_quantity_non_negative')),
                    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_cost_ledger_user_id_users'),
                                            ondelete='SET NULL'),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_cost_ledger'))
                    )
    op.create_index('ix_cost_ledger_currency_occurred_at', 'cost_ledger', ['currency', 'occurred_at'], unique=False)
    op.create_index('ix_cost_ledger_occurred_at', 'cost_ledger', ['occurred_at'], unique=False)
    op.create_index(op.f('ix_cost_ledger_run_id'), 'cost_ledger', ['run_id'], unique=False)
    op.create_index(op.f('ix_cost_ledger_user_id'), 'cost_ledger', ['user_id'], unique=False)
    op.create_table('user_sessions',
                    sa.Column('id', sa.Uuid(), nullable=False),
                    sa.Column('user_id', sa.Uuid(), nullable=False),
                    sa.Column('token_hash', sa.String(length=64), nullable=False),
                    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
                    sa.Column('last_seen_at', sa.DateTime(timezone=True), server_default=sa.text('now()'),
                              nullable=False),
                    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
                    sa.Column('user_agent', sa.String(length=300), nullable=True),
                    sa.Column('ip_address', sa.String(length=64), nullable=True),
                    sa.ForeignKeyConstraint(['user_id'], ['users.id'], name=op.f('fk_user_sessions_user_id_users'),
                                            ondelete='CASCADE'),
                    sa.PrimaryKeyConstraint('id', name=op.f('pk_user_sessions')),
                    sa.UniqueConstraint('token_hash', name=op.f('uq_user_sessions_token_hash'))
                    )
    op.create_index(op.f('ix_user_sessions_expires_at'), 'user_sessions', ['expires_at'], unique=False)
    op.create_index(op.f('ix_user_sessions_user_id'), 'user_sessions', ['user_id'], unique=False)
    op.execute("INSERT INTO roles (id, name) VALUES (1, 'admin'), (2, 'member')")


def downgrade() -> None:
    op.drop_index(op.f('ix_user_sessions_user_id'), table_name='user_sessions')
    op.drop_index(op.f('ix_user_sessions_expires_at'), table_name='user_sessions')
    op.drop_table('user_sessions')
    op.drop_index(op.f('ix_cost_ledger_user_id'), table_name='cost_ledger')
    op.drop_index(op.f('ix_cost_ledger_run_id'), table_name='cost_ledger')
    op.drop_index('ix_cost_ledger_occurred_at', table_name='cost_ledger')
    op.drop_index('ix_cost_ledger_currency_occurred_at', table_name='cost_ledger')
    op.drop_table('cost_ledger')
    op.drop_index('ix_conversations_owner_id_updated_at', table_name='conversations')
    op.drop_table('conversations')
    op.drop_table('users')
    op.drop_table('provider_quota_usage')
    op.drop_table('roles')
    op.drop_table('provider_profiles')
    op.drop_table('model_registry')
