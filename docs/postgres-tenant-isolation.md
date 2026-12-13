# Tenant isolation on Postgres-direct installs (opt-in)

One Ogham database, several tenants, each unable to see the others' memories.
This is optional. A default install never runs any of it and behaves exactly as
before.

## How it works

Each tenant gets its own database LOGIN role and runs its own `ogham serve`
with that role in `DATABASE_URL`:

```text
tenant A:  ogham serve   DATABASE_URL=postgresql://tenant_a:...@db-host/ogham
tenant B:  ogham serve   DATABASE_URL=postgresql://tenant_b:...@db-host/ogham
```

Postgres row-level security does the isolation. The opt-in template,
`sql/schema_postgres_rls.sql`, adds a `tenant_id` column to every table that
holds tenant data, and each of those rows is visible only to the role mapped
to its tenant. One table stays shared: the entity-edge predicate vocabulary
(see below). The tenant comes from the role you logged in as (`session_user`), looked
up in an admin-only table, `ogham_tenant_roles`. Nothing a client sends can
change it.

`ogham serve` has no authentication of its own, so do not put several tenants
behind one shared `ogham serve` process: whoever can reach it acts as the role
in its `DATABASE_URL`. One process per tenant is the model.

## Setup

1. Install the normal schema first (`sql/schema_postgres.sql`, see the
   [README](../README.md)). An existing install must be upgraded through
   migration 051 first (`sql/upgrade.sh`); the template checks for it and stops
   with a message if it is missing.

2. As the admin (the role that owns the tables, or a superuser), apply the
   template. `default_tenant` is a tenant id (any UUID you choose) and is
   required: existing rows that have no tenant yet are assigned to it.

   ```bash
   psql "$ADMIN_DATABASE_URL" -v ON_ERROR_STOP=1 \
        -v default_tenant=11111111-1111-1111-1111-111111111111 \
        -f sql/schema_postgres_rls.sql
   ```

3. Add a role per tenant. The arguments are the role name, its password and
   the tenant id:

   ```sql
   SELECT ogham_add_tenant('tenant_a', 'a-strong-password', '11111111-1111-1111-1111-111111111111');
   SELECT ogham_add_tenant('tenant_b', 'another-password',  '22222222-2222-2222-2222-222222222222');
   ```

   Give one role the `default_tenant` id from step 2 (here `tenant_a`), or the
   rows that existed before the template stay unreachable. The password is a function argument, so it can end up in
   the server log if `log_statement` is on. To avoid that, pass `NULL` and set
   the password afterwards with psql's `\password tenant_a`.

   On Neon, `CREATE ROLE` goes through Neon's control plane, which rejects a
   short or simple password with `insecure password`. Use a long password, or
   pass `NULL` and set a strong one with `\password`. The template itself
   applies cleanly as `neondb_owner`
   ([tested in #98](https://github.com/ogham-mcp/ogham-mcp/issues/98)).

4. Start one `ogham serve` per tenant with that tenant's credentials. Each one
   sets `EMBEDDING_DIM` and the other settings as usual.

## What to expect

- Profiles still work inside a tenant. Two tenants can both use the profile
  `default` without seeing each other.
- The same entity, alias, wiki topic or profile name in two tenants is two
  separate rows.
- The entity-edge predicate vocabulary is shared. Tenants can read it; only the
  admin can change it.
- `ogham_add_tenant` puts every tenant role in the `ogham_tenant` group role,
  which holds the table and function grants. A role in that group without a
  mapping sees nothing and cannot write. That is deliberate: an unmapped role
  fails closed.
- At startup each tenant's `ogham serve` logs `Auto-migration skipped`. It tries
  to add columns from older versions, and a tenant role does not own the tables.
  This is harmless; apply upgrades as the admin.
- Search for a small tenant in a large shared table came back complete in
  our tests. Usually Postgres reaches its rows through the template's `tenant_id` index,
  and nothing is lost. When the planner uses the vector index instead,
  row-level security filters the rows after the index scan; without pgvector's
  iterative scans, a test tenant holding 15 of 615 rows got 2 back. Migration
  050 turns iterative scans on for the search functions, and the same tenant
  got all 15. This needs pgvector 0.8 or later; on older versions the shortfall
  can still happen.
- The admin role, if it is not a superuser, also sees nothing through Ogham,
  because the template forces row-level security on the table owner. Run
  maintenance as a superuser or a role with `BYPASSRLS`.

## After an upgrade -- re-run the template

A `SECURITY DEFINER` function runs with its owner's rights, and row-level
security does not apply to a superuser owner. The template therefore switches
those functions to `SECURITY INVOKER`. Re-applying `sql/schema_postgres.sql` or
running `sql/upgrade.sh` switches them back, which would let them see every
tenant's rows. `upgrade.sh` also turns off forced row-level security (migration 044).
After either one, run step 2 again. Re-running it is safe: rows keep their
tenant.

You cannot miss this by accident. When the template is installed,
`upgrade.sh` prints a warning before and after the migrations, and `ogham serve`
checks at startup. It refuses to start, with an error naming the problem, while
any function other than `ogham_current_tenant()` (the lookup from login role to
tenant, which has to stay `SECURITY DEFINER`) is `SECURITY DEFINER`, or any
table with a `tenant_id` lacks enabled and forced row-level security. On an
install without the template the check is a single lookup and does nothing
else.

## What `ogham_add_tenant` refuses

`ogham_add_tenant` creates the role if it does not exist. If it does exist,
the function adopts it, but only if it is a plain login role. It refuses a
role that:

- is a superuser, or has `BYPASSRLS`, `REPLICATION` or `CREATEROLE`;
- owns anything in schema `public`;
- is a member of any role other than `ogham_tenant`. Membership in the table
  owner would let the role switch off row-level security, and membership in
  `pg_read_server_files` or `pg_execute_server_program` would let it read or
  run anything on the server.

It also refuses to map a role that is already mapped to a different tenant;
change `ogham_tenant_roles` by hand if that is what you mean.

## Installs that ran migration 019

If your database grew through `sql/upgrade.sh`, it has migration 019's
`tenant_id` column on `memories` and `memory_relationships`, and a policy that
lets every row through when no gateway tenant (019's own `app.tenant_id`
setting) is set. That policy was inert because 019 never switched row-level
security on. The template switches it on, and adds a restrictive policy -- one
that every row must also pass -- so 019's policy cannot widen access. Nothing of
019's is dropped. Rows where 019 left `tenant_id` empty are assigned to
`default_tenant`.

## Not covered

- Supabase installs. Their schemas use a different model.
- The Go CLI (`ogham-cli`) before v0.14.2, in native mode, where it connects
  to the database itself instead of going through the Python server. Those
  releases fail when saving a profile TTL against a tenant database. v0.14.2
  and later work: point `DATABASE_URL` at the tenant's role, as with the
  Python server.
- Statistics side channels. Postgres keeps planner statistics per table, not
  per tenant. A tenant can run `EXPLAIN` with a guessed value and read the row
  estimate, which can reveal another tenant's profile names and other
  low-cardinality values. Table size (`pg_class.reltuples`,
  `pg_stat_user_tables`) and the shared id sequences reveal how much the
  tenants hold in total. Values that repeat across many rows can leak this
  way. Memory text almost never repeats, so in practice it is not exposed.
  If this matters to you, give each tenant its own database instead.
