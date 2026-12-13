# OKF (Open Knowledge Format) support

Ogham exports and imports bundles in the
[Open Knowledge Format (OKF) v0.3](https://github.com/open-knowledge-format/open-knowledge-format),
an open spec for representing curated knowledge as a directory of markdown
files with YAML frontmatter. Each such file is a *concept*: a `.md` file whose
frontmatter has a non-empty `type`. Ogham releases v0.15 to v0.19 wrote OKF
spec v0.1; bundles in that shape still import (see
[Reading older bundles](#reading-older-bundles)). Section numbers (§) below
refer to the OKF v0.3 spec unless another spec is named.

From Ogham v0.18 the bundle also carries Ogham's typed-entity graph, and a root
`context.jsonld` makes the bundle conforming Vault-LD, a spec that reads a
folder of Markdown notes' YAML frontmatter as linked data. See
[The graph layer](#the-graph-layer-v018).

## Why this matters

OKF lets you move your Ogham memories to and from other OKF-conformant tools
(Google Cloud Knowledge Catalog, future MCP memory servers, Obsidian-style
personal knowledge bases) without writing translation glue. For memories the
round-trip is mechanical: same UUIDs, same content, same tags. Some things do
not survive; see [Round-trip definition](#round-trip-definition-memories).

## Export

```bash
ogham export --format okf
```

Ogham chooses the destination: the bundle is written to the **current working
directory** as `ogham-okf-{profile}-{timestamp}/`, and the command prints that
path. `--output` names a file, so it applies to the `json` and `markdown`
formats, not to the okf bundle directory.

The result is a directory:

```text
ogham-okf-default-20260804T101500Z/
├── index.md                                  # okf_version "0.3" + bundle metadata
├── context.jsonld                            # only when the profile has entities
├── viewer.html                               # offline viewer, on by default
├── memories/
│   ├── use-uuid-pks-7da3c025.md
│   ├── gemini-batch-flake-d3c08af7.md
│   └── ...
└── entities/                                 # only when the profile has entities
    ├── ogham-e42.md
    ├── entity-graph-e88.md
    └── ...
```

Memory filename pattern: `{slug}-{first-8-hex-of-uuid}.md`. The file path is
the concept's identity in the bundle; the `x-ogham-id` frontmatter field
carries the full UUID for unambiguous round-trip.

Expired memories (`expires_at` in the past) are left out of the bundle by
default.
`expires_at` is not mapped to OKF's `stale_after`: stale means "check again",
and an expiry is a deletion date, not a review date.

**The bundle is a full plaintext dump of the profile.** Every memory body, tag
and entity name is readable in a text editor, there is no encryption and no
redaction step, and the files land in the current working directory with your
default permissions. Treat the directory the way you would treat the database
it came from -- do not leave it in a repo, a synced folder, or a shared
machine's home directory.

**The bundle is not a backup.** It omits superseded edges, edge qualifiers, and
everything the import path cannot restore (see below). Use your database's own
backup tooling for backups.

### The bundle index

`index.md` at the bundle root declares OKF bundle metadata (§8.1):

```yaml
---
okf_version: "0.3"
title: "Ogham memories: default"
description: Memories exported from an Ogham profile, one concept per memory. ...
producer: ogham-mcp/<version>
exported_at: "2026-08-04T10:15:00+00:00"
profile: default
x-ogham-graph-version: 2
---
```

`okf_version` is a quoted string. `license` appears only when a caller supplies
one -- Ogham never picks a licence for your memories. When an export
overwrites an existing bundle directory, the frontmatter of its `index.md` is
kept (OKF §8.1): a title, licence or extension key you added by hand survives.
`okf_version` and Ogham's own keys are rewritten.

## Import

```bash
ogham import ./my-memories
```

Ogham auto-detects that the path is a directory and treats it as an OKF
bundle. Following OKF §11.2 and §12, a bundle is **not** refused for a missing
`index.md`, a missing `okf_version`, or a version Ogham does not know. Each of
those logs a warning, appears under `warnings` in the result, and the import
carries on.

The one refusal left: a directory that contains **no concept files at all**.
That is almost always the wrong path, and the error says so. Other markdown
files are never imported as memories:

- a file whose frontmatter has no `type` (another tool's notes) is not a
  concept (§3.2); it is skipped and counted in `not_concept_count`;
- a file with no frontmatter at all, or frontmatter that does not parse (a
  plain `README.md`, say), is skipped and counted in `skipped_count`;
- files under `entities/` are not read as memories; `--with-graph` reads them
  into the entity graph (see [Importing the graph](#importing-the-graph)).
  Without the flag they are ignored.

Each concept file:

- **If `x-ogham-id` (or the v0.1 `id`) is present and matches an existing memory** -> UPDATE that memory (round-trip).
- **If it is absent or new** -> INSERT as a new memory.

After import, Ogham prints:

```text
imported=400, total=400, missing_id_count=0, skipped_count=0
```

If `missing_id_count > 0`, the bundle contained concepts without an
`x-ogham-id` (or v0.1 `id`), and they were imported as new memories. This usually means the
bundle was hand-authored or modified by a tool that stripped extension
frontmatter. Check those concepts before re-running an import.

If `skipped_count > 0`, the bundle contained markdown files with missing or
malformed frontmatter. These files were skipped.

**Importance.** An imported memory keeps the `x-ogham-importance` it was
exported with, overwriting a stored value. When the record carries none (a
v0.1 bundle, a hand-written concept, a JSON export from before v0.20) or
carries something outside `[0, 1]`, it has no opinion:

- a **new** memory gets importance computed from its content and tags,
  exactly as the interactive write path computes it, instead of 0.5;
- an **existing** memory keeps the importance it already has.

The same rule applies to the JSON import path. JSON and OKF exports both
include `importance`, rounded to 4 decimal places.

## Schema mapping

| OKF field | Ogham source | Notes |
|---|---|---|
| `type` (REQUIRED) | First `type:X` tag, title-cased | Falls back to `Memory` |
| `x-ogham-id` | Memory UUID | Required for round-trip upsert. v0.1: `id` |
| `title` | First line of `content`, max 80 chars | |
| `tags` | Memory tags, minus the winning `type:X` | |
| `generated` | `{by: "ogham/<version>", at: created_at}` | OKF §5.2. v0.1: `timestamp` |
| `x-ogham-source` | Memory source field | v0.1: `source` |
| `x-ogham-importance` | Memory importance, rounded to 4 dp | New in v0.20 |
| `status` | `deprecated` when a newer memory supersedes this one | OKF §5.4 |
| `superseded_by` | Path to the replacing memory's concept file | Only when that memory is in the bundle |
| `x-ogham-superseded-by` | The replacing memory's UUID | Always written with `status: deprecated` |
| `x-ogham-mentions` | Entities this memory mentions (`memory_entities`) | Relative paths. v0.1: `MENTIONS` wiki links |
| `description`, `resource`, `title` (from other tools) | Memory `metadata` JSONB | Round-tripped via metadata (preserved per spec §4.1) |
| Other frontmatter keys | Memory `metadata` JSONB | Flattened back to top-level keys on export |

Every key Ogham itself adds is named `x-ogham-<name>`, as OKF §4.1 recommends
(future OKF versions will not define `x-` keys). Metadata keys are yours and
keep their own names (below). One deliberate exception:
entity concepts keep `aliases` unprefixed, because it is the key Obsidian reads
for its native note aliases and Obsidian is a supported source. OKF validators
report it as an unprefixed extension key (info I203, not a warning); that is
accepted. A bundle that spells it `x-ogham-aliases` is still read.

`type`, `tags`, `title`, `description` and `resource` are spec keys and keep
their names. Metadata keys are flattened as they were stored, so a metadata
key you chose without the `x-` prefix is exported without it.

**Superseded memories.** There is no `superseded_by` column: a memory is
superseded when a newer memory contradicts it (a `contradicts` edge, oriented
by `created_at`, the same rule search uses to demote stale results). The
lookup needs migration 047 and a Postgres backend; on the Supabase REST
backend, or an install without 047, the export simply carries no lifecycle
marks. Contradiction edges themselves are not exported, so an import does not
restore supersession.

## Entity links in the body

OKF v0.3 §6.1 counts only standard Markdown links (`[text](target)`) as links;
`[[wikilinks]]` are not links. Ogham v0.18 and v0.19 wrote every edge as a wiki
link in frontmatter, so an OKF v0.3 consumer saw a bundle with no edges at all.

Each edge is now carried twice:

1. **A structured frontmatter key** (`x-ogham-mentions` on memories,
   `x-ogham-<predicate>` on entities). Values are paths relative to the file,
   resolved per OKF §6. This is what Ogham's own importer reads.
2. **A marked section at the end of the body**, holding the same edges as
   Markdown links, so any OKF v0.3 consumer sees them.

A memory that mentions two entities:

```markdown
---
type: Decision
x-ogham-id: 7da3c025-fa77-4f0b-9d2e-1ab84e6c3f99
...
x-ogham-mentions:
- ../entities/ogham-e42.md
- ../entities/postgres-e1.md
title: Use UUID PKs
---
Use UUID PKs

<!-- x-ogham-mentions -->
## Mentions

- [Ogham](../entities/ogham-e42.md)
- [Postgres](../entities/postgres-e1.md)
<!-- /x-ogham-mentions -->
```

**The marker is the HTML comment pair, not the heading.** On import Ogham
strips the section only when all of these hold:

- the concept's frontmatter carries `x-ogham-mentions`;
- the body **ends** with `<!-- x-ogham-mentions -->`, a `##` heading, a blank
  line, one or more `- ...[text](target)` lines, and `<!-- /x-ogham-mentions -->`;
- the section is preceded by a blank line, or is the whole body.

So memory content that merely contains `## Mentions`, or even a complete
marked block followed by more text, is never stripped. The separator is
exactly one blank line, omitted only for empty content, so content round-trips
byte for byte, including trailing newlines.

Entity concepts get the same treatment with the `x-ogham-relations` marker. An
entity has no prose, so the section is its whole body, and each line names
the predicate before the link (OKF §6.1 makes a link an untyped edge, and the
text near it carries the kind):

```markdown
<!-- x-ogham-relations -->
## Relations

- DEPENDS_ON: [Supabase](supabase-e99.md)
- OWNS: [Entity Graph](entity-graph-e88.md)
<!-- /x-ogham-relations -->
```

The importer reads edges from the frontmatter key only; the body section is a
mirror, and reading one carrier keeps edges from being counted twice.

## Reading older bundles

Bundles written by Ogham v0.15 to v0.19 (OKF v0.1; graph version 1 for the
v0.18 and v0.19 bundles that carry a graph) import without conversion. The importer reads, in each case preferring the new key
when a file has both:

| v0.3 key | v0.1 key still read |
|---|---|
| `x-ogham-id` | `id` |
| `x-ogham-source` | `source` |
| `generated.at` | `timestamp` (OKF Appendix B fallback) |
| `x-ogham-mentions` (paths) | `MENTIONS` (wiki links) |
| `x-ogham-entity-id` | `entity_id` |
| `x-ogham-canonical-name` | `canonical_name` |
| `x-ogham-entity-type` | `entity_type` |
| `x-ogham-<predicate>`, e.g. `x-ogham-owns` | `OWNS` and the other upper-case predicates |
| `x-ogham-dangling` | `ogham_dangling` |
| `x-ogham-graph-version` (index) | `ogham_graph_version` |

Link values resolve in every form Ogham has written: a path relative to the
file (`../entities/ogham-e42.md`), a path from the bundle root
(`/entities/ogham-e42.md`), and a v0.1 wiki link (`[[entities/ogham-e42]]`).
Re-exporting an imported v0.1 bundle writes it in the v0.3 shape.

## Round-trip definition (memories)

Ogham guarantees these survive export -> import:

- UUID (byte-identical)
- Content (byte-identical; the body links section is stripped on import)
- Tags (modulo `type:X` re-derivation through the OKF `type` field)
- Source
- Importance
- Metadata extension fields

Export -> import -> export of the same data writes a byte-identical tree.

These do NOT survive (and should not):

- Embedding vector (regenerated on import)
- `access_count`, `last_accessed_at` (runtime state, intentionally dropped)
- `created_at`: the database stamps import time; `generated.at` is read back
  as the memory's `timestamp`, as before

## The graph layer (v0.18+)

A profile that has entities exports two more things: an `entities/` directory
and a root `context.jsonld`.

### `entities/` -- one OKF concept per entity

Filename pattern `{slug}-e{entity_id}.md`. The `-e` suffix is what keeps entity
concepts from colliding with memory concepts, which end in `-{uuid8}`: identity
is minted from the file name alone, so two notes sharing a file name would
share one identity.

```yaml
---
type: Entity
x-ogham-entity-id: 42
x-ogham-canonical-name: Ogham
x-ogham-entity-type: project
aliases:
- OpenBrain
x-ogham-owns:
- entity-graph-e88.md
---
```

Each edge becomes a frontmatter property keyed `x-ogham-<predicate>` (the
predicate lower-cased, `_` as `-`), whose value is the path to the object's
concept file, relative to `entities/`. The body carries the same edges as
links (see [Entity links in the body](#entity-links-in-the-body)). Edges are
written **once, on the subject**. Nothing synthesises the inverse: an entity
that is the object of `OWNS` does not get an `OWNED_BY` it was never given.
Only current edges are exported (`valid_to IS NULL`), so superseded history
stays in the database. An edge whose object is not in the bundle is listed
under `x-ogham-dangling` rather than dropped.

The bundle index declares `x-ogham-graph-version: 2` alongside `okf_version`.
`okf_version` covers the OKF container; the graph layer is Ogham's own and has
its own number. Version 1 is the v0.18 shape (bare keys, wiki-link values);
version 2 is the v0.20 shape. A memories-only bundle carries no graph version,
because it has no graph layer.

### `context.jsonld` -- the Vault-LD Appendix B lift

Vault-LD's Appendix B describes how to "lift" an OKF bundle into linked data
with a JSON-LD context; this file is that context. It gives every predicate key (`x-ogham-owns` and so on, including
`x-ogham-mentions` on memories) a term definition pointing at the `ogham_uri`
shipped in v0.17, coerced with `"@type": "@id"`. It also aliases OKF's bare
`type` onto JSON-LD's `@type` and declares `@base` and `@vocab`.

Five predicates -- `OWNS`, `OWNED_BY`, `MENTIONS`, `PART_OF`, `CONTAINS` --
also carry an `owl:equivalentProperty` alignment to Schema.org, emitted in the
document's `@graph`. The other eleven resolve under `@vocab` rather than being
stretched onto a Schema.org term they do not mean.

`x-ogham-id` is deliberately **not** aliased onto `@id`: memory ids are bare
UUIDs, not absolute IRIs.

### Importing the graph

`ogham import --with-graph` also reads `entities/` back into the entity graph
(`--graph-dry-run` reports what it would do and writes nothing). It merges,
it does not restore, and it is scoped to your own bundles. Entities it
creates are stamped `evidence_class = 'inferred'`: a bundle records no
evidence for how an entity was established, so the import claims the weakest
class rather than one it cannot back. An entity that already exists keeps its
class.

### Edge qualifiers are not in the bundle

The bundle carries triples, not qualifiers. **`strength`, `valid_from`,
`fact_id` and `derived_from` do not appear anywhere in it.** Provenance chains
and edge weights stay in the database. `store_triple` hardcodes
`strength = 1.0` and `valid_from = now()`, so a bundle advertising those fields
would be promising fidelity the write path cannot deliver.

### Version compatibility

| Bundle written by | Read by | Result |
|---|---|---|
| v0.20+ (OKF v0.3) | v0.20+ | Full import |
| v0.15 to v0.19 (OKF v0.1) | v0.20+ | Full import through the legacy reads above |
| v0.20+ (OKF v0.3) | v0.19 or older | **Not supported**: the old importer only knows the bare keys, so every memory arrives as a new memory with no id or source, the Mentions section stays in its content, and graph import skips every entity |
| v0.18 or v0.19 | Ogham **older than v0.18** | Every entity concept is imported as a memory |

**Import a bundle with the version that wrote it or newer.**

## Offline bundle viewer

Every OKF export also writes a self-contained `viewer.html` at the bundle root
by default. Open it with any browser -- no server, no internet, no CDN
required. The page renders the bundle as a force-graph graph: each concept
is a node coloured by `type`, edges follow the markdown links between
concepts, and clicking a node shows its body and tags in a side panel.

To skip the viewer (smaller bundle, faster export), pass
`include_viewer=false`:

- MCP tool: `export_profile(format="okf", include_viewer=false)`
- Python library: `export_okf_bundle(memories, dir, manifest, include_viewer=False)`

force-graph (v1.52.1, MIT) is vendored inside the wheel and inlined into the
viewer. The dashboard uses the same copy.

## Limitations (v0.20 and later)

- Topic summaries from `compile_wiki` are not emitted as separate
  `type: Topic Summary` concepts. They appear as regular memories.
- Memory-to-memory links are not generated, apart from `superseded_by`.
- Metadata keys are exported under the names they were stored with, which are
  not `x-` prefixed.
- No edge qualifiers in the bundle; only current edges are exported.
- An entity with a very large number of edges emits one large YAML block, built
  in memory. Fine at normal profile sizes, unbounded by design.

## See also

- OKF spec: <https://github.com/open-knowledge-format/open-knowledge-format>
- JSON-LD 1.1: <https://www.w3.org/TR/json-ld11/>
- Schema.org: <https://schema.org/>
- Karpathy's LLM Wiki gist (conceptual root): <https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f>
- Blog post on the v0.15 OKF round-trip: <https://ogham-mcp.dev/blog/okf-round-trip-v015/>
