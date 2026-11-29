# PostgreSQL change data capture

## Requirements

The source database must run PostgreSQL 13 to 17 with wal_level set to logical. Orbitra connects as a user with the REPLICATION attribute and reads from a publication that you create.

## Replication slots

Orbitra creates one replication slot per source. If the slot falls more than 10 GB behind, Orbitra alerts the workspace Admins.

## Pausing a source

A paused source keeps its replication slot for 72 hours. After that, the slot is dropped to protect the database's disk, and the source must be re-synced from a fresh snapshot.
