# MySQL Transactions, Isolation Levels and MVCC

## ACID

A transaction is atomic, consistent, isolated and durable. In InnoDB, atomicity is implemented with the undo log, which records how to reverse each change so a transaction can be rolled back. Durability is implemented with the redo log: changes are first written to the redo log, and after a crash InnoDB replays the redo log to recover committed changes that had not yet been flushed to the data files. Writing the log sequentially before the data pages is called write-ahead logging (WAL).

## Isolation levels and anomalies

The SQL standard defines four isolation levels. Read Uncommitted allows dirty reads. Read Committed prevents dirty reads but allows non-repeatable reads. Repeatable Read prevents non-repeatable reads. Serializable prevents all anomalies by executing transactions as if they ran one after another.

A dirty read means reading data written by a transaction that has not committed yet. A non-repeatable read means the same row returns different values when read twice in one transaction. A phantom read means a range query returns new rows that another transaction inserted in between.

The default isolation level of InnoDB is Repeatable Read, while PostgreSQL and Oracle default to Read Committed.

## MVCC

InnoDB implements Read Committed and Repeatable Read with multi-version concurrency control. Each row carries hidden columns, including the ID of the transaction that last modified it (DB_TRX_ID) and a roll pointer (DB_ROLL_PTR) to the previous version in the undo log. The old versions form a version chain.

A plain SELECT is a consistent read that uses a read view to decide which version in the chain is visible. Under Read Committed, a new read view is created for every SELECT, so each statement sees the latest committed data. Under Repeatable Read, the read view is created at the first SELECT in the transaction and reused, so the whole transaction sees the same snapshot.

## Locking reads and phantoms

Statements such as SELECT ... FOR UPDATE, UPDATE and DELETE are current reads: they read the latest version and take locks. Under Repeatable Read, InnoDB uses next-key locks, which combine a record lock with a gap lock on the gap before the record, so other transactions cannot insert into the locked range. This is how InnoDB prevents most phantom reads under Repeatable Read.

Snapshot reads avoid phantoms through MVCC, and current reads avoid them through next-key locks. Mixing the two inside one transaction can still expose a phantom.

## Deadlocks

A deadlock happens when two transactions each hold a lock the other one needs. InnoDB detects deadlocks automatically and rolls back the transaction that is cheaper to undo. A common way to avoid deadlocks is to always acquire locks on rows in the same order, for example by sorting account IDs before locking them.
