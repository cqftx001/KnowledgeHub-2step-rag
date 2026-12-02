# Redis Persistence and Distributed Locks

## RDB snapshots

RDB persistence writes a point-in-time snapshot of the whole dataset to a binary dump file. The BGSAVE command forks a child process that writes the snapshot, while the parent process keeps serving requests. Copy-on-write lets the child see a consistent view of memory without blocking the parent.

RDB files are compact and fast to load on restart, which makes them good for backups. The downside is that any writes after the last snapshot are lost if Redis crashes.

## AOF (Append Only File)

AOF persistence logs every write command to a file and replays the log on restart. The appendfsync setting controls how often the log is flushed to disk. With appendfsync always, every write is fsynced, which is the safest but slowest option. With appendfsync everysec, Redis fsyncs once per second, so at most about one second of writes can be lost. With appendfsync no, the operating system decides when to flush.

Because the AOF keeps growing, Redis performs an AOF rewrite that produces the shortest sequence of commands needed to rebuild the current dataset. Since Redis 4.0, hybrid persistence can store an RDB preamble at the start of the AOF file, combining fast loading with better durability.

## Distributed lock with SET NX

A basic distributed lock is acquired with a single command: SET lock_key unique_value NX PX 30000. NX means the key is only set if it does not already exist, and PX sets an expiration in milliseconds so the lock is released even if the client crashes.

Setting the value and the expiration in one atomic command matters. Running SETNX and then EXPIRE as two separate commands is unsafe, because the client could crash between them and leave a lock that never expires.

The value must be unique per client, such as a UUID. When releasing the lock, the client must check that the value still matches before deleting the key, otherwise it might delete a lock that has already expired and been acquired by another client. The check and the delete must run atomically inside a Lua script.

If the business logic may run longer than the lock timeout, a watchdog can keep extending the expiration while the holder is alive. Redisson implements this watchdog with a default lock lease time of 30 seconds.

Redlock acquires the lock on a majority of independent Redis nodes. It is debated: critics point out that process pauses and clock drift can still break mutual exclusion, so a fencing token checked by the storage layer is recommended when correctness really matters.
