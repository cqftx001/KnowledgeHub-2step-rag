# Spring Transaction Management

## How @Transactional works

Spring implements declarative transactions with AOP proxies. When a bean method annotated with @Transactional is called through the proxy, the proxy opens a transaction before the method runs, commits it if the method returns normally, and rolls it back if the method throws a qualifying exception.

Because the transaction logic lives in the proxy, a call from one method to another method inside the same class bypasses the proxy. This self-invocation problem means the @Transactional annotation on the inner method is silently ignored. Common fixes are moving the method to another bean or injecting the proxy of the bean itself.

@Transactional on a private method has no effect with the default proxy-based AOP, because the proxy cannot intercept private methods.

## Rollback rules

By default, Spring rolls back only on unchecked exceptions, meaning RuntimeException and Error. A checked exception such as IOException does not trigger a rollback unless you declare it with rollbackFor, for example @Transactional(rollbackFor = Exception.class).

If the method catches the exception itself and does not rethrow it, the proxy never sees the exception and the transaction commits.

## Propagation behaviors

REQUIRED is the default propagation: join the current transaction if one exists, otherwise create a new one.

REQUIRES_NEW always starts a new, independent transaction and suspends the current one. The inner transaction commits or rolls back on its own, which is useful for audit logs that must be saved even if the outer business transaction fails.

NESTED runs inside the current transaction using a savepoint. If the nested part fails, only the work since the savepoint is rolled back, while the outer transaction can continue. When the outer transaction rolls back, the nested work is rolled back too.

SUPPORTS joins a transaction if one exists and otherwise runs without a transaction. MANDATORY throws an exception if no transaction exists. NEVER throws an exception if a transaction exists. NOT_SUPPORTED suspends the current transaction and runs without one.

## UnexpectedRollbackException

When an inner method that joined the outer transaction with REQUIRED throws an exception, Spring marks the shared transaction as rollback-only. If the outer method catches that exception and tries to commit, Spring throws UnexpectedRollbackException because the transaction can no longer commit.

## Transactional events

@TransactionalEventListener runs a listener at a given transaction phase. The default phase is AFTER_COMMIT, which makes it suitable for sending emails or messages only after the data has actually been committed.
