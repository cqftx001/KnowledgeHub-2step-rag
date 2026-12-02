# Java 并发基础

## synchronized 与 ReentrantLock

synchronized 是 JVM 层面实现的关键字，加锁和释放锁由 JVM 自动完成，代码块执行结束或抛出异常时都会自动释放锁。JDK 1.6 之后引入了偏向锁、轻量级锁和重量级锁的锁升级机制，性能已经大幅提升。

ReentrantLock 是 JDK 层面基于 AQS 实现的锁，需要手动调用 lock 和 unlock，并且 unlock 必须放在 finally 块中。ReentrantLock 支持公平锁、可中断的加锁（lockInterruptibly）、带超时的尝试加锁（tryLock），以及通过多个 Condition 实现分组唤醒，这些都是 synchronized 不具备的。

两者都是可重入锁，即同一个线程可以多次获得同一把锁。

## volatile

volatile 保证变量的可见性和有序性，但不保证原子性。一个线程修改了 volatile 变量后，其他线程能立即看到最新值。volatile 通过内存屏障禁止指令重排序，双重检查锁定的单例模式中实例变量必须用 volatile 修饰。

像 count++ 这样的复合操作包含读取、加一、写回三步，即使用 volatile 修饰也不是线程安全的，需要使用 AtomicInteger 或加锁。

## CAS 与 ABA 问题

CAS（Compare And Swap）是一种乐观锁思想：比较内存中的值是否等于预期值，相等则更新为新值，否则重试。Atomic 类底层就是通过 Unsafe 的 CAS 操作实现的。

CAS 存在 ABA 问题：一个值从 A 变成 B 又变回 A，CAS 检查时会认为它没有变化。解决办法是加版本号，Java 中可以使用 AtomicStampedReference。此外，CAS 在竞争激烈时会长时间自旋，消耗 CPU。

## 线程池 ThreadPoolExecutor

ThreadPoolExecutor 的核心参数有七个：核心线程数 corePoolSize、最大线程数 maximumPoolSize、空闲线程存活时间 keepAliveTime、时间单位 unit、任务队列 workQueue、线程工厂 threadFactory 和拒绝策略 handler。

任务提交流程是：先判断核心线程是否已满，未满则创建核心线程执行；核心线程已满则放入任务队列；队列也满了则创建非核心线程，直到达到最大线程数；如果最大线程数也满了，就执行拒绝策略。

JDK 自带四种拒绝策略：AbortPolicy 直接抛出 RejectedExecutionException，这是默认策略；CallerRunsPolicy 由提交任务的线程自己执行；DiscardPolicy 直接丢弃任务；DiscardOldestPolicy 丢弃队列中最旧的任务再尝试提交。

阿里巴巴开发手册不建议使用 Executors 创建线程池，因为 FixedThreadPool 使用无界队列，可能堆积大量任务导致 OOM。
