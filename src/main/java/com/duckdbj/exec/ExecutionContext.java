package com.duckdbj.exec;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

public final class ExecutionContext implements AutoCloseable {
    private int threads;
    private boolean simdEnabled = true;
    private boolean bloomFilterEnabled = true;
    private long memoryLimitBytes = Math.max(128L * 1024 * 1024, (Runtime.getRuntime().maxMemory() * 3L) / 5L);
    private final java.util.concurrent.atomic.LongAdder spilledBytes = new java.util.concurrent.atomic.LongAdder();
    private ExecutorService executor;

    public ExecutionContext(int threads) {
        this.threads = Math.max(1, threads);
        this.executor = createPool(this.threads);
    }

    private static ExecutorService createPool(int n) {
        AtomicInteger counter = new AtomicInteger(1);
        return Executors.newFixedThreadPool(n, r -> {
            Thread t = new Thread(r, "duckdbj-worker-" + counter.getAndIncrement());
            t.setDaemon(true);
            return t;
        });
    }

    public int threads() {
        return threads;
    }

    public synchronized void setThreads(int threads) {
        int next = Math.max(1, threads);
        if (next != this.threads) {
            if (this.executor != null) {
                this.executor.shutdown();
            }
            this.threads = next;
            this.executor = createPool(next);
        }
    }

    public boolean isSimdEnabled() {
        return simdEnabled;
    }

    public void setSimdEnabled(boolean simdEnabled) {
        this.simdEnabled = simdEnabled;
    }

    public boolean isBloomFilterEnabled() {
        return bloomFilterEnabled;
    }

    public void setBloomFilterEnabled(boolean bloomFilterEnabled) {
        this.bloomFilterEnabled = bloomFilterEnabled;
    }

    public long memoryLimitBytes() {
        return memoryLimitBytes;
    }

    public void setMemoryLimitBytes(long bytes) {
        if (bytes <= 0) {
            throw new IllegalArgumentException("memoryLimitBytes must be > 0, got " + bytes);
        }
        this.memoryLimitBytes = bytes;
    }

    public long operatorSpillThresholdBytes() {
        return Math.max(1L * 1024 * 1024, memoryLimitBytes / 2L);
    }

    public void recordSpillBytes(long bytes) {
        if (bytes > 0) {
            spilledBytes.add(bytes);
        }
    }

    public long totalSpilledBytes() {
        return spilledBytes.sum();
    }

    public void resetSpillStats() {
        spilledBytes.reset();
    }

    public ExecutorService executor() {
        return executor;
    }

    @Override
    public synchronized void close() {
        if (executor != null) {
            executor.shutdownNow();
            executor = null;
        }
    }
}
