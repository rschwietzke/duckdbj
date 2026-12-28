package com.duckdbj.exec;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

public final class ExecutionContext implements AutoCloseable {
    private int threads;
    private boolean simdEnabled = true;
    private boolean bloomFilterEnabled = true;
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
