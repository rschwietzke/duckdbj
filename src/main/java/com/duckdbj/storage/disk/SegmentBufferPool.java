package com.duckdbj.storage.disk;

import com.duckdbj.storage.ColumnSegment;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.concurrent.atomic.LongAdder;

/**
 * Concurrent byte-budgeted Second-Chance (Clock) LRU buffer pool for decoded {@link ColumnSegment}s.
 *
 * <ul>
 *   <li><b>Lock-free O(1) hit path</b>: {@code RowGroup} stores a direct {@link AtomicReferenceArray}
 *       of {@link Entry} pointers; hits perform zero hash lookups, zero locks, and only write the
 *       clock reference bit when transitioning {@code false -> true} (avoiding cache-line ping-pong).</li>
 *   <li><b>Bounded memory</b>: tracks {@link ColumnSegment#estimatedBytes()} and evicts unreferenced
 *       entries in Clock-LRU order whenever {@code usedBytes + entryBytes > maxBytes}.</li>
 * </ul>
 */
public final class SegmentBufferPool {
    public static final class Entry {
        public final ColumnSegment segment;
        public final long bytes;
        final AtomicReferenceArray<Entry> ownerSlots;
        final int colIdx;
        volatile boolean referenced;
        volatile boolean evicted;
        Entry prev;
        Entry next;

        Entry(ColumnSegment segment, long bytes, AtomicReferenceArray<Entry> ownerSlots, int colIdx) {
            this.segment = segment;
            this.bytes = bytes;
            this.ownerSlots = ownerSlots;
            this.colIdx = colIdx;
            this.referenced = true;
            this.evicted = false;
        }
    }

    private final long maxBytes;
    private long usedBytes;
    private int cachedCount;
    private Entry head; // oldest / next clock candidate
    private Entry tail; // newest

    private final LongAdder hits = new LongAdder();
    private final LongAdder misses = new LongAdder();
    private final LongAdder evictions = new LongAdder();

    public SegmentBufferPool(long maxBytes) {
        if (maxBytes <= 0) {
            throw new IllegalArgumentException("maxBytes must be > 0, got " + maxBytes);
        }
        this.maxBytes = maxBytes;
    }

    public long maxBytes() {
        return maxBytes;
    }

    public synchronized long usedBytes() {
        return usedBytes;
    }

    public synchronized int cachedSegments() {
        return cachedCount;
    }

    public long hits() {
        return hits.sum();
    }

    public long misses() {
        return misses.sum();
    }

    public long evictions() {
        return evictions.sum();
    }

    public void resetStats() {
        hits.reset();
        misses.reset();
        evictions.reset();
    }

    public synchronized void clear() {
        Entry cur = head;
        while (cur != null) {
            Entry nxt = cur.next;
            cur.evicted = true;
            cur.ownerSlots.compareAndSet(cur.colIdx, cur, null);
            cur.prev = null;
            cur.next = null;
            cur = nxt;
        }
        head = null;
        tail = null;
        usedBytes = 0;
        cachedCount = 0;
    }

    /**
     * Lock-free O(1) lookup from a RowGroup's slot array.
     */
    public ColumnSegment get(AtomicReferenceArray<Entry> slots, int colIdx) {
        Entry e = slots.get(colIdx);
        if (e != null && !e.evicted) {
            if (!e.referenced) {
                e.referenced = true;
            }
            hits.increment();
            return e.segment;
        }
        return null;
    }

    /**
     * Inserts a newly decoded segment into the pool, evicting Clock-LRU victims if needed.
     * If the segment alone exceeds {@code maxBytes}, returns it without caching.
     */
    public ColumnSegment put(AtomicReferenceArray<Entry> slots, int colIdx, ColumnSegment decoded) {
        misses.increment();
        long bytes = decoded.estimatedBytes();
        if (bytes > maxBytes) {
            return decoded;
        }
        synchronized (this) {
            Entry existing = slots.get(colIdx);
            if (existing != null && !existing.evicted) {
                existing.referenced = true;
                return existing.segment;
            }

            while (usedBytes + bytes > maxBytes && head != null) {
                Entry cand = head;
                unlink(cand);
                if (cand.referenced) {
                    cand.referenced = false;
                    appendTail(cand);
                } else {
                    cand.evicted = true;
                    cand.ownerSlots.compareAndSet(cand.colIdx, cand, null);
                    usedBytes -= cand.bytes;
                    cachedCount--;
                    evictions.increment();
                }
            }

            Entry entry = new Entry(decoded, bytes, slots, colIdx);
            appendTail(entry);
            slots.set(colIdx, entry);
            usedBytes += bytes;
            cachedCount++;
            return decoded;
        }
    }

    private void unlink(Entry e) {
        Entry p = e.prev;
        Entry n = e.next;
        if (p != null) p.next = n;
        else head = n;
        if (n != null) n.prev = p;
        else tail = p;
        e.prev = null;
        e.next = null;
    }

    private void appendTail(Entry e) {
        e.prev = tail;
        e.next = null;
        if (tail != null) tail.next = e;
        else head = e;
        tail = e;
    }
}
