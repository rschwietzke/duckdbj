package com.duckdbj.storage.disk;

import com.duckdbj.storage.ColumnSegment;
import java.nio.ByteBuffer;
import java.util.ArrayDeque;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.concurrent.atomic.LongAdder;

/**
 * Concurrent byte-budgeted Second-Chance (Clock) LRU buffer pool for decoded {@link ColumnSegment}s.
 *
 * <ul>
 *   <li><b>Off-heap direct buffer backing</b>: pooled segments are copied into reusable power-of-2
 *       direct {@link ByteBuffer}s so cached blocks do not accumulate in G1GC Old Gen.</li>
 *   <li><b>Lock-free O(1) pinned hit path</b>: {@code RowGroup} stores a direct
 *       {@link AtomicReferenceArray} of {@link Entry} pointers; {@link #getPinned} performs zero
 *       hash lookups, zero locks, and increments {@code pinCount} via CAS to prevent eviction
 *       while a morsel is actively scanning.</li>
 *   <li><b>Bounded memory</b>: tracks {@link ColumnSegment#estimatedBytes()} and evicts unpinned,
 *       unreferenced entries in Clock-LRU order whenever {@code usedBytes + entryBytes > maxBytes}.</li>
 * </ul>
 */
public final class SegmentBufferPool {
    private static final int MIN_BUCKET_LOG = 16; // 64 KB
    private static final int MAX_BUCKET_LOG = 26; // 64 MB
    private static final int BUCKET_COUNT = MAX_BUCKET_LOG - MIN_BUCKET_LOG + 1;

    public static final class Entry {
        public final ColumnSegment segment;
        public final long bytes;
        public final ByteBuffer offHeapBuf;
        final AtomicReferenceArray<Entry> ownerSlots;
        final int colIdx;
        final AtomicInteger pinCount; // -1 means evicted/reclaimed
        volatile boolean referenced;
        volatile boolean evicted;
        Entry prev;
        Entry next;

        Entry(ColumnSegment segment, long bytes, AtomicReferenceArray<Entry> ownerSlots, int colIdx) {
            this(segment, bytes, ownerSlots, colIdx, null, 0);
        }

        Entry(ColumnSegment segment, long bytes, AtomicReferenceArray<Entry> ownerSlots, int colIdx,
              ByteBuffer offHeapBuf, int initialPinCount) {
            this.segment = segment;
            this.bytes = bytes;
            this.offHeapBuf = offHeapBuf;
            this.ownerSlots = ownerSlots;
            this.colIdx = colIdx;
            this.pinCount = new AtomicInteger(initialPinCount);
            this.referenced = true;
            this.evicted = false;
        }
    }

    private final long maxBytes;
    private final long maxFreeListBytes;
    private long usedBytes;
    private long offHeapLiveBytes;
    private long freeListBytes;
    private int cachedCount;
    private Entry head; // oldest / next clock candidate
    private Entry tail; // newest
    private final ArrayDeque<ByteBuffer>[] directFreeLists;

    private final LongAdder hits = new LongAdder();
    private final LongAdder misses = new LongAdder();
    private final LongAdder evictions = new LongAdder();

    @SuppressWarnings("unchecked")
    public SegmentBufferPool(long maxBytes) {
        if (maxBytes <= 0) {
            throw new IllegalArgumentException("maxBytes must be > 0, got " + maxBytes);
        }
        this.maxBytes = maxBytes;
        this.maxFreeListBytes = Math.min(maxBytes / 2, 128L * 1024 * 1024);
        this.directFreeLists = new ArrayDeque[BUCKET_COUNT];
        for (int i = 0; i < BUCKET_COUNT; i++) {
            this.directFreeLists[i] = new ArrayDeque<>();
        }
    }

    public long maxBytes() {
        return maxBytes;
    }

    public synchronized long usedBytes() {
        return usedBytes;
    }

    public synchronized long offHeapBytes() {
        return offHeapLiveBytes;
    }

    public synchronized int pooledDirectBufferCount() {
        int total = 0;
        for (int i = 0; i < BUCKET_COUNT; i++) {
            total += directFreeLists[i].size();
        }
        return total;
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
            cur.pinCount.set(-1);
            cur.ownerSlots.compareAndSet(cur.colIdx, cur, null);
            cur.prev = null;
            cur.next = null;
            cur = nxt;
        }
        head = null;
        tail = null;
        usedBytes = 0;
        offHeapLiveBytes = 0;
        cachedCount = 0;
        for (int i = 0; i < BUCKET_COUNT; i++) {
            directFreeLists[i].clear();
        }
        freeListBytes = 0;
    }

    /**
     * Lock-free O(1) lookup from a RowGroup's slot array.
     */
    public ColumnSegment get(AtomicReferenceArray<Entry> slots, int colIdx) {
        Entry e = slots.get(colIdx);
        if (e != null && !e.evicted && e.pinCount.get() >= 0) {
            if (!e.referenced) {
                e.referenced = true;
            }
            hits.increment();
            return e.segment;
        }
        return null;
    }

    /**
     * Lock-free O(1) pinned lookup. Caller MUST call {@link #unpin(Entry)} when finished.
     */
    public Entry getPinned(AtomicReferenceArray<Entry> slots, int colIdx) {
        Entry e = slots.get(colIdx);
        if (e == null) {
            return null;
        }
        while (true) {
            int pc = e.pinCount.get();
            if (pc < 0) {
                return null;
            }
            if (e.pinCount.compareAndSet(pc, pc + 1)) {
                if (!e.referenced) {
                    e.referenced = true;
                }
                hits.increment();
                return e;
            }
        }
    }

    /**
     * Releases a pin previously acquired from {@link #getPinned} or {@link #putOffHeapPinned}.
     */
    public void unpin(Entry e) {
        if (e != null) {
            e.pinCount.decrementAndGet();
        }
    }

    private static int bucketIndex(int capacity) {
        if (capacity < (1 << MIN_BUCKET_LOG) || capacity > (1 << MAX_BUCKET_LOG)) {
            return -1;
        }
        if ((capacity & (capacity - 1)) != 0) {
            return -1;
        }
        return Integer.numberOfTrailingZeros(capacity) - MIN_BUCKET_LOG;
    }

    private ByteBuffer acquireDirectBuffer(int minBytes) {
        int cap = Math.max(1 << MIN_BUCKET_LOG, Integer.highestOneBit(minBytes - 1) << 1);
        int bIdx = bucketIndex(cap);
        if (bIdx >= 0) {
            synchronized (this) {
                ByteBuffer reused = directFreeLists[bIdx].pollFirst();
                if (reused != null) {
                    freeListBytes -= reused.capacity();
                    reused.clear();
                    return reused;
                }
            }
        }
        try {
            return ByteBuffer.allocateDirect(cap);
        } catch (OutOfMemoryError oom) {
            return null;
        }
    }

    private void recycleDirectBufferLocked(ByteBuffer buf) {
        if (buf == null) {
            return;
        }
        int cap = buf.capacity();
        int bIdx = bucketIndex(cap);
        if (bIdx >= 0 && freeListBytes + cap <= maxFreeListBytes) {
            buf.clear();
            directFreeLists[bIdx].addFirst(buf);
            freeListBytes += cap;
        }
    }

    /**
     * Copies {@code decoded} into a pooled off-heap direct {@link ByteBuffer} and inserts it
     * into the pool with {@code pinCount = 1}. Caller MUST call {@link #unpin(Entry)} when
     * the returned entry is non-null. Returns {@code null} if uncacheable (e.g. exceeds
     * {@code maxBytes} or all existing entries are currently pinned).
     */
    public Entry putOffHeapPinned(AtomicReferenceArray<Entry> slots, int colIdx, ColumnSegment decoded) {
        misses.increment();
        long logicalBytes = decoded.estimatedBytes();
        if (logicalBytes > maxBytes) {
            return null;
        }

        int needOffHeap = ColumnSegment.requiredOffHeapBytes(decoded);
        ByteBuffer directBuf = null;
        ColumnSegment storedSeg = decoded;
        if (needOffHeap > 0) {
            directBuf = acquireDirectBuffer(needOffHeap);
            if (directBuf != null) {
                storedSeg = ColumnSegment.copyToOffHeap(decoded, directBuf);
            } else {
                // Direct allocation OOM fallback: avoid caching scratch-backed segment
                return null;
            }
        } else if (needOffHeap < 0) {
            return null;
        } else {
            // Empty segment (rowCount == 0): tiny and immutable on-heap
            storedSeg = decoded;
        }

        synchronized (this) {
            Entry existing = slots.get(colIdx);
            if (existing != null) {
                while (true) {
                    int pc = existing.pinCount.get();
                    if (pc < 0) break;
                    if (existing.pinCount.compareAndSet(pc, pc + 1)) {
                        existing.referenced = true;
                        if (directBuf != null) {
                            recycleDirectBufferLocked(directBuf);
                        }
                        return existing;
                    }
                }
            }

            int inspected = 0;
            int limit = cachedCount * 2 + 1;
            while (usedBytes + logicalBytes > maxBytes && head != null) {
                Entry cand = head;
                unlink(cand);
                if (cand.referenced) {
                    cand.referenced = false;
                    appendTail(cand);
                } else if (cand.pinCount.compareAndSet(0, -1)) {
                    cand.evicted = true;
                    cand.ownerSlots.compareAndSet(cand.colIdx, cand, null);
                    usedBytes -= cand.bytes;
                    cachedCount--;
                    evictions.increment();
                    if (cand.offHeapBuf != null) {
                        offHeapLiveBytes -= cand.offHeapBuf.capacity();
                        recycleDirectBufferLocked(cand.offHeapBuf);
                    }
                } else {
                    // Currently pinned by another active scan; skip for now
                    appendTail(cand);
                }
                if (++inspected >= limit) {
                    break;
                }
            }

            if (usedBytes + logicalBytes > maxBytes) {
                if (directBuf != null) {
                    recycleDirectBufferLocked(directBuf);
                }
                return null;
            }

            Entry entry = new Entry(storedSeg, logicalBytes, slots, colIdx, directBuf, 1);
            appendTail(entry);
            slots.set(colIdx, entry);
            usedBytes += logicalBytes;
            cachedCount++;
            if (directBuf != null) {
                offHeapLiveBytes += directBuf.capacity();
            }
            return entry;
        }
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
            if (existing != null && !existing.evicted && existing.pinCount.get() >= 0) {
                existing.referenced = true;
                return existing.segment;
            }

            int inspected = 0;
            int limit = cachedCount * 2 + 1;
            while (usedBytes + bytes > maxBytes && head != null) {
                Entry cand = head;
                unlink(cand);
                if (cand.referenced) {
                    cand.referenced = false;
                    appendTail(cand);
                } else if (cand.pinCount.compareAndSet(0, -1)) {
                    cand.evicted = true;
                    cand.ownerSlots.compareAndSet(cand.colIdx, cand, null);
                    usedBytes -= cand.bytes;
                    cachedCount--;
                    evictions.increment();
                    if (cand.offHeapBuf != null) {
                        offHeapLiveBytes -= cand.offHeapBuf.capacity();
                        recycleDirectBufferLocked(cand.offHeapBuf);
                    }
                } else {
                    appendTail(cand);
                }
                if (++inspected >= limit) {
                    break;
                }
            }

            if (usedBytes + bytes > maxBytes) {
                return decoded;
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

