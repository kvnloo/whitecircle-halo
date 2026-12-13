#include "native_bpe_internal.h"
#include <sys/types.h>
#include <unistd.h>

typedef struct {
    void* (*work)(void*);
    void* arg;
    size_t step;
    int count;
} PoolJob;

typedef struct {
    HaloPool* pool;
    pthread_t thread;
    PoolJob job;
} PoolLane;

struct HaloPool {
    pthread_mutex_t lock;
    pthread_cond_t ready, done;
    pid_t owner;
    int lanes, pending;
    bool busy, stop;
    PoolLane lane[];
};

static void run_job(PoolJob job) {
    for (int i = 0; i < job.count; ++i)
        job.work(i && job.step ? (char*)job.arg + i * job.step : job.arg);
}

static void* pool_loop(void* arg) {
    PoolLane* lane = arg;
    HaloPool* p = lane->pool;
    pthread_mutex_lock(&p->lock);
    for (;;) {
        while (!lane->job.work && !p->stop)
            pthread_cond_wait(&p->ready, &p->lock);
        if (p->stop) break;
        PoolJob job = lane->job;
        pthread_mutex_unlock(&p->lock);
        run_job(job);
        pthread_mutex_lock(&p->lock);
        lane->job.work = NULL;
        if (--p->pending == 0)
            pthread_cond_broadcast(&p->done);
    }
    pthread_mutex_unlock(&p->lock);
    return NULL;
}

HALO_INTERNAL HaloPool* halo_pool_create(int n) {
    if (n < 2) return NULL;
    if (n > 32) n = 32;
    HaloPool* p = calloc(1, sizeof(*p) + (size_t)(n - 1) * sizeof(PoolLane));
    if (!p) return NULL;
    p->owner = getpid();
    if (pthread_mutex_init(&p->lock, NULL)) goto fail;
    if (pthread_cond_init(&p->ready, NULL)) goto fail_lock;
    if (pthread_cond_init(&p->done, NULL)) goto fail_ready;
    for (int i = 0; i < n - 1; ++i) {
        p->lane[i].pool = p;
        if (pthread_create(&p->lane[i].thread, NULL, pool_loop, &p->lane[i])) break;
        ++p->lanes;
    }
    if (p->lanes) return p;
    pthread_cond_destroy(&p->done);
fail_ready:
    pthread_cond_destroy(&p->ready);
fail_lock:
    pthread_mutex_destroy(&p->lock);
fail:
    free(p);
    return NULL;
}

HALO_INTERNAL void halo_run_workers(HaloPool* p, int n, void* (*work)(void*), void* chunks, size_t stride) {
    PoolJob caller = {work, chunks, stride, n};
    /* Never touch an inherited mutex: its owner may not exist in the child. */
    if (n < 2 || !p || p->owner != getpid()) {
        run_job(caller);
        return;
    }
    pthread_mutex_lock(&p->lock);
    if (p->busy) {
        pthread_mutex_unlock(&p->lock);
        run_job(caller);
        return;
    }
    p->busy = true;
    int width = 1 + p->lanes;
    if (width > n) width = n;
    p->pending = width - 1;
    caller.step = n > width ? stride * width : 0;
    caller.count = 1 + (n - 1) / width;
    for (int i = 1; i < width; ++i) {
        void* arg = stride ? (char*)chunks + stride * i : chunks;
        p->lane[i - 1].job = (PoolJob){work, arg, caller.step, 1 + (n - 1 - i) / width};
    }
    pthread_cond_broadcast(&p->ready);
    pthread_mutex_unlock(&p->lock);
    run_job(caller);
    pthread_mutex_lock(&p->lock);
    while (p->pending) pthread_cond_wait(&p->done, &p->lock);
    p->busy = false;
    pthread_mutex_unlock(&p->lock);
}

HALO_INTERNAL void halo_pool_free(HaloPool* p) {
    if (!p) return;
    if (p->owner == getpid()) {
        pthread_mutex_lock(&p->lock);
        p->stop = true;
        pthread_cond_broadcast(&p->ready);
        pthread_mutex_unlock(&p->lock);
        for (int i = 0; i < p->lanes; ++i) pthread_join(p->lane[i].thread, NULL);
        pthread_cond_destroy(&p->done);
        pthread_cond_destroy(&p->ready);
        pthread_mutex_destroy(&p->lock);
    }
    free(p);
}
