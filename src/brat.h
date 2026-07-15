#ifndef BRAT_H
#define BRAT_H

#define _GNU_SOURCE

#include <signal.h>
#include <stdint.h>
#include <stdio.h>

#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#include <immintrin.h>

/////////////////////////////////
// Utility Defines

#define internal      static
#define global        static
#define local_persist static

typedef int64_t i64;
typedef int32_t i32;
typedef int16_t i16;
typedef int8_t i8;
typedef uint64_t u64;
typedef uint32_t u32;
typedef uint16_t u16;
typedef uint8_t u8;
typedef float f32;
typedef double f64;
typedef u8 b8;
typedef u16 b16;
typedef u32 b32;
#define true  1
#define false 0

#define MIN(A, B)          ((A) < (B) ? (A) : (B))
#define MAX(A, B)          ((A) > (B) ? (A) : (B))
#define CLAMP(V, MIN, MAX) (((V) > (MAX)) ? (MAX) : (((V) < (MIN)) ? (MIN) : (V)))

#define LOG(...)   fprintf(stdout, __VA_ARGS__)
#define ERROR(...) fprintf(stderr, "[ERROR] " __VA_ARGS__)

#ifdef DEBUG
#define BREAK() raise(SIGTRAP)
#else
#define BREAK()
#endif

#define ALWAYS_ASSERT(CONDITION)                                                         \
    do                                                                                   \
    {                                                                                    \
        if (!(CONDITION))                                                                \
        {                                                                                \
            ERROR("assertion failed: %s:%d\n", __FILE__, __LINE__);                      \
            abort();                                                                     \
        }                                                                                \
    } while (0)

#ifdef DEBUG
#define ASSERT(CONDITION) ALWAYS_ASSERT(CONDITION)
#else
#define ASSERT(CONDITION) (void)(CONDITION)
#endif

/////////////////////////////////
// Complex Numbers

typedef struct cx cx;
struct cx
{
    f32 x, y;
};

internal inline cx
cadd(cx a, cx b)
{
    cx result = {0};
    result.x = a.x + b.x;
    result.y = a.y + b.y;
    return result;
}

internal inline cx
cmul(cx a, cx b)
{
    cx result = {0};
    result.x = a.x * b.x - a.y * b.y;
    result.y = a.x * b.y + a.y * b.x;
    return result;
}

internal inline cx
ccabs(cx a)
{
    cx result = {0};
    result.x = fabsf(a.x);
    result.y = fabsf(a.y);
    return result;
}

internal inline cx
cconj(cx a)
{
    cx result = {0};
    result.x =  a.x;
    result.y = -a.y;
    return result;
}

internal inline f32
cmag_squared(cx a)
{
    return a.x * a.x + a.y * a.y;
}

typedef struct cx16 cx16;
struct cx16
{
    __m512 x, y;
};

internal inline cx16
cadd_x16(cx16 a, cx16 b)
{
    cx16 result = {0};
    result.x = _mm512_add_ps(a.x, b.x);
    result.y = _mm512_add_ps(a.y, b.y);
    return result;
}

internal inline cx16
cmul_x16(cx16 a, cx16 b)
{
    cx16 result = {0};
    result.x = _mm512_sub_ps(_mm512_mul_ps(a.x, b.x), _mm512_mul_ps(a.y, b.y));
    result.y = _mm512_add_ps(_mm512_mul_ps(a.x, b.y), _mm512_mul_ps(a.y, b.x));
    return result;
}

internal inline cx16
cabs_x16(cx16 a)
{
    cx16 result = {0};
    result.x = _mm512_abs_ps(a.x);
    result.y = _mm512_abs_ps(a.y);
    return result;
}

internal inline cx16
cconj_x16(cx16 a)
{
    cx16 result = {0};
    result.x =  a.x;
    result.y = _mm512_sub_ps(_mm512_setzero_ps(), a.y);
    return result;
}

/////////////////////////////////
// 16-Lane RNG

typedef struct Rngx16 Rngx16;
struct Rngx16
{
    __m512i state1, state2;
};

internal inline Rngx16
rng_x16(u64 st)
{
    Rngx16 result = {0};
    result.state1 = _mm512_set_epi64(
                         st + 15, st + 14, st + 13, st + 12,
                         st + 11, st + 10, st +  9, st +  8);
    result.state2 = _mm512_set_epi64(
                         st +  7, st +  6, st +  5, st +  4,
                         st +  3, st +  2, st +  1, st +  0);
    return result;
}

internal inline __m512i
rand_x16(Rngx16 *rng)
{
    __m512i one        = _mm512_set1_epi64(1);
    __m512i hash       = _mm512_set1_epi64(6364136223846793005ULL);

    __m512i oldstate1  = rng->state1;
    {
        __m512i state1 = _mm512_mullo_epi64(oldstate1, hash);
        rng->state1    = _mm512_add_epi64(state1, one);
    }

    __m512i oldstate2  = rng->state2;
    {
        __m512i state2 = _mm512_mullo_epi64(oldstate2, hash);
        rng->state2    = _mm512_add_epi64(state2, one);
    }

    __m512i xorshifted1,   rot1;
    __m256i xorshifted1_8, rot1_8;
    {
        __m512i shr   = _mm512_srli_epi64(oldstate1, 18);
        __m512i xor   = _mm512_xor_epi64(shr, oldstate1);
        xorshifted1   = _mm512_srli_epi64(xor, 27);
        rot1          = _mm512_srli_epi64(oldstate1, 59);

        xorshifted1_8 = _mm512_cvtepi64_epi32(xorshifted1);
        rot1_8        = _mm512_cvtepi64_epi32(rot1);
    }

    __m512i xorshifted2,   rot2;
    __m256i xorshifted2_8, rot2_8;
    {
        __m512i shr   = _mm512_srli_epi64(oldstate2, 18);
        __m512i xor   = _mm512_xor_epi64(shr, oldstate2);
        xorshifted2   = _mm512_srli_epi64(xor, 27);
        rot2          = _mm512_srli_epi64(oldstate2, 59);

        xorshifted2_8 = _mm512_cvtepi64_epi32(xorshifted2);
        rot2_8        = _mm512_cvtepi64_epi32(rot2);
    }

    __m512i xorshifted_tmp = _mm512_castsi256_si512(xorshifted1_8);
    __m512i rot_tmp        = _mm512_castsi256_si512(rot1_8);

    __m512i xorshifted     = _mm512_inserti64x4(xorshifted_tmp, xorshifted2_8, 1);
    __m512i rot            = _mm512_inserti64x4(rot_tmp,        rot2_8,        1);

    __m512i lhs   = _mm512_srlv_epi32(xorshifted, rot);
    __m512i zero  = _mm512_setzero_si512();
    __m512i shift = _mm512_and_epi32(_mm512_sub_epi32(zero, rot), _mm512_set1_epi32(31));
    __m512i rhs   = _mm512_sllv_epi32(xorshifted, shift);

    return _mm512_or_epi32(lhs, rhs);
}

internal inline __m512i
range_u32_0max(__m512i n, u32 max)
{
    // NOTE(nic): This operation is biased unless max is power of two!
    ALWAYS_ASSERT(!((max != 1) && (max & (max - 1))));

    __m512i m         = _mm512_set1_epi32(max);
    __m512i prod_even = _mm512_mul_epu32(n, m);
    __m512i n_odd     = _mm512_srli_epi64(n, 32);
    __m512i max_odd   = _mm512_srli_epi64(m, 32);
    __m512i prod_odd  = _mm512_mul_epu32(n_odd, max_odd);

    __m512i hi_even        = _mm512_srli_epi64(prod_even, 32);
    __m512i hi_odd         = _mm512_srli_epi64(prod_odd, 32);
    __m512i hi_odd_shifted = _mm512_slli_epi64(hi_odd, 32);

    return _mm512_or_epi32(hi_even, hi_odd_shifted);
}

/////////////////////////////////
// Platform Information

typedef struct PlatformInfo PlatformInfo;
struct PlatformInfo
{
    u64 page_size;
    u64 core_count;
    u64 processor_freq;
};

PlatformInfo
platform_info(void)
{
    PlatformInfo info = {0};
    info.page_size    = getpagesize();
    info.core_count   = get_nprocs();
    return info;
}

/////////////////////////////////
// Memory

#define KB(N)       ((u64)(N) << 10)
#define MB(N)       ((u64)(N) << 20)
#define GB(N)       ((u64)(N) << 30)
#define ALIGN(A, B) (((A) + (B) - 1) & (~((B) - 1)))

void *
platform_reserve_memory(u64 size)
{
    // TODO(nic): Commit/Reserve?
    // https://github.com/EpicGames/raddebugger/blob/master/src/linux/base/
    // linux_base.c#L336
    ASSERT(size == ALIGN(size, getpagesize()));
    void *memory =
        mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED)
    {
        memory = 0;
    }
    return memory;
}

void
platform_release_memory(void *memory, u64 size)
{
    munmap(memory, size);
}

void
memory_swap(void *a, void *b, u64 size)
{
    u8 t;
    u8 *p = (u8 *)a;
    u8 *q = (u8 *)b;
    u64 n = size;
    while (--n < size)
    {
        t  = *p;
        *p = *q;
        *q = t;
        p++, q++;
    }
}

#define zero_struct(T, ptr) memset(ptr, 0, sizeof(T))

/////////////////////////////////
// Arena

typedef struct Arena Arena;
struct Arena
{
    void *base;
    u64 size;
    u64 offset;
};

Arena
arena_allocate(u64 size)
{
    size = ALIGN(size, platform_info().page_size);

    void *base = platform_reserve_memory(size);
    if (!base)
    {
        // TODO(nic): Graphical report or crash?
        ASSERT(!"failed to allocate memory");
    }
    Arena arena = {0};
    arena.base  = base;
    arena.size  = size;
    return arena;
}

void
arena_release(Arena *arena)
{
    platform_release_memory(arena->base, arena->size);
}

internal void *
arena_push(Arena *arena, u64 size, u64 align, b32 zero)
{
    ASSERT(arena && arena->base && arena->size);

    u64 offset = ALIGN(arena->offset, align);
    ASSERT(offset + size <= arena->size);

    void *memory  = (u8 *)arena->base + offset;
    arena->offset = offset + size;

    if (zero)
    {
        memset(memory, 0, size);
    }

    return memory;
}

void
arena_pop(Arena *arena, u64 size)
{
    ASSERT(size <= arena->offset);
    arena->offset -= size;
}

void
arena_clear(Arena *arena)
{
    arena->offset = 0;
}

// https://github.com/EpicGames/raddebugger/blob/296c851272f7acb885e85642aa808
// b9d346f43fd/src/base/base_core.h#L164
#define push_struct(a, T)        (T *)arena_push(a, sizeof(T), __alignof__(T), 0)
#define push_struct_zero(a, T)   (T *)arena_push(a, sizeof(T), __alignof__(T), 1)
#define push_array(a, T, c)      (T *)arena_push(a, sizeof(T) * c, __alignof__(T), 0)
#define push_array_zero(a, T, c) (T *)arena_push(a, sizeof(T) * c, __alignof__(T), 1)

/////////////////////////////////
// Strings

typedef struct String String;
struct String
{
    // NOTE(nic): strlen(data)
    u64 size;
    // NOTE(nic): May or may not be null terminated!
    char *data;
};

#define str(STRING) ((String){.size = sizeof(STRING) - 1, .data = STRING})

String
string_copy(Arena *arena, String string)
{
    char *data = push_array(arena, char, string.size);
    memcpy(data, string.data, string.size);

    String result = {0};
    result.size   = string.size;
    result.data   = data;
    return result;
}

String
string_copy_terminated(Arena *arena, String string)
{
    char *data = push_array(arena, char, string.size + 1);
    memcpy(data, string.data, string.size);
    data[string.size] = 0;

    String result = {0};
    result.size   = string.size;
    result.data   = data;
    return result;
}

// TODO(nic): Optimize!
i32
string_cmp(String *a, String *b)
{
    char *p  = a->data;
    char *q  = b->data;
    char pc  = 0;
    char qc  = 0;
    u64 size = MIN(a->size, b->size);
    u64 n    = size;
    while (--n < size)
    {
        pc = *p;
        qc = *q;
        if ('A' <= pc && 'Z' >= pc)
        {
            pc -= 26;
        }
        if ('A' <= qc && 'Z' >= qc)
        {
            qc -= 26;
        }
        if (pc != qc)
        {
            break;
        }
        p++, q++;
    }
    if (pc == qc)
    {
        return 0;
    }
    return (pc < qc) ? -1 : 1;
}

i32
u32_cmp(u32 a, u32 b)
{
    if (a == b)
    {
        return 0;
    }
    return (a < b) ? -1 : 1;
}

b32
is_uppercase_ascii(char c)
{
    return 'A' <= c && c <= 'Z';
}

/////////////////////////////////
// RNG

// Source: https://www.pcg-random.org/download.html
// *Really* minimal PCG32 code / (c) 2014 M.E. O'Neill / pcg-random.org
// Licensed under Apache License 2.0 (NO WARRANTY, etc. see website)
typedef struct Rng Rng;
struct Rng
{
    u64 state;
    u64 inc;
};

internal inline Rng
brat_rng(u64 seed)
{
    Rng result = {0};
    result.state =  seed;
    result.inc   = ~seed;
    return result;
}

internal inline u32
brat_rand(Rng *rng)
{
    u64 oldstate   = rng->state;
    rng->state     = oldstate * 6364136223846793005ULL + (rng->inc | 1);
    u32 xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    u32 rot        = oldstate >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

internal inline u32
brat_rand_range(Rng *rng, u32 min, u32 max)
{
    u32 sample = brat_rand(rng);
    return min + (sample % (max - min));
}

internal inline f32
brat_randf(Rng *rng)
{
    f32 divisor = 1.0f / 4294967295.0f;
    return (f32)brat_rand(rng) * divisor;
}

internal inline f32
brat_randf_norm(Rng *rng)
{
    f32 unit = brat_randf(rng);
    return unit * 2.0f - 1.0f;
}

internal inline f32
brat_randf_range(Rng *rng, f32 min, f32 max)
{
    f32 range = max - min;
    return min + brat_randf(rng) * range;
}

/////////////////////////////////
// Profiling

#include <x86intrin.h>

typedef struct Timestamp Timestamp;
struct Timestamp
{
    u64 rdtsc;
    const char *file;
    const char *ident;
};

global u64 start_rdtsc;
global u64 timestamp_index = 0;
global Timestamp timestamps[1024*1024];

internal void
profile_timestamp(const char *file, const char *ident)
{
    if (!start_rdtsc)
    {
        start_rdtsc = __rdtsc();
    }
    Timestamp *t = &timestamps[timestamp_index++];
    t->rdtsc = __rdtsc();
    t->file  = file;
    t->ident = ident;
}

global __thread Timestamp timestamp_stack[1024];

internal void
profile_timestamp_report(void)
{
    u64 elapsed = __rdtsc() - start_rdtsc;
    LOG("\nelapsed: %lu\n", elapsed);

    u64 stack_index = 0;
    for (u64 i = 0; i < timestamp_index; i++)
    {
        Timestamp timestamp = timestamps[i];
        Timestamp stack     = timestamp_stack[stack_index];
        if (timestamp.file == stack.file && timestamp.ident == stack.ident)
        {
            u64 rdtsc = timestamp.rdtsc - stack.rdtsc;
            f32 percentage = 100.0f * (f32)rdtsc/(f32)elapsed;
            i32 offset = (i32)stack_index*2;
            LOG("%*s%s: %lu (%.2f%%)\n", offset, "", timestamp.ident, rdtsc, percentage);
            stack_index--;
        }
        else
        {
            timestamp_stack[++stack_index] = timestamp;
        }
    }

    LOG("\n");
}

#define PROFILE_FUNCTION     profile_timestamp(__FILE__, __func__)
#define PROFILE_BLOCK(ident) profile_timestamp(__FILE__, ident)

#define PROFILE_THREAD_FUNCTION     if (lane_index() == 0) PROFILE_FUNCTION
#define PROFILE_THREAD_BLOCK(ident) if (lane_index() == 0) PROFILE_BLOCK(ident)                     

/////////////////////////////////
// Scratch

// https://github.com/EpicGames/raddebugger/blob/296c851272f7acb885e85642aa808
// b9d346f43fd/src/mule/mule_module.cpp#L13
global __thread Arena scratch_[2];
typedef struct Scratch Scratch;
struct Scratch
{
    Arena *arena;
    u64 offset;
};

Scratch
arena_get_scratch(Arena *conflict)
{
    Scratch scratch = {0};
    if (conflict != &scratch_[0])
    {
        if (scratch_[0].base == 0 && scratch_[0].size == 0)
        {
            scratch_[0] = arena_allocate(MB(64));
        }

        scratch.arena  = &scratch_[0];
        scratch.offset = scratch.arena->offset;
    }
    else if (conflict != &scratch_[1])
    {
        if (scratch_[1].base == 0 && scratch_[1].size == 0)
        {
            scratch_[1] = arena_allocate(MB(64));
        }

        scratch.arena  = &scratch_[1];
        scratch.offset = scratch.arena->offset;
    }
    else
    {
        ASSERT(!"unreachable");
    }
    return scratch;
}

void
arena_release_scratch(Scratch scratch)
{
    scratch.arena->offset = scratch.offset;
}

/////////////////////////////////
// Threading

typedef void *(ThreadEntry)(void *);

void *
platform_create_barrier(Arena *barrier_handle_arena, u64 lanes)
{
    pthread_barrier_t *barrier = push_struct(barrier_handle_arena, pthread_barrier_t);
    i32 result                 = pthread_barrier_init(barrier, NULL, (u32)lanes);
    ASSERT(result == 0);
    return barrier;
}

void
platform_release_barrier(void *barrier_handle)
{
    i32 result = pthread_barrier_destroy(barrier_handle);
    ASSERT(result == 0);
}

void
platform_wait_barrier(void *barrier_handle)
{
    i32 result = pthread_barrier_wait(barrier_handle);
    ASSERT(result == PTHREAD_BARRIER_SERIAL_THREAD || result == 0);
}

void *
platform_spawn_thread(Arena *thread_handle_arena, void *memory, ThreadEntry entry)
{
    pthread_t *thread = push_struct(thread_handle_arena, pthread_t);
    i32 result        = pthread_create(thread, NULL, entry, memory);
    ASSERT(result == 0);
    return thread;
}

void
platform_join_thread(void *thread_handle, void *thread_result)
{
    ASSERT(thread_handle);
    if (thread_handle)
    {
        i32 result = pthread_join(*(pthread_t *)thread_handle, thread_result);
        ASSERT(result == 0);
    }
}

typedef void (*LaneEntry)(void);

typedef struct LaneCtx LaneCtx;
struct LaneCtx
{
    void *shared;
    u64 lane_index;
    u64 lane_count;

    Arena *arena;
    LaneEntry entry;
    void *barrier;
};

#define SRC_LANE_INDEX 0
__thread LaneCtx thread_lane_ctx_ = {.lane_index = SRC_LANE_INDEX, .lane_count = 1};

internal void *
thread_lane_entry(void *ctx)
{
    memcpy(&thread_lane_ctx_, ctx, sizeof(LaneCtx));
    LaneEntry entry = thread_lane_ctx_.entry;
    entry();
    return NULL;
}

void
thread_spawn_lanes(u64 lanes, void *shared, LaneEntry entry)
{
    Scratch scratch = arena_get_scratch(NULL);
    void *barrier   = platform_create_barrier(scratch.arena, lanes);
    Arena arena     = arena_allocate(MB(64));

    LaneCtx *lane_ctx       = push_array(scratch.arena, LaneCtx, lanes);
    void **platform_threads = push_array(scratch.arena, void *, lanes);

    for (u64 i = 0; i < lanes; i++)
    {
        LaneCtx *ctx    = &lane_ctx[i];
        ctx->lane_count = lanes;
        ctx->barrier    = barrier;

        ctx->lane_index = i;
        ctx->entry      = entry;
        ctx->shared     = shared;
        ctx->arena      = &arena;

        platform_threads[i] =
            platform_spawn_thread(scratch.arena, ctx, thread_lane_entry);
    }
    for (u64 i = 0; i < lanes; i++)
    {
        platform_join_thread(platform_threads[i], NULL);
    }

    arena_release(&arena);
    platform_release_barrier(barrier);
    arena_release_scratch(scratch);
}

typedef struct LaneRange LaneRange;
struct LaneRange
{
    u64 start;
    u64 end;
};

internal LaneRange
thread_lane_range(u64 lane_index, u64 lane_count, u64 values)
{
    u64 values_per_thread   = values / lane_count;
    u64 leftover_values     = values % lane_count;
    b32 thread_has_leftover = (lane_index < leftover_values);
    u64 leftovers_before_this_lane_index =
        (thread_has_leftover ? lane_index : leftover_values);
    u64 thread_first_value_idx =
        (values_per_thread * lane_index + leftovers_before_this_lane_index);
    u64 thread_opl_value_idx =
        (thread_first_value_idx + values_per_thread + !!thread_has_leftover);

    LaneRange result = {0};
    result.start     = thread_first_value_idx;
    result.end       = thread_opl_value_idx;
    return result;
}

internal void
thread_lane_sync(u64 lane_index, u64 source_lane_index, void *broadcast,
                 u64 broadcast_size, Arena *arena, void *barrier)
{
    if (broadcast && lane_index == source_lane_index)
    {
        void *memory = push_array_zero(arena, u8, broadcast_size);
        memcpy(memory, broadcast, broadcast_size);
        arena_pop(arena, broadcast_size);
    }
    platform_wait_barrier(barrier);

    if (broadcast && lane_index != source_lane_index)
    {
        memcpy(broadcast, (u8 *)arena->base + arena->offset, broadcast_size);
    }
    platform_wait_barrier(barrier);
}

#define lane_count() (thread_lane_ctx_.lane_count)
#define lane_index() (thread_lane_ctx_.lane_index)
#define lane_range(values)                                                               \
    thread_lane_range(thread_lane_ctx_.lane_index, thread_lane_ctx_.lane_count, values)
#define lane_sync()                                                                      \
    thread_lane_sync(thread_lane_ctx_.lane_index, 0, NULL, 0, NULL,                      \
                     thread_lane_ctx_.barrier)
#define lane_broadcast(src_lane_index, broadcast, size)                                  \
    thread_lane_sync(thread_lane_ctx_.lane_index, src_lane_index, broadcast, size,       \
                     thread_lane_ctx_.arena, thread_lane_ctx_.barrier)
#define lane_shared(T) (T *)(thread_lane_ctx_.shared)

/////////////////////////////////
// Hashing

// TODO(nic): Optimize!
internal u32
hash_by_pointer(void *ptr, u64 size)
{
    u8 *p   = (u8 *)ptr;
    u32 key = 0;
    for (u64 i = 0; i < size; i++)
    {
        key += p[i];
        key += key << 10;
        key ^= key >> 6;
    }
    key += key << 3;
    key ^= key >> 11;
    key += key << 15;
    return key;
}

#define hash_struct(T, value)       hash_by_pointer(value, sizeof(T))
#define hash_array(T, value, count) hash_by_pointer(value, sizeof(T) * count)

/////////////////////////////////
// Sorting

typedef i32(SortCompare)(void *, void *);

internal inline u64
sort_quicksort_partition(void *items, u64 item_size, u64 low, u64 high, SortCompare cmp)
{
    void *pivot = (u8 *)items + item_size * high;

    u64 i = low;
    for (u64 j = low; j < high; j++)
    {
        if (cmp((u8 *)items + item_size * j, pivot) <= 0)
        {
            memory_swap((u8 *)items + item_size * i, (u8 *)items + item_size * j,
                        item_size);
            i++;
        }
    }
    memory_swap((u8 *)items + item_size * i, (u8 *)items + item_size * high, item_size);

    return i;
}

internal void
sort_quicksort(void *items, u64 item_size, u64 low, u64 high, SortCompare cmp)
{
    if (high <= low)
    {
        return;
    }
    u64 p = sort_quicksort_partition(items, item_size, low, high, cmp);
    if (p > 0)
    {
        sort_quicksort(items, item_size, low, p - 1, cmp);
    }
    sort_quicksort(items, item_size, p + 1, high, cmp);
}

#define quicksort(T, items, count, cmp)                                                  \
    sort_quicksort(items, sizeof(T), 0, MIN(count - 1, count), cmp)

#endif // BRAT_H
