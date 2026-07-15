#include "brat.h"
#include <math.h>
#include <immintrin.h>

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
// Flame
//
// NOTE(nic): See: https://flam3.com/flame_draves.pdf

typedef enum FlameFlags {
    FLAME_POST_SIN       = 1 << 0,
    FLAME_POST_CIRCULAR  = 1 << 1,
    FLAME_POST_SWIRL     = 1 << 2,
    FLAME_POST_HORSESHOE = 1 << 3,
    FLAME_POST_FISHEYE   = 1 << 4,
    FLAME_POST_EXP       = 1 << 5,
} FlameFlags;

#if 0

typedef struct Function Function;
struct Function
{
    __m512 a, b, c;
    __m512 d, e, f;
};

internal inline Function
flame_function(f32 a, f32 b, f32 c, f32 d, f32 e, f32 f)
{
    Function result = {0};
    result.a = _mm512_set1_ps(a);
    result.b = _mm512_set1_ps(b);
    result.c = _mm512_set1_ps(c);
    result.d = _mm512_set1_ps(d);
    result.e = _mm512_set1_ps(e);
    result.f = _mm512_set1_ps(f);
    return result;
}

internal inline Function
flame_function_identity(void)
{
    Function result = {0};
    result.a = _mm512_set1_ps(1.0f);
    result.e = _mm512_set1_ps(1.0f);
    return result;
}

internal inline Function
flame_function_translate(f32 x, f32 y)
{
    Function result = flame_function_identity();
    result.c = _mm512_set1_ps(x);
    result.f = _mm512_set1_ps(y);
    return result;
}

#define FUNCTION_COUNT 8
global Function functions[FUNCTION_COUNT];

internal inline void
flame_init_functions(void)
{
    functions[0] = flame_function( 0.8f, -0.4f,  0.2f, 0.4f,  0.8f,  0.1f); // rotate and scale
    functions[1] = flame_function( 0.8f, -0.4f,  0.2f, 0.4f,  0.8f,  0.1f); // rotate and scale
    functions[2] = flame_function( 0.8f, -0.4f,  0.2f, 0.4f,  0.8f,  0.1f); // rotate and scale
                                                                          
    functions[3] = flame_function(-0.5f,  0.6f,  0.7f, 0.6f,  0.5f, -0.3f); // reflect and rotate
    functions[4] = flame_function(-0.5f,  0.6f,  0.7f, 0.6f,  0.5f, -0.3f); // reflect and rotate
    functions[5] = flame_function(-0.5f,  0.6f,  0.7f, 0.6f,  0.5f, -0.3f); // reflect and rotate

    functions[6] = flame_function( 0.3f,  0.0f, -0.6f, 0.0f,  0.3f,  0.6f); // contract and translate
    functions[7] = flame_function( 0.3f,  0.0f, -0.6f, 0.0f,  0.3f,  0.6f); // contract and translate
}

global f32 colors[FUNCTION_COUNT][3] =
{
#if 1
    // reds
    {1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f},
    {0.86f, 0.08f, 0.24f},
    {0.86f, 0.08f, 0.24f},
    {0.86f, 0.08f, 0.24f},
    {0.55f, 0.0f, 0.0f},
    {0.55f, 0.0f, 0.0f},
#else
    {1.0f, 0.41f, 0.38f},

    // oranges
    {1.0f, 0.55f, 0.0f},
    {1.0f, 0.65f, 0.0f},
    {0.8f, 0.33f, 0.0f},

    // yellows
    {1.0f, 1.0f, 0.0f},
    {1.0f, 0.84f, 0.0f},
    {0.93f, 0.91f, 0.67f},

    // greens
    {0.0f, 1.0f, 0.0f},
    {0.0f, 0.5f, 0.0f},
    {0.13f, 0.55f, 0.13f},
    {0.6f, 0.8f, 0.2f},
    {0.0f, 0.39f, 0.0f},

    // cyans
    {0.0f, 1.0f, 1.0f},
    {0.0f, 0.81f, 0.82f},
    {0.28f, 0.82f, 0.8f},

    // blues
    {0.0f, 0.0f, 1.0f},
    {0.0f, 0.0f, 0.55f},
    {0.25f, 0.41f, 0.88f},
    {0.53f, 0.81f, 0.92f},
    {0.1f, 0.1f, 0.44f},

    // purples
    {0.5f, 0.0f, 0.5f},
    {0.58f, 0.0f, 0.83f},
    {0.54f, 0.17f, 0.89f},
    {0.85f, 0.44f, 0.84f},

    // pinks
    {1.0f, 0.75f, 0.8f},
    {1.0f, 0.41f, 0.71f},
    {1.0f, 0.08f, 0.58f},

    // browns
    {0.65f, 0.16f, 0.16f},
    {0.55f, 0.27f, 0.07f},
    {0.82f, 0.71f, 0.55f},

    // grays
    {1.0f, 1.0f, 1.0f},
    {0.83f, 0.83f, 0.83f},
    {0.5f, 0.5f, 0.5f},
    {0.25f, 0.25f, 0.25f},
    {0.0f, 0.0f, 0.0f},
#endif
};

internal inline __mmask16
flame_index(u64 width, u64 height, Rngx16 *rng, __m512 *x, __m512 *y,
            __m512 *c1, __m512 *c2, __m512 *c3, Function flame_final,
            FlameFlags flags, __m512i *index)
{
    __mmask16 result = 0;

    __m512 one             = _mm512_set1_ps(1.0f);

    __m512i random_u32     = rand_x16(rng);
    __m512i function_index = range_u32_0max(random_u32, FUNCTION_COUNT);


    // NOTE(nic): Load up all the function arguments for each lane.

    __m512 a, b, c, d, e, f;
    a = b = c = d = e = f = _mm512_setzero_ps();

    __m512 cr, cg, cb;
    cr = cg = cb = _mm512_setzero_ps();

    // NOTE(nic): This loop could be switched to _mm512_i32gather_ps, but it is
    // easier to write the functions/colors in aos form and the bottleneck is 
    // memory atm.
    for (u64 i = 0; i < FUNCTION_COUNT; i += 1)
    {
        __mmask16 mask = _mm512_cmpeq_epi32_mask(function_index, _mm512_set1_epi32(i));

        a = _mm512_mask_blend_ps(mask, a, functions[i].a);
        b = _mm512_mask_blend_ps(mask, b, functions[i].b);
        c = _mm512_mask_blend_ps(mask, c, functions[i].c);
        d = _mm512_mask_blend_ps(mask, d, functions[i].d);
        e = _mm512_mask_blend_ps(mask, e, functions[i].e);
        f = _mm512_mask_blend_ps(mask, f, functions[i].f);

        cr = _mm512_mask_blend_ps(mask, cr, _mm512_set1_ps(colors[i][0]));
        cg = _mm512_mask_blend_ps(mask, cg, _mm512_set1_ps(colors[i][1]));
        cb = _mm512_mask_blend_ps(mask, cb, _mm512_set1_ps(colors[i][2]));
    }


    // NOTE(nic): Coordinate transformations.
    __m512 ax = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(a, *x), _mm512_mul_ps(b, *y)), c);
    __m512 ay = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(d, *x), _mm512_mul_ps(e, *y)), f);
    *x        = ax;
    *y        = ay;


    // NOTE(nic): Post transformations.
    {
        if (flags & FLAME_POST_SIN)
        {
            // TODO(nic): sin doesn't exist!
            // *x = _mm512_sin_ps(*x);
            // *y = _mm512_sin_ps(*y);
        }

        if (flags & FLAME_POST_CIRCULAR)
        {
            __m512 r2     = _mm512_add_ps(_mm512_mul_ps(*x, *x), _mm512_mul_ps(*y, *y));
            __m512 inv_r2 = _mm512_rcp14_ps(r2);
            *x            = _mm512_mul_ps(inv_r2, *x);
            *y            = _mm512_mul_ps(inv_r2, *y);
        }
    }

    // NOTE(nic): Final transformation.
    Function ff = flame_final;
    __m512 fax  = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ff.a, ax), _mm512_mul_ps(ff.b, ay)), ff.c);
    __m512 fay  = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ff.d, ax), _mm512_mul_ps(ff.e, ay)), ff.f);



    // NOTE(nic): Compute indices and bounds check.
    {
        __m512 aspect  = _mm512_set1_ps((f32)height/(f32)width);
        __m512 xdiv    = _mm512_set1_ps(1.0f / 2.0f * (f32)width);
        __m512 ydiv    = _mm512_set1_ps(1.0f / 2.0f * (f32)height);

        __m512  fx    = _mm512_mul_ps(_mm512_fmadd_ps(fax, aspect, one), xdiv);
        __m512  fy    = _mm512_mul_ps(_mm512_add_ps  (fay,         one), ydiv);
        __m512i fpx   = _mm512_cvtps_epi32(fx);
        __m512i fpy   = _mm512_cvtps_epi32(fy);

        *index = _mm512_add_epi32(_mm512_mullo_epi32(fpy, _mm512_set1_epi32(width)), fpx);

        __m512i zero   = _mm512_set1_epi32(0);
        __mmask16 xge0 = ~_mm512_cmp_epi32_mask(fpx, zero, _MM_CMPINT_LT);
        __mmask16 yge0 = ~_mm512_cmp_epi32_mask(fpy, zero, _MM_CMPINT_LT);

        __m512i w      = _mm512_set1_epi32(width);
        __m512i h      = _mm512_set1_epi32(height);
        __mmask16 xltw = _mm512_cmp_epi32_mask(fpx, w, _MM_CMPINT_LT);
        __mmask16 ylth = _mm512_cmp_epi32_mask(fpy, h, _MM_CMPINT_LT);

        result = (xge0 & xltw) & (yge0 & ylth);
    }


    // NOTE(nic): Color transformations.
    __m512 half = _mm512_set1_ps(0.5f);
    *c1 = _mm512_mul_ps(_mm512_add_ps(*c1, cr), half);
    *c2 = _mm512_mul_ps(_mm512_add_ps(*c2, cg), half);
    *c3 = _mm512_mul_ps(_mm512_add_ps(*c3, cb), half);


    return result;
}

#if 1

internal inline void
flame(u64 width, u64 height, u64 iterations, u32 *histogram, 
      f32 *color_channels, Function flame_final, FlameFlags flags)
{
    if (lane_index() == 0) {
        flame_init_functions();
    }
    lane_sync();

    iterations /= 15 * lane_count();

    Rng rng1 = brat_rng(lane_index() * iterations);

    f32 xs[16] = {0};
    for (u64 i = 0; i < 16; i++)
    {
        xs[i] = brat_randf_range(&rng1, -1.0f, 1.0f);
    }

    f32 ys[16] = {0};
    for (u64 i = 0; i < 16; i++)
    {
        ys[i] = brat_randf_range(&rng1, -1.0f, 1.0f);
    }

    __m512 x  = _mm512_load_ps(xs);
    __m512 y  = _mm512_load_ps(ys);
    __m512 c1 = _mm512_setzero_ps();
    __m512 c2 = _mm512_setzero_ps();
    __m512 c3 = _mm512_setzero_ps();

    Rngx16 rng = rng_x16((brat_rand(&rng1)<<16)|brat_rand(&rng1));
    
    u64 iteration = 0;
    while (iterations--)
    {
        __m512i   index  = _mm512_setzero_epi32();
        __mmask16 inside = flame_index(width, height, &rng, &x, &y, &c1, &c2, &c3,
                                       flame_final, flags, &index);
        if (iteration >= 20)
        {
            u32 indices[16];
            _mm512_store_epi32(indices, index);

            f32 color[16*3];
            _mm512_store_ps(color, c1);
            _mm512_store_ps(color+16, c2);
            _mm512_store_ps(color+32, c3);

            for (u64 i = 0; i < 16; i++)
            {
                u32 index = indices[i];
                if (inside & (1<<i))
                {
                    histogram[index]          += 1;
                    color_channels[index*3]   += color[i];
                    color_channels[index*3+1] += color[16+i];
                    color_channels[index*3+2] += color[32+i];
                }
            }
        }
        iteration++;
    }
}

#else

typedef struct Samples Samples;
struct Samples
{
    u64 count;
    u32 *indices;
    f32 *r, *g, *b;
};


internal inline void
flame_block(u64 width, u64 height, u64 iterations, u32 *histogram, 
            f32 *color_channels, Function flame_final, FlameFlags flags,
            Samples samples, Arena *block_arena, u64 seed)
{
    iterations /= 15 * lane_count();

    u64 sample_bytes = (sizeof(u32) + sizeof(f32)*3)*iterations*16;
    u64 bins         = MAX(1, sample_bytes / KB(4));

    // NOTE(nic): Fill samples.
    {
        Rng rng1 = brat_rng(lane_index() * iterations * seed);

        __attribute__((aligned(64)))
        f32 xs[16] = {0};
        for (u64 i = 0; i < 16; i++)
        {
            xs[i] = brat_randf_range(&rng1, -1.0f, 1.0f);
        }

        __attribute__((aligned(64)))
        f32 ys[16] = {0};
        for (u64 i = 0; i < 16; i++)
        {
            ys[i] = brat_randf_range(&rng1, -1.0f, 1.0f);
        }

        __m512 x  = _mm512_load_ps(xs);
        __m512 y  = _mm512_load_ps(ys);
        __m512 c1 = _mm512_setzero_ps();
        __m512 c2 = _mm512_setzero_ps();
        __m512 c3 = _mm512_setzero_ps();

        Rngx16 rng = rng_x16((brat_rand(&rng1)<<16)|brat_rand(&rng1));

        samples.indices = push_array(block_arena, u32, iterations*16);
        samples.r       = push_array(block_arena, f32, iterations*16);
        samples.g       = push_array(block_arena, f32, iterations*16);
        samples.b       = push_array(block_arena, f32, iterations*16);
        
        u64 iteration = 0;
        while (iterations--)
        {
            __m512i   index  = _mm512_setzero_epi32();
            __mmask16 inside = flame_index(width, height, &rng, &x, &y, &c1, &c2, &c3,
                                           flame_final, flags, &index);
            if (iteration >= 20)
            {
                u64 count = samples.count;
                _mm512_mask_compressstoreu_epi32(samples.indices+count, inside, index);
                _mm512_mask_compressstoreu_ps(   samples.r      +count, inside, c1);
                _mm512_mask_compressstoreu_ps(   samples.g      +count, inside, c2);
                _mm512_mask_compressstoreu_ps(   samples.b      +count, inside, c3);
                samples.count += _mm_popcnt_u32(inside);
            }
            iteration++;
        }

    }

    Samples *buckets;
    u64 pixels_per_bin = width * height / bins;
    u64 *counts        = push_array_zero(block_arena, u64, bins);

    // NOTE(nic): Count samples.
    {
        for (u64 i = 0; i < samples.count; i++)
        {
            counts[samples.indices[i] / pixels_per_bin]++;
        }
    }


    // NOTE(nic): Bucket samples.
    {
        buckets = push_array(block_arena, Samples, bins);

        for (u64 b = 0; b < bins; b++)
        {
            Samples *bucket  = &buckets[b];
            bucket->count   = 0;
            bucket->indices = push_array(block_arena, u32, counts[b]);
            bucket->r       = push_array(block_arena, f32, counts[b]);
            bucket->g       = push_array(block_arena, f32, counts[b]);
            bucket->b       = push_array(block_arena, f32, counts[b]);
        }

        for (u64 i = 0; i < samples.count; i++)
        {
            Samples *bucket = &buckets[samples.indices[i] / pixels_per_bin];
            u64 index      = bucket->count++;
            bucket->indices[index] = samples.indices[i];
            bucket->r[index]       = samples.r[i];
            bucket->g[index]       = samples.g[i];
            bucket->b[index]       = samples.b[i];
        }
    }

    // NOTE(nic): Fill histogram.
    {
        for (u64 b = 0; b < bins; b++)
        {
            Samples *bucket = &buckets[b];
            for (u64 i = 0; i < bucket->count; i++)
            {
                u64 index = bucket->indices[i];
                histogram[index]          += 1;
                color_channels[index*3]   += bucket->r[i];
                color_channels[index*3+1] += bucket->g[i];
                color_channels[index*3+2] += bucket->b[i];
            }
        }
    }
}

internal inline void
flame(u64 width, u64 height, u64 iterations, u32 *histogram, 
      f32 *color_channels, Function flame_final, FlameFlags flags)
{
    if (lane_index() == 0) {
        flame_init_functions();
    }
    lane_sync();

    u64 block = 100000;
    Arena block_arena = arena_allocate(GB(64));
    while (iterations) 
    {
        u64 block_iterations = block;
        if (iterations > block)
        {
            iterations -= block;
        }
        else
        {
            block_iterations = iterations;
            iterations = 0;
        }
        Samples samples = {0};
        flame_block(width, height, block_iterations, histogram, 
                color_channels, flame_final, flags,
                samples, &block_arena, iterations);
        arena_clear(&block_arena);
    }
}

#endif

#else

typedef struct Function Function;
struct Function
{
    f32 a, b, c;
    f32 d, e, f;
    f32 w;
};

internal inline Function
flame_function_identity(void)
{
    Function result = {0};
    result.a = 1.0f;
    result.e = 1.0f;
    return result;
}

internal inline Function
flame_function_translate(f32 x, f32 y)
{
    Function result = flame_function_identity();
    result.c = x;
    result.f = y;
    return result;
}

#define FUNCTION_COUNT 3
global Function functions[FUNCTION_COUNT] = 
{
    // { 0.8f, -0.4f,  0.2f, 0.4f,  0.8f,  0.1f, 1.0f }, // rotate and scale
    // { -0.5f,  0.6f,  0.7f, 0.6f,  0.5f, -0.3f, 1.0f },  // reflect and rotate
    // {  0.3f,  0.0f, -0.6f, 0.0f,  0.3f,  0.6f, 0.5f },  // contract and translate

    { 0.8f, -0.4f,  -0.2f, 0.4f,  -0.8f,  0.1f, 1.0f }, // rotate and scale
    { -0.5f,  0.6f,  0.7f, 0.6f,  0.5f, -0.3f, 1.0f },  // reflect and rotate
    {  0.3f,  0.0f, -0.3f, 0.0f,  0.3f,  0.6f, 0.25f },  // contract and translate
};
global f32 colors[3][FUNCTION_COUNT] =
{
    // purp
    // {0.5f, 0.0f, 0.5f},
    // {0.58f, 0.0f, 0.83f},
    // {0.55f, 0.0f, 0.0f},

    // red
    // {0.0f, 0.0f, 1.0f},
    // {0.0f, 0.0f, 0.55f},
    // {0.25f, 0.41f, 0.88f},

    {0.83f, 0.83f, 0.83f},
    {0.5f, 0.5f, 0.5f},
    {0.25f, 0.25f, 0.25f},
#if 0
    // reds
    {1.0f, 0.0f, 0.0f},
    {0.86f, 0.08f, 0.24f},
    {0.55f, 0.0f, 0.0f},
    {1.0f, 0.41f, 0.38f},

    // oranges
    {1.0f, 0.55f, 0.0f},
    {1.0f, 0.65f, 0.0f},
    {0.8f, 0.33f, 0.0f},

    // yellows
    {1.0f, 1.0f, 0.0f},
    {1.0f, 0.84f, 0.0f},
    {0.93f, 0.91f, 0.67f},

    // greens
    {0.0f, 1.0f, 0.0f},
    {0.0f, 0.5f, 0.0f},
    {0.13f, 0.55f, 0.13f},
    {0.6f, 0.8f, 0.2f},
    {0.0f, 0.39f, 0.0f},

    // cyans
    {0.0f, 1.0f, 1.0f},
    {0.0f, 0.81f, 0.82f},
    {0.28f, 0.82f, 0.8f},

    // blues
    {0.0f, 0.0f, 1.0f},
    {0.0f, 0.0f, 0.55f},
    {0.25f, 0.41f, 0.88f},
    {0.53f, 0.81f, 0.92f},
    {0.1f, 0.1f, 0.44f},

    // purples
    {0.5f, 0.0f, 0.5f},
    {0.58f, 0.0f, 0.83f},
    {0.54f, 0.17f, 0.89f},
    {0.85f, 0.44f, 0.84f},

    // pinks
    {1.0f, 0.75f, 0.8f},
    {1.0f, 0.41f, 0.71f},
    {1.0f, 0.08f, 0.58f},

    // browns
    {0.65f, 0.16f, 0.16f},
    {0.55f, 0.27f, 0.07f},
    {0.82f, 0.71f, 0.55f},

    // grays
    {1.0f, 1.0f, 1.0f},
    {0.83f, 0.83f, 0.83f},
    {0.5f, 0.5f, 0.5f},
    {0.25f, 0.25f, 0.25f},
    {0.0f, 0.0f, 0.0f},
#endif
};

internal inline u64
flame_rand_function_weighted(Rng *rng)
{
    f32 weight = 0.0f;
    for (u64 i = 0; i < FUNCTION_COUNT; i++)
    {
        weight += functions[i].w;
    }

    f32 sample = brat_randf_range(rng, 0.0f, weight);
    u64 result = 0;
    for (; result < FUNCTION_COUNT-1; result++)
    {
        if (sample < functions[result].w)
        {
            break;
        }
        sample -= functions[result].w;
    }

    return result;
}

internal inline b32
flame_index(u64 width, u64 height, Rng *rng, f32 *x, f32 *y, 
            Function flame_final, f32 *color, FlameFlags flags, 
            u64 *index)
{
    b32 result = false;

    u64 function_index = flame_rand_function_weighted(rng);
    Function f = functions[function_index];
    f32 *c     = colors   [function_index];

    // NOTE(nic): Coordinate transformations.
    f32 ax  = f.a * *x + f.b * *y + f.c;
    f32 ay  = f.d * *x + f.e * *y + f.f;
    *x      = ax;
    *y      = ay;

    if (flags & FLAME_POST_SIN)
    {
        *x = sinf(*x);
        *y = sinf(*y);
    }

    if (flags & FLAME_POST_CIRCULAR)
    {
        f32 r2 = *x * *x + *y * *y;
        *x = 1.0f / r2 * *x;
        *y = 1.0f / r2 * *y;
    }

    if (flags & FLAME_POST_SWIRL)
    {
        f32 r2 = *x * *x + *y * *y;
        *x = *x * sinf(r2) - *y * cosf(r2);
        *y = *x * cosf(r2) + *y * sinf(r2);
    }

    if (flags & FLAME_POST_HORSESHOE)
    {
        f32 r2 = *x * *x + *y * *y;
        f32 r  = sqrtf(r2);
        *x = 1.0 / r * (*x - *y) * (*x + *y);
        *y = 1.0 / r * 2.0f * *x * *y;
    }

    if (flags & FLAME_POST_FISHEYE)
    {
        f32 r2 = *x * *x + *y * *y;
        f32 r  = sqrtf(r2);
        *x = 2.0f / (r + 1.0f) * *y;
        *y = 2.0f / (r + 1.0f) * *x;
    }

    if (flags & FLAME_POST_EXP)
    {
        *x = expf(*x - 1.0f) * cosf(3.1415f * *y);
        *y = expf(*x - 1.0f) * sinf(3.1415f * *y);
    }

    f       = flame_final;
    f32 fax = f.a * ax + f.b * ay + f.c;
    f32 fay = f.d * ax + f.e * ay + f.f;

    f32 aspect = (f32)height/(f32)width;
    i64 px     = (i64)((fax * aspect + 1.0f) / 2.0f * (f32)width);
    i64 py     = (i64)((fay          + 1.0f) / 2.0f * (f32)height);

    if (0 <= px && px < (i64)width && 0 <= py && py < (i64)height)
    {
        *index = (u64)py * width + (u64)px;
        result = true;
    }

    // NOTE(nic): Color transformations.
    color[0] = (color[0] + c[0]) * 0.5f;
    color[1] = (color[1] + c[1]) * 0.5f;
    color[2] = (color[2] + c[2]) * 0.5f;

    return result;
}

internal inline void
flame(u64 width, u64 height, u64 iterations, u32 *histogram, 
      f32 *color_channels, Function flame_final, FlameFlags flags)
{
    iterations /= lane_count();

    Rng rng  = brat_rng(lane_index() * iterations);
    f32 x    = brat_randf_range(&rng, -1.0f, 1.0f);
    f32 y    = brat_randf_range(&rng, -1.0f, 1.0f);
    f32 c[3] = {0};
    
    u64 i = 0;
    while (iterations--)
    {
        u64 index;
        if (flame_index(width, height, &rng, &x, &y, flame_final, c, flags, &index))
        {
            if (i >= 20)
            {
                histogram[index] += 1;
                color_channels[index*3]   += c[0];
                color_channels[index*3+1] += c[1];
                color_channels[index*3+2] += c[2];
            }
        }
        i++;
    }
}
#endif

/////////////////////////////////
// Sierpinskis Gasket
//
// NOTE(nic): See: https://flam3.com/flame_draves.pdf

internal inline b32
sierpinskis_gasket_index(u64 width, u64 height, f32 *x, f32 *y, u64 f, u64 *index)
{
    b32 result = false;

    i64 px, py;
    f32 aspect = (f32)height/(f32)width;
    switch (f)
    {
        case 0: 
        {
            px = (i64)((f32)width*aspect*(*x/2.0f));
            py = (i64)((f32)height*(*y/2.0f));
        } break;
        case 1: 
        {
            px = (i64)((f32)width*aspect*((*x+1.0f)/2.0f));
            py = (i64)((f32)height*(*y/2.0f));
        } break;
        case 2: 
        {
            px = (i64)((f32)width*aspect*(*x/2.0f));
            py = (i64)((f32)height*((*y+1.0f)/2.0f));
        } break;
    }

    if (0.0f <= px && (i64)px < (i64)width && 0.0f <= py && (i64)py < (i64)height)
    {
        *index = (u64)py * width + (u64)px;
        result = true;
    }
    *x = px/((f32)width*aspect);
    *y = py/(f32)height;

    return result;
}

internal inline void
sierpinskis_gasket(u64 width, u64 height, u64 iterations, u32 *histogram)
{
    if (lane_index() == 0) {
        Rng rng = brat_rng(iterations);
        f32 x = 0.5f;
        f32 y = 0.5f;
        
        for (u64 i = 0; i < iterations; i++)
        {
            u64 index;
            u64 f = (u64)brat_rand_range(&rng, 0, 3);
            if (sierpinskis_gasket_index(width, height, &x, &y, f, &index))
            {
                if (i >= 20)
                {
                    histogram[index] += 1;
                }
            }
        }
    }
}

/////////////////////////////////
// Buddhabrot
//
// NOTE(nic): SIMD, parallel buddhabrot (and friends) renderer. Uses SIMD vectors
// to check if an orbit is valid before rendering. The rendering is not vectorized
// because it is a relatively trivial operation.

#include "orbits.h"

#define BUDDHABROT_RADIUS_SQUARED 100

typedef enum BuddhabrotFlags
{
    BUDDHABROT_FIND_ORBITS   = 1 << 0,
    BUDDHABROT_RENDER_ORBITS = 1 << 1,

    BUDDHABROT_ANTI          = 1 << 2,

    // NOTE(nic): Function to iterate.
    BUDDHABROT_BUDDHABROT    = 1 << 3,
    BUDDHABROT_QUADCORN      = 1 << 4,
    BUDDHABROT_QUAD_SPIRAL   = 1 << 5,
    BUDDHABROT_BURNING_SHIP  = 1 << 6,
} BuddhabrotFlags;

internal inline __mmask16
mandelbrot_bulb_check_x16(__m512 x, __m512 y)
{
    // f32 q = (z.x - 0.25f) * (z.x - 0.25f) + z.y * z.y;
    __m512 quater       = _mm512_set1_ps(0.25f);
    __m512 qx           = _mm512_sub_ps(x, quater);
    __m512 qx2          = _mm512_mul_ps(qx, qx);
    __m512 q            = _mm512_fmadd_ps(y, y, qx2);

    // b32 main_cardiod = (q * (q + (z.x - 0.25f))) < (z.y * z.y / 4.0f);
    __m512 mcr          = _mm512_mul_ps(_mm512_mul_ps(y, y), _mm512_set1_ps(1.0f / 4.0f));
    __m512 mc           = _mm512_mul_ps(q, _mm512_add_ps(q, qx));
    __mmask16 mc_mask   = _mm512_cmp_ps_mask(mc, mcr, _CMP_LT_OQ);

    // b32 period_two = ((z.x + 1.0f)*(z.x + 1.0f) + z.y*z.y) <= 0.0625;
    __m512 ptx          = _mm512_sub_ps(x, _mm512_set1_ps(-1.0f));
    __m512 ptx2         = _mm512_mul_ps(ptx, ptx);
    __m512 ptr          = _mm512_add_ps(ptx2, _mm512_mul_ps(y, y));
    __mmask16 pt_mask   = _mm512_cmp_ps_mask(ptr, _mm512_set1_ps(0.0625), _CMP_LT_OQ);

    return mc_mask | pt_mask;
}

// TODO(nic): I don't like having two implementations of these functions, it 
// would be better to make the rener function wide.
internal inline void
buddhabrot_function_x16(BuddhabrotFlags flags, __m512 *zx, __m512 *zy, 
                        __m512 cx, __m512 cy, __m512 rx, __m512 ry)
{
    cx16 result = {0};
    cx16 z = {*zx, *zy};
    cx16 c = {cx, cy};
    cx16 r = {rx, ry};

    if (flags & BUDDHABROT_BUDDHABROT)
    {
        result = cadd_x16(cmul_x16(z, z), c);
    }

    if (flags & BUDDHABROT_QUADCORN)
    {
        result = cadd_x16(cmul_x16(cmul_x16(cconj_x16(z), cconj_x16(z)), cconj_x16(z)), c);
    }

    if (flags & BUDDHABROT_QUAD_SPIRAL)
    {
        cx16 z3 = cmul_x16(cmul_x16(cconj_x16(z), cconj_x16(z)), cconj_x16(z));
        result  = cadd_x16(cadd_x16(z3, cmul_x16(r, z)), c);
    }

    if (flags & BUDDHABROT_BURNING_SHIP)
    {
        cx16 zabs = cabs_x16(z);
        result = cadd_x16(cmul_x16(zabs, zabs), c);
    }

    *zx = result.x;
    *zy = result.y;
}

// NOTE(nic): I found these functions defined here:
// https://github.com/donghaoren/buddhabrot-renderer/blob/master/src/fractal.ts
internal inline cx
buddhabrot_function(BuddhabrotFlags flags, cx z, cx c, cx r)
{
    cx result = {0};

    if (flags & BUDDHABROT_BUDDHABROT)
    {
        result = cadd(cmul(z, z), c);
    }

    if (flags & BUDDHABROT_QUADCORN)
    {
        // conj(z)^3 + c
        result = cadd(cmul(cmul(cconj(z), cconj(z)), cconj(z)), c);
    }

    if (flags & BUDDHABROT_QUAD_SPIRAL)
    {
        // conj(z)^3 + r * z + c
        cx z3  = cmul(cmul(cconj(z), cconj(z)), cconj(z));
        result = cadd(cadd(z3, cmul(r, z)), c);
    }

    if (flags & BUDDHABROT_BURNING_SHIP)
    {
        cx zabs = ccabs(z);
        result = cadd(cmul(zabs, zabs), c);
    }

    return result;
}

internal inline void
buddhabrot_render(u64 width, u64 height, u64 iterations, cx z, cx c, cx r, u32 *histogram, BuddhabrotFlags flags)
{
    f32 aspect = (f32)width/(f32)height;
    for (u64 i = 0; i < iterations; i++)
    {
        if (cmag_squared(z) > BUDDHABROT_RADIUS_SQUARED)
        {
            break;
        }
        z = buddhabrot_function(flags, z, c, r);
        i64 px = (z.x/aspect+1.0f)/2.0f*(f32)width;
        i64 py = (z.y       +1.0f)/2.0f*(f32)height;
        if (0 <= px && px < (i64)width && 0 <= py && py < (i64)height)
        {
            __atomic_add_fetch(&histogram[py * width + px], 1, __ATOMIC_RELAXED);
        }
    }
}

internal inline __mmask16
buddhabrot_refill_lanes_x16(BuddhabrotFlags flags, Rngx16 *rng, __mmask16 refill, f32 a,
                            __m512 *ccx, __m512 *ccy, __m512 *zx, __m512 *zy, __m512i *iter)
{
    __mmask16 result = 0;

    __m512 aspect       = _mm512_set1_ps(a);
    __m512 divisor      = _mm512_set1_ps(0x1.0p-32f);
    __m512 two          = _mm512_set1_ps(2.0f);
    __m512 negative_one = _mm512_set1_ps(-1.0f);
 
    // NOTE(nic): Fill in the new lanes with random positions.
    __mmask16 need = refill;
    while (need)
    {
        // NOTE(nic): Seems like a pretty big waste to rip the wide rng here
        // when (I imagine) most refills are for only 1 or 2 lanes.
        __m512i xr  = rand_x16(rng);
        __m512i yr  = rand_x16(rng);
        __m512  ncx = _mm512_mul_ps(_mm512_cvtepu32_ps(xr), divisor);
        __m512  ncy = _mm512_mul_ps(_mm512_cvtepu32_ps(yr), divisor);
 
        ncx = _mm512_mul_ps(_mm512_fmadd_ps(ncx, two, negative_one), aspect);
        ncy =               _mm512_fmadd_ps(ncy, two, negative_one);
 
        *ccx = _mm512_mask_blend_ps(need, *ccx, ncx);
        *ccy = _mm512_mask_blend_ps(need, *ccy, ncy);
 
        need = 0;
        if ((flags & BUDDHABROT_BUDDHABROT) && !(flags & BUDDHABROT_ANTI))
        {
            need = refill & mandelbrot_bulb_check_x16(*ccx, *ccy);
        }
        if (flags & BUDDHABROT_ANTI)
        {
            result = mandelbrot_bulb_check_x16(*ccx, *ccy);
        }
    }
 
    // NOTE(nic): Zero out the z and iterations for new lanes.
    *zx   = _mm512_mask_blend_ps(refill, *zx, _mm512_setzero_ps());
    *zy   = _mm512_mask_blend_ps(refill, *zy, _mm512_setzero_ps());
    *iter = _mm512_mask_blend_epi32(refill, *iter, _mm512_setzero_si512());

    return result;
}

// NOTE(nic): This algorithm randomly samples the complex plane to find orbits
// that have iterations beyond a certain threshold. To make this not unbearably
// slow, 16 orbits per thread are iterated in parallel and any invalid orbit
// is immediately replaced. This means all 16 lanes are always doing useful work.
//
// When min_iterations is 0, this just behaves like a normal buddhabrot renderer.
internal inline void
buddhabrot_find_long_orbits(u64 width, u64 height, u64 samples, u64 iterations, 
                            u64 min_iterations, u32 *histogram, cx r, BuddhabrotFlags flags)
{
    ALWAYS_ASSERT(iterations < (1ull << 32));

    Rngx16  rng = rng_x16(lane_index() * samples);
    f32     a   = (f32)width/(f32)height;
 
    __m512  r2  = _mm512_set1_ps(BUDDHABROT_RADIUS_SQUARED);
    __m512i one = _mm512_set1_epi32(1);
    __m512i mi  = _mm512_set1_epi32((u32)min_iterations);
    __m512i cap = _mm512_set1_epi32((u32)iterations); 
  
    __m512 ccx, ccy, zx, zy;
    ccx = ccy = zx = zy = _mm512_setzero_ps();
    __m512i iter = _mm512_setzero_si512();

    __m512 rx = _mm512_set1_ps(r.x);
    __m512 ry = _mm512_set1_ps(r.y);
 
    __mmask16 bulb_mask = buddhabrot_refill_lanes_x16(flags, &rng, 0xffff, a, &ccx, 
                                                    &ccy, &zx, &zy, &iter);
 
    u64 task = 0;
    u64 *task_ptr = &task;
    lane_broadcast(0, &task_ptr, sizeof(task_ptr));
    for (;;)
    {
        __m512 zx2 = _mm512_mul_ps(zx, zx);
        __m512 zy2 = _mm512_mul_ps(zy, zy);
        __m512 mag = _mm512_add_ps(zx2, zy2);
 
        __mmask16 escaped  = ~_mm512_cmp_ps_mask(mag, r2, _CMP_LT_OQ);
        __mmask16 exceeded = ~_mm512_cmp_epu32_mask(iter, cap, _MM_CMPINT_LT);
        __mmask16 finished = escaped | exceeded;
 
        if (finished)
        {
            __mmask16 long_orbit = ~_mm512_cmp_epu32_mask(iter, mi, _MM_CMPINT_LT);
            __mmask16 valid_mask;
            if (flags & BUDDHABROT_ANTI)
            {
                valid_mask = bulb_mask | (~escaped & exceeded);
            }
            else
            {
                valid_mask = escaped & long_orbit;
            }
 
            if (valid_mask)
            {
                f32 xs[16];
                f32 ys[16];
                u32 is[16];
 
                _mm512_mask_compressstoreu_ps(xs, valid_mask, ccx);
                _mm512_mask_compressstoreu_ps(ys, valid_mask, ccy);
                _mm512_mask_compressstoreu_epi32(is, valid_mask, iter);
                u64 valid = _mm_popcnt_u32(valid_mask);
 
                u64 base = __atomic_fetch_add(task_ptr, valid, __ATOMIC_RELAXED);
                for (u64 k = 0; k < valid; k++)
                {
                    u64 s = base + k;
                    if (s >= samples)
                    {
                        break;
                    }
 
                    if (samples < 512)
                    {
                        LOG("{ %f, %f }, // i = %u, s = %lu/%lu\n", xs[k], ys[k], is[k], s, samples);
                    }
 
                    cx z = {0};
                    cx c = {xs[k], ys[k]};
                    buddhabrot_render(width, height, iterations, z, c, r, histogram, flags);
                }
            }
 
            if (__atomic_load_n(task_ptr, __ATOMIC_RELAXED) >= samples)
            {
                break;
            }
 
            buddhabrot_refill_lanes_x16(flags, &rng, finished, a, &ccx, &ccy, &zx, &zy, &iter);
        }
 
        buddhabrot_function_x16(flags, &zx, &zy, ccx, ccy, rx, ry);
        iter = _mm512_add_epi32(iter, one);
    }
    lane_sync();
}

internal inline void
buddhabrot_render_long_orbits(u64 width, u64 height, u64 iterations, cx *orbits, 
                              u64 orbit_count, u32 *histogram, cx r, BuddhabrotFlags flags)
{
    u64 task = 0;
    u64 *task_ptr = &task;
    lane_broadcast(0, &task_ptr, sizeof(task_ptr));
    for (;;)
    {
        u64 index = __atomic_add_fetch(task_ptr, 1, __ATOMIC_RELAXED)-1;
        if (index >= orbit_count)
        {
            break;
        }
        cx z = {0};
        cx c = orbits[index];
        buddhabrot_render(width, height, iterations, z, c, r, histogram, flags);
    }
    lane_sync();
}

internal inline void
buddhabrot(u64 width, u64 height, u64 samples, u64 iterations, u64 min_iterations, 
           u32 *histogram, cx r, BuddhabrotFlags flags)
{
    if (flags & BUDDHABROT_FIND_ORBITS)
    {
        buddhabrot_find_long_orbits(width, height, samples, iterations, 
                                    min_iterations, histogram, r, flags);
    }

    if (flags & BUDDHABROT_RENDER_ORBITS)
    {
        cx *orbits;
        u64 orbit_count;

        if (flags & BUDDHABROT_BUDDHABROT)
        {
            orbits      = buddhabrot_long_orbits;
            orbit_count = sizeof(buddhabrot_long_orbits)/sizeof(buddhabrot_long_orbits[0]);
        }

        if (flags & BUDDHABROT_QUADCORN)
        {
            orbits      = quadcorn_long_orbits;
            orbit_count = sizeof(quadcorn_long_orbits)/sizeof(quadcorn_long_orbits[0]);
        }

        buddhabrot_render_long_orbits(width, height, iterations, orbits, orbit_count, 
                                      histogram, r, flags);
    }
}

/////////////////////////////////
// Mandelbrot
//
// NOTE(nic): SIMD, parallel implementation of the naive mandelbrot algorithm
// with a simple main cardioid and secondary bulb check. You can find all of
// this information and pseudocode on the wikipedia page.

internal inline void
mandelbrot(u64 width, u64 height, u64 iterations, u32 *histogram)
{
    ALWAYS_ASSERT((width  % 16) == 0);
    ALWAYS_ASSERT((height % 16) == 0);

    f32 aspect     = (f32)width/(f32)height;
    f32 radius     = 1000.0f;

    f32 cx    = -0.13856524454488f;
    f32 cy    = -0.64935990748190f;
    f32 zoom  = 0.00045f;

    u64 task = 0;
    u64 *task_ptr = &task;
    lane_broadcast(0, &task_ptr, sizeof(task_ptr));
    for (;;)
    {
        u64 index = __atomic_add_fetch(task_ptr, 16, __ATOMIC_RELAXED)-16;
        if (index >= width * height)
        {
            break;
        }

        u64 py = index / width;
        u64 px = index % width;

        __m512i m512_1      = _mm512_set1_epi32(1);
        __m512 m512_2       = _mm512_set1_ps(2.0f);

        __m512 m512_px      = _mm512_set_ps(
                                     px + 15, px + 14, px + 13, px + 12,
                                     px + 11, px + 10, px +  9, px +  8,
                                     px +  7, px +  6, px +  5, px +  4,
                                     px +  3, px +  2, px +  1, px +  0);
        __m512 m512_n1      = _mm512_set1_ps(-1.0f);
        __m512 w            = _mm512_set1_ps(2.0f / (f32)width);
        __m512 x_pre_aspect = _mm512_fmadd_ps(m512_px, w, m512_n1);
        __m512 x            = _mm512_mul_ps(x_pre_aspect, _mm512_set1_ps(aspect));
        x                   = _mm512_fmadd_ps(x, _mm512_set1_ps(zoom), _mm512_set1_ps(cx));
        __m512 y            = _mm512_set1_ps(((f32)py/(f32)height*2.0f-1.0f)*zoom+cy);

        __m512 zx           = _mm512_setzero_ps();
        __m512 zy           = _mm512_setzero_ps();
        __m512i i           = _mm512_setzero_si512();
        __m512 r2           = _mm512_set1_ps(radius * radius);

        __mmask16 cardioid_test = mandelbrot_bulb_check_x16(x, y);

        __mmask16 unescaped = 0;
        for (u64 iteration = 0; iteration < iterations; iteration++)
        {
            __m512 zx2 = _mm512_mul_ps(zx, zx);
            __m512 zy2 = _mm512_mul_ps(zy, zy);
            __m512 mag = _mm512_add_ps(zx2, zy2);

            unescaped = _mm512_cmp_ps_mask(mag, r2, _CMP_LT_OQ);
            if ((~cardioid_test & unescaped) == 0)
            {
                break;
            }

            zy = _mm512_fmadd_ps(_mm512_mul_ps(m512_2, zx), zy, y);
            zx = _mm512_add_ps(_mm512_sub_ps(zx2, zy2), x);

            i  = _mm512_mask_add_epi32(i, (~cardioid_test & unescaped), i, m512_1);
        }

        __m512i result = _mm512_maskz_mov_epi32(~(~cardioid_test & unescaped), i);
        _mm512_storeu_epi32(&histogram[index], result);
    }
    lane_sync();
}

/////////////////////////////////
// Computation
// 
// NOTE(nic): Basic infastructure to launch threads, compute, render, and
// output the different fractals.

typedef enum FractalFlags {
    FRACTAL_MANDELBROT = 1 << 0,
    FRACTAL_BUDDHABROT = 1 << 1,
    FRACTAL_SIERPINSKI = 1 << 2,
    FRACTAL_FLAME      = 1 << 3,
} FractalFlags;

typedef enum TransferFlags {
    TRANSFER_EXP            = 1 << 0,
    TRANSFER_LOG            = 1 << 1,
    TRANSFER_COLOR_CHANNELS = 1 << 2,
} TransferFlags;


typedef struct Fractal Fractal;
struct Fractal
{
    u64 width, height;
    u64 iterations;
    u64 samples;
    FractalFlags fractal;

    f32 factor;
    f32 overexposure;
    TransferFlags transfer;

    Function   flame_final;
    FlameFlags flame;

    BuddhabrotFlags buddhabrot;
    u64 min_iterations;
    cx r;

    char *path;
    u32 * histogram;
    f32 * color_channels;
};

void
lane_compute_fractal(void)
{
    Fractal *f = lane_shared(Fractal);

    if (f->fractal & FRACTAL_MANDELBROT)
    {
        mandelbrot(f->width, f->height, f->iterations, f->histogram);
    }

    if (f->fractal & FRACTAL_BUDDHABROT)
    {
        buddhabrot(f->width, f->height, f->samples, f->iterations, 
                   f->min_iterations, f->histogram, f->r, f->buddhabrot);
    }

    if (f->fractal & FRACTAL_SIERPINSKI)
    {
        sierpinskis_gasket(f->width, f->height, f->iterations, f->histogram);
    }

    if (f->fractal & FRACTAL_FLAME)
    {
        flame(f->width, f->height, f->iterations, f->histogram, 
              f->color_channels, f->flame_final, f->flame);
    }
}

internal inline f32
transfer_function(Fractal *f, f32 x)
{
    f32 result = x;
    if (f->transfer & TRANSFER_EXP)
    {
        result = 1.0f - expf(-f->factor*x);
    }
    if (f->transfer & TRANSFER_LOG)
    {
        result = logf(f->factor * x + 1.0f);
    }
    return result;
}

void
lane_apply_transfer_function(void)
{
    Scratch scratch = arena_get_scratch(0);

    Fractal *f = lane_shared(Fractal);
    LaneRange range = thread_lane_range(lane_index(), lane_count(), f->width * f->height);

    // NOTE(nic): Compute the max sample.
    u32 m = 0;
    {
        u32 *max;
        if (lane_index() == 0)
        {
            max = push_array(scratch.arena, u32, lane_count());
        }
        lane_broadcast(0, &max, sizeof(max));

        for (u64 i = range.start; i < range.end; i++)
        {
            max[lane_index()] = MAX(max[lane_index()], f->histogram[i]);
        }
        lane_sync();

        if (lane_index() == 0)
        {
            for (u64 i = 0; i < 256; i++)
            {
                m = MAX(m, max[i]);
            }
        }
        lane_broadcast(0, &m, sizeof(m));
    }

    // NOTE(nic): Apply the transfer function.
    f32 d = 1.0f / transfer_function(f, m);
    for (u64 i = range.start; i < range.end; i++)
    {
        f32 x  = (f32)f->histogram[i];
        f32 s  = transfer_function(f, x) * 255.0f * f->overexposure * d;
        if (f->transfer & TRANSFER_COLOR_CHANNELS)
        {
            u32 r = (u32)CLAMP(f->color_channels[i*3]*s,   0.0f, 255.0f);         
            u32 g = (u32)CLAMP(f->color_channels[i*3+1]*s, 0.0f, 255.0f);         
            u32 b = (u32)CLAMP(f->color_channels[i*3+2]*s, 0.0f, 255.0f);         
            f->histogram[i] = 0xff000000|(r<<16)|(g<<8)|b;
        }
        else
        {
            u32 l = CLAMP(s, 0.0f, 255.0f);
            f->histogram[i] = 0xff000000|(l<<16)|(l<<8)|l;
        }
    }

    arena_release_scratch(scratch);
    lane_sync();
}

void lane_write_image(void)
{
    Fractal *f = lane_shared(Fractal);
    LaneRange range = thread_lane_range(lane_index(), lane_count(), f->width * f->height);

    u64 header_size = 0;
    if (lane_index() == 0)
    {
        i32 fd = open(f->path, O_CREAT | O_TRUNC | O_RDWR, 0644);
        ALWAYS_ASSERT(fd >= 0);

        Scratch scratch = arena_get_scratch(0);
        void *ptr = (u8*)scratch.arena->base + scratch.arena->offset;
        header_size = (u64)sprintf(ptr, 
                "P7\nWIDTH %lu\nHEIGHT %lu\nDEPTH 4\nMAXVAL 255\n"
                "TUPLTYPE RGB_ALPHA\nENDHDR\n", 
                f->width, f->height);
        ALWAYS_ASSERT(write(fd, ptr, header_size) == (i64)header_size);
        arena_release_scratch(scratch);

        close(fd);
    }
    lane_broadcast(0, &header_size, sizeof(header_size));

    i32 fd = open(f->path, O_WRONLY, 0);
    ALWAYS_ASSERT(fd >= 0);

    u64 offset = range.start * sizeof(f->histogram[0]) + header_size;
    u64 bytes_to_write = (range.end - range.start) * sizeof(f->histogram[0]);
    i64 n = pwrite(fd, f->histogram + range.start, bytes_to_write, offset);
    ALWAYS_ASSERT(n == (i64)bytes_to_write);
    close(fd);
}

#include <X11/X.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>

#define WINDOW_WIDTH  1920
#define WINDOW_HEIGHT 1080

internal inline void
rescale(u32 *src, u64 sw, u64 sh, u32 *dst, u64 dw, u64 dh)
{
    for (u64 y = 0; y < dh; y++) 
    {
        u32 *srow = src + (y * sh / dh) * sw;
        u32 *drow = dst + y * dw;
        for (u64 x = 0; x < dw; x++)
        {
            drow[x] = srow[x * sw / dw];
        }
    }
}

global u32 pixels[WINDOW_WIDTH * WINDOW_HEIGHT];

internal void*
continuously_display_fractal_callback(void *memory)
{

    Fractal *fractal = (Fractal*)memory;

    u64 histogram_size    = fractal->width * fractal->height * sizeof(u32);
    Arena histogram_arena = arena_allocate(histogram_size);
    Fractal f = {0};
    memcpy(&f, fractal, sizeof(Fractal));
    f.histogram = push_array(&histogram_arena, u32, f.width * f.height);

    XImage *image    = NULL;
    Display *display = XOpenDisplay(NULL);
    ASSERT(display);

    int screen    = DefaultScreen(display);
    Window window = XCreateSimpleWindow(
        display, RootWindow(display, screen), 0, 0, WINDOW_WIDTH, WINDOW_HEIGHT,
        0, BlackPixel(display, screen), WhitePixel(display, screen));
    XSelectInput(display, window, KeyPressMask | KeyReleaseMask);
    XMapWindow(display, window);
    XStoreName(display, window, "Brat");

    Atom WM_DELETE_WINDOW = XInternAtom(display, "WM_DELETE_WINDOW", false);
    ASSERT(XSetWMProtocols(display, window, &WM_DELETE_WINDOW, 1));

    image = XCreateImage(display, DefaultVisual(display, screen), DefaultDepth(display, screen), 
                         ZPixmap, 0, (char *)pixels, WINDOW_WIDTH, WINDOW_HEIGHT, 32, 0);
    ASSERT(image);

    for (;;)
    {
        memcpy(f.histogram, fractal->histogram, histogram_size);
        thread_spawn_lanes(platform_info().core_count, &f, lane_apply_transfer_function);
        rescale(f.histogram, f.width, f.height, pixels, WINDOW_WIDTH, WINDOW_HEIGHT);
        XPutImage(display, window, DefaultGC(display, screen), image, 0, 0, 0,
                  0, WINDOW_WIDTH, WINDOW_HEIGHT);
        XFlush(display);
        usleep(1000);
    }

    return 0;
}

internal void
continuously_display_fractal(Fractal *f)
{
    Scratch scratch = arena_get_scratch(0);
    platform_spawn_thread(scratch.arena, f, continuously_display_fractal_callback);
    arena_release_scratch(scratch);
}

int
main(void)
{
    PlatformInfo info = platform_info();
    Arena image = arena_allocate(MB(512));
    u32 *histogram = (u32 *)image.base;

    Fractal f      = {0};
    f.path         = "build/test.pam";
    f.histogram    = histogram;
    f.width        = 3840;
    f.height       = 2160;
    f.flame_final  = flame_function_identity();
    f.r            = (cx){0.5f, 0.5f};
    f.overexposure = 1.0f;
    f.factor       = 1.0f;

#if 0
    f.fractal    = FRACTAL_MANDELBROT;
    f.iterations = 1000000u;
#endif

#if 1
    f.fractal        = FRACTAL_BUDDHABROT;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_QUAD_SPIRAL;
    f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_QUADCORN;
    // f.buddhabrot     = BUDDHABROT_RENDER_ORBITS|BUDDHABROT_QUADCORN;
    // f.buddhabrot     = BUDDHABROT_RENDER_ORBITS|BUDDHABROT_QUADCORN;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT|BUDDHABROT_ANTI;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BURNING_SHIP;
    f.iterations     = 1000000;
    f.min_iterations = 100000;
    f.samples        = 256;
    f.overexposure   = 2.0f;
    f.factor         = 5.0f;
    f.transfer       = TRANSFER_LOG;
#endif

#if 0
    f.fractal    = FRACTAL_SIERPINSKI;
    f.width      = 3840;
    f.height     = 3840;
    f.iterations = 1000000u;
#endif

#if 0
    f.fractal     = FRACTAL_FLAME;
    f.transfer    = TRANSFER_FLAME|TRANSFER_MAX;
    f.iterations  = 1000000000u;
    f.flame_final = flame_function_translate(-0.6f, 0.25f);
    // f.flame       = FLAME_POST_CIRCULAR | FLAME_POST_SIN;
    // f.flame       = FLAME_POST_SWIRL | FLAME_POST_CIRCULAR;
    // f.flame       = FLAME_POST_EXP;
#endif

    f.color_channels = (f32*)image.base + f.width * f.height;

#if 1
    continuously_display_fractal(&f);
#endif

    PROFILE_BLOCK("Compute Fractal");
    {
        LOG("------------------------ RENDER\n");
        LOG("%lux%lu\n", f.width, f.height);
        LOG("Launching %lu threads...\n\n", info.core_count);
        thread_spawn_lanes(info.core_count, &f, lane_compute_fractal);
    }
    PROFILE_BLOCK("Compute Fractal");

    PROFILE_BLOCK("Apply Transfer Function");
    {
        LOG("------------------------ TRANSFER FUNCTION\n");
        LOG("%lux%lu\n", f.width, f.height);
        LOG("Launching %lu threads...\n\n", info.core_count);
        thread_spawn_lanes(info.core_count, &f, lane_apply_transfer_function);
    }
    PROFILE_BLOCK("Apply Transfer Function");

    PROFILE_BLOCK("Write Image");
    {
        LOG("------------------------ WRITE IMAGE\n");
        LOG("%lux%lu\n", f.width, f.height);
        LOG("%s\n", f.path);
        LOG("Launching %lu threads...\n\n", info.core_count);
        thread_spawn_lanes(info.core_count, &f, lane_write_image);
    }
    PROFILE_BLOCK("Write Image");

    profile_timestamp_report();

    return 0;
}
