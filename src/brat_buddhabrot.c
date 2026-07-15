/////////////////////////////////
// Buddhabrot
//
// NOTE(nic): SIMD, parallel buddhabrot (and friends) renderer. Uses SIMD vectors
// to check if an orbit is valid before rendering. The rendering is not vectorized
// because it is a relatively trivial operation.

global f32 buddhabrot_colors[][3] =
{
#if 1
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
#else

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
    BUDDHABROT_MANOWAR       = 1 << 7,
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
                        __m512 zxp, __m512 zyp, __m512 cx, __m512 cy, 
                        __m512 rx, __m512 ry)
{
    cx16 result = {0};
    cx16 z  = {*zx, *zy};
    cx16 zp = {zxp, zyp};
    cx16 c  = {cx, cy};
    cx16 r  = {rx, ry};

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

    if (flags & BUDDHABROT_MANOWAR)
    {
        result = cadd_x16(cadd_x16(cmul_x16(z, z), zp), c);
    }

    *zx = result.x;
    *zy = result.y;
}

// NOTE(nic): I found these functions defined here:
// https://github.com/donghaoren/buddhabrot-renderer/blob/master/src/fractal.ts
internal inline cx
buddhabrot_function(Fractal *f, cx z, cx zp, cx c)
{
    cx result = {0};

    if (f->buddhabrot & BUDDHABROT_BUDDHABROT)
    {
        result = cadd(cmul(z, z), c);
    }

    if (f->buddhabrot & BUDDHABROT_QUADCORN)
    {
        // conj(z)^3 + c
        result = cadd(cmul(cmul(cconj(z), cconj(z)), cconj(z)), c);
    }

    if (f->buddhabrot & BUDDHABROT_QUAD_SPIRAL)
    {
        // conj(z)^3 + r * z + c
        cx z3  = cmul(cmul(cconj(z), cconj(z)), cconj(z));
        result = cadd(cadd(z3, cmul(f->r, z)), c);
    }

    if (f->buddhabrot & BUDDHABROT_BURNING_SHIP)
    {
        cx zabs = ccabs(z);
        result = cadd(cmul(zabs, zabs), c);
    }

    if (f->buddhabrot & BUDDHABROT_MANOWAR)
    {
        result = cadd(cadd(cmul(z, z), zp), c);
    }

    return result;
}

internal inline void
buddhabrot_render(Fractal *f, cx z, cx c)
{
    local_persist u64 index = 0;
    f32 *color = 0;

    if (f->transfer & TRANSFER_COLOR_CHANNELS)
    {
        u64 count = sizeof(buddhabrot_colors)/sizeof(*buddhabrot_colors);
        color = buddhabrot_colors[index++%count];
    }

    cx zp = {0};
    f32 aspect = (f32)f->width/(f32)f->height;
    for (u64 i = 0; i < f->iterations; i++)
    {
        if (cmag_squared(z) > BUDDHABROT_RADIUS_SQUARED)
        {
            break;
        }
        z = buddhabrot_function(f, z, zp, c);
        zp = z;
        i64 px = (z.x/aspect+1.0f)/2.0f*(f32)f->width;
        i64 py = (z.y       +1.0f)/2.0f*(f32)f->height;
        if (0 <= px && px < (i64)f->width && 0 <= py && py < (i64)f->height)
        {
            u64 pi = py * f->width + px;
            __atomic_add_fetch(&f->histogram[pi], 1, __ATOMIC_RELAXED);
            if (f->transfer & TRANSFER_COLOR_CHANNELS)
            {
                f->color_channels[pi*3]   += color[0];
                f->color_channels[pi*3+1] += color[1];
                f->color_channels[pi*3+2] += color[2];
            }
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
buddhabrot_find_long_orbits(Fractal *f)
{
    ALWAYS_ASSERT(f->iterations < (1ull << 32));

    Rngx16  rng = rng_x16(lane_index() * f->samples + f->iterations - f->min_iterations);
    f32     a   = (f32)f->width/(f32)f->height;
 
    __m512  r2  = _mm512_set1_ps(BUDDHABROT_RADIUS_SQUARED);
    __m512i one = _mm512_set1_epi32(1);
    __m512i mi  = _mm512_set1_epi32((u32)f->min_iterations);
    __m512i cap = _mm512_set1_epi32((u32)f->iterations); 
  
    __m512 ccx, ccy, zx, zy, zxp, zyp;
    ccx = ccy = zx = zy = zxp = zyp = _mm512_setzero_ps();
    __m512i iter = _mm512_setzero_si512();

    __m512 rx = _mm512_set1_ps(f->r.x);
    __m512 ry = _mm512_set1_ps(f->r.y);
 
    __mmask16 bulb_mask = buddhabrot_refill_lanes_x16(f->buddhabrot, &rng, 0xffff, a, &ccx, 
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
            if (f->buddhabrot & BUDDHABROT_ANTI)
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
                    if (s >= f->samples)
                    {
                        break;
                    }
 
                    if (f->samples < 512)
                    {
                        LOG("{ %f, %f }, // i = %u, s = %lu/%lu\n", 
                            xs[k], ys[k], is[k], s, f->samples);
                    }
 
                    cx z = {0};
                    cx c = {xs[k], ys[k]};
                    buddhabrot_render(f, z, c);
                }
            }
 
            if (__atomic_load_n(task_ptr, __ATOMIC_RELAXED) >= f->samples)
            {
                break;
            }
 
            buddhabrot_refill_lanes_x16(f->buddhabrot, &rng, finished, a, &ccx, 
                                        &ccy, &zx, &zy, &iter);
        }
 
        buddhabrot_function_x16(f->buddhabrot, &zx, &zy, zxp, zyp, ccx, ccy, rx, ry);
        zxp = zx;
        zyp = zy;
        iter = _mm512_add_epi32(iter, one);
    }
    lane_sync();
}

internal inline void
buddhabrot_render_long_orbits(Fractal *f, cx *orbits, u64 orbit_count)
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
        buddhabrot_render(f, z, c);
    }
    lane_sync();
}

internal inline void
buddhabrot(Fractal *f)
{
    if (f->buddhabrot & BUDDHABROT_FIND_ORBITS)
    {
        buddhabrot_find_long_orbits(f);
    }

    if (f->buddhabrot & BUDDHABROT_RENDER_ORBITS)
    {
        cx *orbits;
        u64 orbit_count;

        if (f->buddhabrot & BUDDHABROT_BUDDHABROT)
        {
            orbits      = buddhabrot_long_orbits;
            orbit_count = sizeof(buddhabrot_long_orbits)/sizeof(buddhabrot_long_orbits[0]);
        }

        if (f->buddhabrot & BUDDHABROT_QUADCORN)
        {
            orbits      = quadcorn_long_orbits;
            orbit_count = sizeof(quadcorn_long_orbits)/sizeof(quadcorn_long_orbits[0]);
        }

        buddhabrot_render_long_orbits(f, orbits, orbit_count);
    }
}
