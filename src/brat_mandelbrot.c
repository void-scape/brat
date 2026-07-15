/////////////////////////////////
// Mandelbrot
//
// NOTE(nic): SIMD, parallel implementation of the naive mandelbrot algorithm
// with a simple main cardioid and secondary bulb check. You can find all of
// this information and pseudocode on the wikipedia page.

// TODO(nic): This could receive a significant speed boost by refreshing
// invalid lanes like the buddhabrot algorithm.
internal inline void
mandelbrot(Fractal *f)
{
    ALWAYS_ASSERT((f->width  % 16) == 0);
    ALWAYS_ASSERT((f->height % 16) == 0);

    f32 aspect     = (f32)f->width/(f32)f->height;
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
        if (index >= f->width * f->height)
        {
            break;
        }

        u64 py = index / f->width;
        u64 px = index % f->width;

        __m512i m512_1      = _mm512_set1_epi32(1);
        __m512 m512_2       = _mm512_set1_ps(2.0f);

        __m512 m512_px      = _mm512_set_ps(
                                     px + 15, px + 14, px + 13, px + 12,
                                     px + 11, px + 10, px +  9, px +  8,
                                     px +  7, px +  6, px +  5, px +  4,
                                     px +  3, px +  2, px +  1, px +  0);
        __m512 m512_n1      = _mm512_set1_ps(-1.0f);
        __m512 w            = _mm512_set1_ps(2.0f / (f32)f->width);
        __m512 x_pre_aspect = _mm512_fmadd_ps(m512_px, w, m512_n1);
        __m512 x            = _mm512_mul_ps(x_pre_aspect, _mm512_set1_ps(aspect));
        x                   = _mm512_fmadd_ps(x, _mm512_set1_ps(zoom), _mm512_set1_ps(cx));
        __m512 y            = _mm512_set1_ps(((f32)py/(f32)f->height*2.0f-1.0f)*zoom+cy);

        __m512 zx           = _mm512_setzero_ps();
        __m512 zy           = _mm512_setzero_ps();
        __m512i i           = _mm512_setzero_si512();
        __m512 r2           = _mm512_set1_ps(radius * radius);

        __mmask16 cardioid_test = mandelbrot_bulb_check_x16(x, y);

        __mmask16 unescaped = 0;
        for (u64 iteration = 0; iteration < f->iterations; iteration++)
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
        _mm512_storeu_epi32(&f->histogram[index], result);
    }
    lane_sync();
}
