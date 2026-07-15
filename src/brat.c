#include "brat.h"

/////////////////////////////////
// Computation
// 
// NOTE(nic): Basic infastructure to launch threads, compute, render, and
// output the different fractals.

typedef enum FractalFlags {
    FRACTAL_MANDELBROT = 1 << 0,
    FRACTAL_BUDDHABROT = 1 << 1,
    FRACTAL_FLAME      = 1 << 2,
} FractalFlags;

typedef enum TransferFlags {
    TRANSFER_EXP            = 1 << 0,
    TRANSFER_LOG            = 1 << 1,
    TRANSFER_COLOR_CHANNELS = 1 << 2,
} TransferFlags;

typedef struct Function Function;
struct Function
{
    f32 a, b, c;
    f32 d, e, f;
    f32 w;
};

typedef struct Fractal Fractal;
struct Fractal
{
    u64 fractal;       // flags
    u64 width, height;
    u64 iterations;
    u64 samples;

    u64 transfer;      // flags
    f32 factor;
    f32 overexposure;

    u64      flame;    // flags
    Function flame_final;

    u64 buddhabrot;    // flags
    u64 min_iterations;
    cx r;

    char *pam_path;
    char *hist_path;
    u32 * histogram;
    f32 * color_channels;
};

#include "brat_flame.c"
#include "brat_buddhabrot.c"
#include "brat_mandelbrot.c"

void
lane_compute_fractal(void)
{
    Fractal *f = lane_shared(Fractal);

    if (f->fractal & FRACTAL_MANDELBROT)
    {
        mandelbrot(f);
    }

    if (f->fractal & FRACTAL_BUDDHABROT)
    {
        buddhabrot(f);
    }

    if (f->fractal & FRACTAL_FLAME)
    {
        flame(f);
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
            f->histogram[i] = 0xff000000|(b<<16)|(g<<8)|r;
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

void 
lane_write_image(void)
{
    Fractal *f = lane_shared(Fractal);
    LaneRange range = thread_lane_range(lane_index(), lane_count(), f->width * f->height);

    {
        u64 header_size = 0;
        if (lane_index() == 0)
        {
            i32 fd = open(f->pam_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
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

        i32 fd = open(f->pam_path, O_WRONLY, 0);
        ALWAYS_ASSERT(fd >= 0);

        u64 offset = range.start * sizeof(f->histogram[0]) + header_size;
        u64 bytes_to_write = (range.end - range.start) * sizeof(f->histogram[0]);
        i64 n = pwrite(fd, f->histogram + range.start, bytes_to_write, offset);
        ALWAYS_ASSERT(n == (i64)bytes_to_write);
        close(fd);
    }

    // TODO(nic): This is not the histogram, it is the image data!
    if (lane_index() == 0)
    {
        i32 fd = open(f->hist_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
        ALWAYS_ASSERT(fd >= 0);
        i64 result = write(fd, f->histogram, f->width*f->height*sizeof(u32));
        ALWAYS_ASSERT(result != -1);
        close(fd);
    }
    lane_sync();
}

#if 1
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
        usleep(8000);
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
#endif

int
main(void)
{
    PlatformInfo info = platform_info();
    Arena image = arena_allocate(MB(512));
    u32 *histogram = (u32 *)image.base;

    Fractal f      = {0};
    f.pam_path     = "build/test.pam";
    f.hist_path    = "build/test.bin";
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
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_QUADCORN;
    // f.buddhabrot     = BUDDHABROT_RENDER_ORBITS|BUDDHABROT_QUADCORN;
    // f.buddhabrot     = BUDDHABROT_RENDER_ORBITS|BUDDHABROT_QUADCORN;
    f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT|BUDDHABROT_ANTI;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BUDDHABROT;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_BURNING_SHIP;
    // f.buddhabrot     = BUDDHABROT_FIND_ORBITS|BUDDHABROT_MANOWAR;

    f.iterations     = 1<<20;
    f.min_iterations = 1<<18;
    f.samples        = 10000000;

    // f.iterations     = 10000;
    // f.min_iterations = 0;
    // f.samples        = 10000000;

    f.overexposure   = 1.0f;
    f.factor         = 0.01f;
    f.transfer       = TRANSFER_LOG;
    // f.transfer       = TRANSFER_COLOR_CHANNELS|TRANSFER_LOG;
#endif

#if 0
    f.fractal     = FRACTAL_FLAME;
    f.transfer    = TRANSFER_COLOR_CHANNELS|TRANSFER_LOG;
    f.iterations  = 1000000000u;
    f.flame_final = flame_function_translate(-0.6f, 0.25f);
    f.flame       = FLAME_POST_CIRCULAR | FLAME_POST_SIN;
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
        LOG("%s\n", f.pam_path);
        LOG("Launching %lu threads...\n\n", info.core_count);
        thread_spawn_lanes(info.core_count, &f, lane_write_image);
    }
    PROFILE_BLOCK("Write Image");

    profile_timestamp_report();

    return 0;
}
