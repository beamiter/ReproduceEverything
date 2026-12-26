// MuJoCo struct access and offscreen rendering only. No policy or task logic.
// EGL 1.5 ABI declarations allow building against the runtime without GL headers.
#include <mujoco/mujoco.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef void *Handle;
extern Handle eglGetPlatformDisplay(unsigned, void *, const intptr_t *);
extern unsigned eglInitialize(Handle, int *, int *);
extern unsigned eglBindAPI(unsigned);
extern unsigned eglChooseConfig(Handle, const int *, Handle *, int, int *);
extern Handle eglCreateContext(Handle, Handle, Handle, const int *);
extern unsigned eglMakeCurrent(Handle, Handle, Handle, Handle);
extern unsigned eglDestroyContext(Handle, Handle);
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_OPENGL_API 0x30A2
#define EGL_NONE 0x3038

typedef struct {
    mjModel *m;
    mjData *d;
    mjvScene scene;
    mjrContext render;
    mjvOption opt;
    Handle display, context;
} World;

void destroy_world(World *w) {
    if (!w) return;
    if (w->context) {
        eglMakeCurrent(w->display, NULL, NULL, w->context);
        mjr_freeContext(&w->render);
        mjv_freeScene(&w->scene);
        eglMakeCurrent(w->display, NULL, NULL, NULL);
        eglDestroyContext(w->display, w->context);
    }
    if (w->d) mj_deleteData(w->d);
    if (w->m) mj_deleteModel(w->m);
    free(w);
}

World *create_world(const char *xml, char *err, int size) {
    World *w = calloc(1, sizeof(World));
    if (!w) return NULL;
    w->m = mj_loadXML(xml, NULL, err, size);
    if (!w->m) goto fail;
    if (w->m->nq != 23 || w->m->nu != 16 || w->m->opt.timestep != 0.002 ||
        w->m->opt.integrator != mjINT_EULER) {
        snprintf(err, size, "Unexpected TransferCube model");
        goto fail;
    }
    w->d = mj_makeData(w->m);
    if (!w->d) goto fail;
    return w;
fail:
    destroy_world(w);
    return NULL;
}

double *positions(World *w) { return w->d->qpos; }
double *controls(World *w) { return w->d->ctrl; }
mjModel *model(World *w) { return w->m; }
mjData *data_ptr(World *w) { return w->d; }

void forward_at_reset(World *w) {
    const int flags = w->m->opt.disableflags;
    w->m->opt.disableflags |= mjDSBL_ACTUATION;
    mj_forward(w->m, w->d);
    w->m->opt.disableflags = flags;
}

int geom_id(World *w, const char *name) {
    return mj_name2id(w->m, mjOBJ_GEOM, name);
}

int touching(World *w, int a, int b) {
    for (int i = 0; i < w->d->ncon; ++i) {
        const mjContact *c = w->d->contact + i;
#if mjVERSION_HEADER >= 300
        if (c->geom[0] == a && c->geom[1] == b) return 1;
#else
        if (c->geom1 == a && c->geom2 == b) return 1;
#endif
    }
    return 0;
}

static int init_camera(World *w) {
    // RGB8, depth24, pbuffer support, OpenGL.
    const int attrs[] = {0x3024,8, 0x3023,8, 0x3022,8, 0x3025,24, 0x3033,1, 0x3040,8, EGL_NONE};
    Handle config;
    int count = 0;
    w->display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    if (!w->display || !eglInitialize(w->display, NULL, NULL) ||
        !eglBindAPI(EGL_OPENGL_API) ||
        !eglChooseConfig(w->display, attrs, &config, 1, &count) || !count) return 0;
    w->context = eglCreateContext(w->display, config, NULL, NULL);
    if (!w->context || !eglMakeCurrent(w->display, NULL, NULL, w->context)) {
        if (w->context) eglDestroyContext(w->display, w->context);
        w->context = NULL;
        return 0;
    }
    mjv_defaultOption(&w->opt);
    mjv_defaultScene(&w->scene);
    mjv_makeScene(w->m, &w->scene, 10000);
    mjr_defaultContext(&w->render);
    mjr_makeContext(w->m, &w->render, mjFONTSCALE_150);
    mjr_setBuffer(mjFB_OFFSCREEN, &w->render);
    return 1;
}

int rgb(World *w, const char *name, unsigned char *out) {
    mjvCamera cam;
    mjv_defaultCamera(&cam);
    cam.type = mjCAMERA_FIXED;
    cam.fixedcamid = mj_name2id(w->m, mjOBJ_CAMERA, name);
    if (cam.fixedcamid < 0) return -1;
    if (!w->context && !init_camera(w)) return 0;
    if (!eglMakeCurrent(w->display, NULL, NULL, w->context)) return 0;
    mjrRect viewport = {0, 0, 640, 480};
    mjv_updateScene(w->m, w->d, &w->opt, NULL, &cam, mjCAT_ALL, &w->scene);
    mjr_render(viewport, &w->scene, &w->render);
    mjr_readPixels(out, NULL, viewport, &w->render);
    eglMakeCurrent(w->display, NULL, NULL, NULL);
    return 1;
}
