#include <mujoco/mujoco.h>

// Field access only. Controller, observation, task reward and stepping are Julia.
#define ARRAY(name) double *field_##name(mjData *d) { return d->name; }
ARRAY(qpos)
ARRAY(qvel)
ARRAY(ctrl)
ARRAY(xpos)
ARRAY(xmat)
ARRAY(geom_xpos)
ARRAY(geom_xmat)
ARRAY(site_xpos)
ARRAY(sensordata)
double *geom_pos(mjModel *m) {return m->geom_pos;}
double *geom_size(mjModel *m) {return m->geom_size;}
double *limits(mjModel *m) {return m->jnt_range;}
void dimensions(mjModel *m,int *out) {
    out[0]=m->nq; out[1]=m->nv; out[2]=m->nu; out[3]=m->nbody;
    out[4]=m->ngeom; out[5]=m->nsite; out[6]=m->nsensordata;
    out[7]=(m->opt.integrator==mjINT_RK4);
}
int geom(mjModel *m,const char *name) {return mj_name2id(m,mjOBJ_GEOM,name);}
void reset_time(mjData *d){d->time=0;}
void forward_reset(mjModel *m,mjData *d) {
    int old=m->opt.disableflags;
    m->opt.disableflags |= mjDSBL_ACTUATION;
    mj_forward(m,d);
    m->opt.disableflags=old;
}
