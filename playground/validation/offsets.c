// cc -I/path/to/mujoco/include offsets.c -o offsets && ./offsets
#include <stddef.h>
#include <stdio.h>
#include <mujoco/mujoco.h>

#define OFFSET(T, member) printf(#T "." #member " %zu\n", offsetof(T, member))

int main(void) {
    OFFSET(mjModel, nq);
    OFFSET(mjModel, nv);
    OFFSET(mjModel, nu);
    OFFSET(mjModel, nmocap);
    OFFSET(mjModel, opt.timestep);
    OFFSET(mjModel, opt.integrator);
    OFFSET(mjModel, jnt_qposadr);
    OFFSET(mjModel, actuator_ctrlrange);
    OFFSET(mjModel, sensor_adr);
    OFFSET(mjModel, sensor_dim);
    OFFSET(mjModel, key_qpos);
    OFFSET(mjData, time);
    OFFSET(mjData, qpos);
    OFFSET(mjData, qvel);
    OFFSET(mjData, ctrl);
    OFFSET(mjData, site_xmat);
    OFFSET(mjData, sensordata);
    OFFSET(mjData, mocap_quat);
    printf("joint %d, site %d, sensor %d, key %d\n",
           mjOBJ_JOINT, mjOBJ_SITE, mjOBJ_SENSOR, mjOBJ_KEY);
    return 0;
}
