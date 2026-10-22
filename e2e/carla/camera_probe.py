#!/usr/bin/env python3
"""Read installed server/blueprint metadata only. No actor spawn or settings edit."""
import argparse,json,pathlib,sys,math,collections
WEATHER_FIELDS=('cloudiness','precipitation','precipitation_deposits','wind_intensity','sun_azimuth_angle','sun_altitude_angle','fog_density','fog_distance','wetness','fog_falloff','scattering_intensity','mie_scattering_scale','rayleigh_scattering_scale','dust_storm')
def weather_values(weather):
    values={n:float(getattr(weather,n)) for n in dir(weather) if not n.startswith('_') and isinstance(getattr(weather,n),(int,float))}
    if not all(math.isfinite(v) for v in values.values()):raise ValueError('nonfinite installed weather property')
    return values
def blueprint_values(bp,carla):
    result={}
    for a in bp:
        if a.type==carla.ActorAttributeType.Bool:value=a.as_bool()
        elif a.type==carla.ActorAttributeType.Int:value=a.as_int()
        elif a.type==carla.ActorAttributeType.Float:value=a.as_float()
        elif a.type==carla.ActorAttributeType.RGBColor:
            c=a.as_color();value=[c.r,c.g,c.b]
        else:value=a.as_str()
        result[a.id]=dict(value=value,modifiable=a.is_modifiable,recommended=list(a.recommended_values),type=str(a.type))
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--client-path',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    sys.path.insert(0,str(pathlib.Path(a.client_path).resolve()));import carla
    client=carla.Client('127.0.0.1',25200);client.set_timeout(25)
    assert client.get_client_version()==client.get_server_version()=='0.9.16'
    world=client.get_world();lib=world.get_blueprint_library()
    d=dict(client_version=client.get_client_version(),server_version=client.get_server_version(),map=world.get_map().name,
        weather=weather_values(world.get_weather()),camera=blueprint_values(lib.find('sensor.camera.rgb'),carla),vehicle=blueprint_values(lib.find('vehicle.tesla.model3'),carla),
        actor_types=dict(collections.Counter(x.type_id for x in world.get_actors())))
    out=pathlib.Path(a.output);out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:d['camera'][k] for k in ['enable_postprocess_effects','exposure_mode','sensor_tick','motion_blur_intensity']},indent=2));print('weather',d['weather'])
if __name__=='__main__':main()
