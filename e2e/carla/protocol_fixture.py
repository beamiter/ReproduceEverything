"""Explicit fake transport peer for unit tests; never used by runtime entrypoint."""
import sys
from sidecar import emit_frame
frame=100
print('READY JFCARLA1 0.9.16',flush=True)
for line in sys.stdin:
    if line.startswith('CLOSE'):
        print('CLOSED',flush=True)
        break
    if line.startswith('RESET'):
        frame=100
    elif line.startswith('STEP'):
        frame+=1
    else:
        print('ERROR ValueError invalid fixture command',flush=True)
        break
    emit_frame((frame,frame*.05,2,1,3.,0,0,(.1,.2,0.),bytes([255,0,0,0,255,0])),sys.stdout.buffer)
