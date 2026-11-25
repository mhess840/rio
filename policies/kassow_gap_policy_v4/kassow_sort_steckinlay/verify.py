"""Replay one or all three tasks headlessly and check each released carton."""
import argparse
from scene import scene, replay, placement

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--space',type=int,choices=(1,2,3))
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    sim=scene.build(device=args.device,control_mode='joint_position')
    passed=True
    for space in [args.space] if args.space else (1,2,3):
        sim.reset()
        for _ in replay(sim,space):
            pass
        passed &= placement(sim,space)['success']
    raise SystemExit(0 if passed else 1)

if __name__=='__main__':
    main()
