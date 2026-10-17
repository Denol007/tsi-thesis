#!/usr/bin/env python3
"""Drive the Go2 through Unitree's own SDK -- the same code for the sim and the robot.

  python examples/smoke_sdk.py lo0     # simulator (native, DDS on loopback)
  python examples/smoke_sdk.py eth0    # the real robot's interface

Nothing in here knows whether it is talking to a simulator.
"""
import sys, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.go2.sport.sport_client import SportClient

state = {}


def on_state(msg):
    state["s"] = msg


def show(label):
    s = state.get("s")
    if s is None:
        print(f"{label:<12} no sportmodestate yet")
        return
    x, y, z = s.position
    print(f"{label:<12} mode={s.mode:<2} pos=({x:+.2f}, {y:+.2f}) h={s.body_height:.3f} "
          f"vx={s.velocity[0]:+.2f}")


def main():
    ChannelFactoryInitialize(0, sys.argv[1] if len(sys.argv) > 1 else "lo0")
    sub = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    sub.Init(on_state, 10)

    sport = SportClient()
    sport.SetTimeout(3.0)
    sport.Init()

    print("StandUp      ->", sport.StandUp());      time.sleep(2.0); show("stood up")
    print("BalanceStand ->", sport.BalanceStand()); time.sleep(1.0); show("balanced")
    t0 = time.time()
    while time.time() - t0 < 3.0:                 # Move is fire-and-forget: keep sending
        sport.Move(0.4, 0.0, 0.0)
        time.sleep(0.1)
    show("moved 3 s")
    print("StopMove     ->", sport.StopMove());     time.sleep(1.0); show("stopped")
    print("StandDown    ->", sport.StandDown());    time.sleep(2.0); show("lying")


if __name__ == "__main__":
    main()
