"""Serial-blocked synthetic recurrence with frozen encoders on six in-memory drives."""
import serial,sys,json,hashlib,pytest,contextlib,tempfile
from pathlib import Path
def forbidden(*args, **kwargs):
    raise AssertionError("No serial or cameras")
serial.Serial.open=forbidden
sys.path.insert(0,str(Path('tests').resolve()))
import test_goal_first_replay as fx
from sim2claw import physical_gateway as g, robot_bench as b, bench_closed_loop as c
from sim2claw.sync_route import RECALIBRATED_FOLLOWER_PROFILE
out=Path(__file__).resolve().parent
pre=json.loads((out.parent/'live-preflight-214613-S65uPv/preflight.json').read_text())['passive']
pose, goals = map(tuple,(pre['raw'],pre['retained_goal_raw']))
target=json.loads((out.parents[1]/"folded-start-fix-dec13/stage2_live/telemetry.jsonl").read_text().splitlines()[-1])['desired_deg']
def trial(label, before, *, aligned=True,drift=0, live=False, sync=False):
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as td:
        gw,bus,follower,clock=fx.fixture(mp,pose,before)
        assert type(bus) is fx.fx.ServoBus and gw.identity.follower_port=='fake-follower'
        original_read=bus.sync_read
        def timed_read(*a,**kw):
            clock.sleep(.001)
            return original_read(*a,**kw)
        bus.sync_read=timed_read
        bus.release_travel[5]=drift
        def read(port):
            assert port=='fake-follower'
            r={k:list(bus.state[m].values()) for k,m in (('raw','Present_Position'),('retained_goal_raw','Goal_Position'),('torque','Torque_Enable'))}
            r['all_six_torque_off']=not any(r['torque'])
            return r
        args=dict(out_dir=Path(td)/'sim',use_sysid_v2=False,record_cameras=False,
            gateway_factory=lambda:gw,endpoint_fn=lambda:('fake-follower',RECALIBRATED_FOLLOWER_PROFILE),
            passive_fn=read,exclusive_ctx=contextlib.nullcontext,capture_factory=forbidden)
        if live:
            with c.LiveSession(**args) as sess:
                sess.expected_park=tuple(target)
                sess.move_to(label,target,hold_s=.4)
                did_delay = False
                def stall():
                    nonlocal did_delay
                    if not did_delay:
                        clock.sleep(.25)
                        did_delay=True
                gw.command_guard=stall
                prior=len(follower.commands)
                try:
                    decision=sess.align_park_hold(target)
                    outcome=decision.get('reason')
                except g.PhysicalGatewayError as e:
                    outcome=str(e)
                counts=len(follower.commands)-prior
                print('With 250 ms guard delay', outcome,'correction commands',counts)
            print('park_hold verified',sess.receipt['park_hold']['verified'])
            rc=json.loads((args['out_dir']/'receipt.json').read_text())
        else:
            rc=b.execute_plan([b.Waypoint(label,target,hold_s=1.0)],**args,align_terminal_hold=aligned,sync_stale_goals=sync)
        post=read('fake-follower')
        assert post['all_six_torque_off'] and not bus.is_connected
        res=dict(delayed_dispatches=counts,delay_s=0.25,planner_result=outcome,label=label,mode='closed-loop' if live else 'waypoints',before=before,passed=rc['passed'],errors=rc['errors'],
                 actions=len(follower.commands),park=rc.get('park_goal_alignment'),align_requested=aligned,simulated_release_drift=drift,
                 after=post,admission=b.evaluate_runner_startup(post)['admitted'],explicit_recovery=sync)
        print(label,res['mode'], before[-1],post['retained_goal_raw'][-1],post['raw'][-1],rc['passed'],res['admission'],res['errors'][:1])
        return res
res=trial("park_rest",pose,live=True)
(out/"dispatch-age.json").write_text(json.dumps(dict(proof_class='simulated held pose, 250 ms delay inside the command guard while aligning',hardware_authority=False,result=res),indent=2))

