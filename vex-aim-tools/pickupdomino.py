from __future__ import annotations

import math
from aim_fsm import *
from aim_fsm.nodes import *
from aim_fsm.transitions import *
from aim_fsm.pilot import *
from aim_fsm.rrt import StartCollides, GoalCollides

class CheckHolding(StateNode):
    def start(self, event=None):
        super().start(event)
        if self.robot.holding is not None:
            self.post_success()
        else:
            self.post_failure()

class ClearHolding(StateNode):
    def start(self, event=None):
        super().start(event)
        held_obj = self.robot.holding
        if held_obj:
            held_obj.held_by = None
            self.robot.holding = None

class VerifyDominoFallen(StateNode):
    """Checks if the target domino has successfully fallen.
       Posts SUCCESS if fallen, FAILURE if still standing (to trigger a retry loop)."""
    def start(self, event=None):
        super().start(event)
        print("[Verify] Checking if domino successfully fell...")
        
        detector = getattr(self.robot, "domino_detector", None)
        
        if detector is not None:
            observations = detector.latest_observations()
            fallen_confirmed = False
            for obs in observations:
                if getattr(obs, "is_fallen", False):
                    fallen_confirmed = True
                    break
            
            if fallen_confirmed:
                print("[Verify] Success! Domino has fallen.")
                self.post_success()
                return

        print("[Verify] Domino still standing or unconfirmed. Retrying knock...")
        self.post_failure()

class PickUp(ActionNode, ObjectSpecNode):
    def __init__(self, object_spec=None):
        super().__init__()
        self.object_spec = object_spec

    def start(self, event=None):
        if isinstance(event, DataEvent):
            spec = event.data
        else:
            spec = self.object_spec
        self.object = self.get_object_from_spec(spec)
        super().start(event)
        print('Target Standing Domino for Knocking Loop:', self.object)
        if self.object is None:
            self.post_failure()

    class KnockAction(ActionNode):
        """Executes the physical knock sequence on the domino and backs up slightly for re-verification."""
        def start(self, event=None):
            super().start(event)
            print('[Knock] Executing push/knock action on standing domino...')
            try:
                self.robot.actuators["drive"].forward(self, 70.0, None)
                self.robot.actuators["drive"].forward(self, -30.0, None)
                self.post_completion()
            except Exception as e:
                print(f'[Knock] Error during knock: {e}')
                self.post_failure()

    class Pickup_PilotToObject(PilotToObject):
        def start(self, event=None):
            self.object = self.parent.object
            super().start(event)

    class Pickup_Forward(Forward):
        def start(self, event=None):
            if self.parent.object.is_visible:
                robot_radius = self.robot.kine.body_diameter / 2
                object_width = getattr(self.parent.object, 'width', 24.0) / 2
                dx = self.parent.object.pose.x - self.robot.pose.x
                dy = self.parent.object.pose.y - self.robot.pose.y
                print(f'{dx=:.1f} {dy=:.1f} {sqrt(dx**2 + dy**2)=:.1f}')
                self.distance_mm = sqrt(dx**2 + dy**2) - robot_radius - object_width + 15
                print(f'Pickup_Forward: robot moving {self.distance_mm :0.1f} mm to domino at {self.parent.object.pose}')
            else:
                self.distance_mm = 35
                print(f'Pickup_Forward: robot moving blind {self.distance_mm :0.1f} mm')
            super().start(event)

    def setup(self):
        check_start = PilotCheckStart().set_name("check_start").set_parent(self)
        print1 = Print("Start collides!").set_name("print1").set_parent(self)
        forward1 = Forward(-50).set_name("forward1").set_parent(self)
        
        check_holding = CheckHolding().set_name("check_holding").set_parent(self)
        drop1 = Drop().set_name("drop1").set_parent(self)
        
        plan = self.Pickup_PilotToObject().set_name("plan").set_parent(self)
        parentpilotevent1 = ParentPilotEvent().set_name("parentpilotevent1").set_parent(self)
        
        forward = self.Pickup_Forward().set_name("forward").set_parent(self)
        parentfails1 = ParentFails().set_name("parentfails1").set_parent(self)
        
        knock_action = self.KnockAction().set_name("knock_action").set_parent(self)
        verify_fallen = VerifyDominoFallen().set_name("verify_fallen").set_parent(self)
        
        parentcompletes1 = ParentCompletes().set_name("parentcompletes1").set_parent(self)
        parentfails2 = ParentFails().set_name("parentfails2").set_parent(self)
        
        # Transitions
        successtrans1 = SuccessTrans().set_name("successtrans1")
        successtrans1.add_sources(check_start).add_destinations(check_holding)
        
        failuretrans1 = FailureTrans().set_name("failuretrans1")
        failuretrans1.add_sources(check_start).add_destinations(print1)
        
        nulltrans1 = NullTrans().set_name("nulltrans1")
        nulltrans1.add_sources(print1).add_destinations(forward1)
        
        completiontrans1 = CompletionTrans().set_name("completiontrans1")
        completiontrans1.add_sources(forward1).add_destinations(check_holding)
        
        failuretrans2 = FailureTrans().set_name("failuretrans2")
        failuretrans2.add_sources(check_holding).add_destinations(plan)
        
        successtrans2 = SuccessTrans().set_name("successtrans2")
        successtrans2.add_sources(check_holding).add_destinations(drop1)
        
        completiontrans2 = CompletionTrans().set_name("completiontrans2")
        completiontrans2.add_sources(drop1).add_destinations(plan)
        
        completiontrans3 = CompletionTrans().set_name("completiontrans3")
        completiontrans3.add_sources(plan).add_destinations(forward)
        
        pilottrans1 = PilotTrans(GoalCollides).set_name("pilottrans1")
        pilottrans1.add_sources(plan).add_destinations(parentpilotevent1)
        
        # Approach to domino leads directly to the knock action
        completiontrans4 = CompletionTrans().set_name("completiontrans4")
        completiontrans4.add_sources(forward).add_destinations(knock_action)
        
        failuretrans3 = FailureTrans().set_name("failuretrans3")
        failuretrans3.add_sources(forward).add_destinations(parentfails1)
        
        # Knock action leads to fallen verification check
        completiontrans5 = CompletionTrans().set_name("completiontrans5")
        completiontrans5.add_sources(knock_action).add_destinations(verify_fallen)
        
        failuretrans4 = FailureTrans().set_name("failuretrans4")
        failuretrans4.add_sources(knock_action).add_destinations(parentfails2)
        
        # Feedback Loop Wiring:
        successtrans_verify = SuccessTrans().set_name("successtrans_verify")
        successtrans_verify.add_sources(verify_fallen).add_destinations(parentcompletes1)
        
        failuretrans_verify = FailureTrans().set_name("failuretrans_verify")
        failuretrans_verify.add_sources(verify_fallen).add_destinations(knock_action)
        
        return self

################ Drop ################

class Drop(StateNode):
    def setup(self):
        check = CheckHolding().set_name("check").set_parent(self)
        parentfails3 = ParentFails().set_name("parentfails3").set_parent(self)
        kick = PlaceKick().set_name("kick").set_parent(self)
        clearholding1 = ClearHolding().set_name("clearholding1").set_parent(self)
        look = StateNode().set_name("look").set_parent(self)
        done = ParentCompletes().set_name("done").set_parent(self)
        
        failuretrans5 = FailureTrans().set_name("failuretrans5")
        failuretrans5.add_sources(check).add_destinations(parentfails3)
        
        successtrans3 = SuccessTrans().set_name("successtrans3")
        successtrans3.add_sources(check).add_destinations(kick)
        
        completiontrans6 = CompletionTrans().set_name("completiontrans6")
        completiontrans6.add_sources(kick).add_destinations(clearholding1)
        
        nulltrans2 = NullTrans().set_name("nulltrans2")
        nulltrans2.add_sources(clearholding1).add_destinations(look)
        
        timertrans2 = TimerTrans(1).set_name("timertrans2")
        timertrans2.add_sources(look).add_destinations(done)
        
        return self

################ StateMachineProgram Wrapper ################

class pickup(StateMachineProgram):
    def setup(self):
        return PickUp().set_name("main_pickup").set_parent(self)