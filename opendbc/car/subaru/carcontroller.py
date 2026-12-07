import math
import numpy as np
from opendbc.can import CANPacker
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL, Bus, make_tester_present_msg
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.lateral import apply_driver_steer_torque_limits, common_fault_avoidance
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.subaru import subarucan
from opendbc.car.subaru.values import DBC, GLOBAL_ES_ADDR, CanBus, CarControllerParams, SubaruFlags

# FIXME: These limits aren't exact. The real limit is more than likely over a larger time period and
# involves the total steering angle change rather than rate, but these limits work well for now
MAX_STEER_RATE = 25  # deg/s
MAX_STEER_RATE_FRAMES = 7  # tx control frames needed before torque can be cut

LONG_STEP = 5  # ES_Distance/ES_Brake/ES_Status go out at 20 Hz

# rate limits per 20 Hz frame
THROTTLE_RATE = 100
BRAKE_RATE = 15
FAST_BRAKE_ACCEL = -2.5  # below this, build brake pressure 2x faster (4x felt and sounded harsh)
LAUNCH_SPEED = 1.0       # m/s, below this release brake pressure 4x faster, or launches from a stop lag ~1.5 s
COAST_HYST = 0.05        # m/s^2 around the coast point, switching between throttle and brake

# at a crawl in drive the CVT creeps forward, which the maps (fit on highway data) don't know about.
# Without this, gentle stops never got under should_stop's 0.3 m/s and crept along at ~0.5 m/s
CREEP_SPEED_BP = [0.75, 1.25, 1.75, 2.5]
CREEP_ACCEL_V = [0.6, 0.3, 0.1, 0.]


def interp_2d(x, y, x_bp, y_bp, table):
  return float(np.interp(x, x_bp, [np.interp(y, y_bp, row) for row in table]))


def coast_accel(v_ego):
  # the net accel with throttle at THROTTLE_ENGINE_BRAKE and no brake: engine braking plus drag
  return -0.08 - 0.00025 * v_ego ** 2


class SubaruLongController:
  """Turns a net (grade compensated) acceleration into EyeSight-style Cruise_Throttle, Brake_Pressure and Cruise_RPM.

  Like EyeSight it either drives the throttle, or holds the throttle at engine braking and uses the brake. Runs at 20 Hz."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.braking = False
    self.throttle = CarControllerParams.THROTTLE_INACTIVE
    self.brake = 0.

  def update(self, accel, v_ego):
    P = CarControllerParams
    v_ego = max(v_ego, 0.)
    accel -= float(np.interp(v_ego, CREEP_SPEED_BP, CREEP_ACCEL_V))
    a_coast = coast_accel(v_ego)
    self.braking = accel < a_coast + (COAST_HYST if self.braking else -COAST_HYST)

    if self.braking:
      brake_target = max(P.BRAKE_PER_ACCEL * -accel + P.BRAKE_OFFSET, 0.)
    else:
      brake_target = 0.
    brake_up = BRAKE_RATE * (2 if accel < FAST_BRAKE_ACCEL else 1)
    brake_down = BRAKE_RATE * (4 if v_ego < LAUNCH_SPEED else 1)
    self.brake = float(np.clip(brake_target, self.brake - brake_down, self.brake + brake_up))

    if self.braking or self.brake > 0:
      throttle = P.THROTTLE_ENGINE_BRAKE
    else:
      # rises from THROTTLE_INACTIVE at the coast point to the map
      rows = [np.interp(accel, [a_coast, *P.THROTTLE_ACCEL_BP], [P.THROTTLE_INACTIVE, *row]) for row in P.THROTTLE_LOOKUP_V]
      throttle_target = float(np.interp(v_ego, P.LONG_SPEED_BP, rows))
      last = max(self.throttle, P.THROTTLE_INACTIVE)
      throttle = float(np.clip(throttle_target, last - THROTTLE_RATE, last + THROTTLE_RATE))

    # the panda's limit follows the lowest recent wheel speed, so stay a little under it while accelerating
    throttle_max = float(np.interp(v_ego - 0.5, P.THROTTLE_MAX_SPEED_BP, P.THROTTLE_MAX_V))
    self.throttle = int(round(np.clip(throttle, P.THROTTLE_MIN, throttle_max)))
    brake = int(round(np.clip(self.brake, P.BRAKE_MIN, P.BRAKE_MAX)))
    rpm = interp_2d(v_ego, accel, P.LONG_SPEED_BP, P.RPM_ACCEL_BP, P.RPM_LOOKUP_V)
    rpm = int(round(np.clip(rpm, P.RPM_MIN, P.RPM_MAX)))
    return self.throttle, brake, rpm


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.apply_torque_last = 0

    self.cruise_button_prev = 0
    self.steer_rate_counter = 0

    self.p = CarControllerParams(CP)
    self.long_controller = SubaruLongController()
    self.cruise_throttle = CarControllerParams.THROTTLE_INACTIVE
    self.cruise_brake = CarControllerParams.BRAKE_MIN
    self.cruise_rpm = CarControllerParams.RPM_MIN
    self.pitch = FirstOrderFilter(0., 0.5, DT_CTRL)
    self.packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])

  def update(self, CC, CS, now_nanos):
    actuators = CC.actuators
    hud_control = CC.hudControl
    pcm_cancel_cmd = CC.cruiseControl.cancel

    can_sends = []

    # *** steering ***
    if (self.frame % self.p.STEER_STEP) == 0:
      apply_torque = int(round(actuators.torque * self.p.STEER_MAX))

      # limits due to driver torque

      new_torque = int(round(apply_torque))
      apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last, CS.out.steeringTorque, self.p)

      if not CC.latActive:
        apply_torque = 0

      if self.CP.flags & SubaruFlags.PREGLOBAL:
        can_sends.append(subarucan.create_preglobal_steering_control(self.packer, self.frame // self.p.STEER_STEP, apply_torque, CC.latActive))
      else:
        apply_steer_req = CC.latActive

        if self.CP.flags & SubaruFlags.STEER_RATE_LIMITED:
          # Steering rate fault prevention
          self.steer_rate_counter, apply_steer_req = \
            common_fault_avoidance(abs(CS.out.steeringRateDeg) > MAX_STEER_RATE, apply_steer_req,
                                   self.steer_rate_counter, MAX_STEER_RATE_FRAMES)

        can_sends.append(subarucan.create_steering_control(self.packer, apply_torque, apply_steer_req))

      self.apply_torque_last = apply_torque

    # *** longitudinal ***

    if len(CC.orientationNED) == 3:
      self.pitch.update(CC.orientationNED[1])

    if self.frame % LONG_STEP == 0:
      if CC.longActive:
        # EyeSight's commands follow net (grade compensated) accel, uphill positive
        accel_due_to_pitch = float(np.clip(math.sin(self.pitch.x) * ACCELERATION_DUE_TO_GRAVITY, -1.5, 1.5))
        self.cruise_throttle, self.cruise_brake, self.cruise_rpm = self.long_controller.update(actuators.accel + accel_due_to_pitch,
                                                                                               CS.out.vEgo)
      else:
        self.long_controller.reset()
        self.cruise_throttle = CarControllerParams.THROTTLE_INACTIVE
        self.cruise_brake = CarControllerParams.BRAKE_MIN
        self.cruise_rpm = CarControllerParams.RPM_MIN

    cruise_throttle, cruise_brake, cruise_rpm = self.cruise_throttle, self.cruise_brake, self.cruise_rpm

    # *** alerts and pcm cancel ***
    if self.CP.flags & SubaruFlags.PREGLOBAL:
      if self.frame % 5 == 0:
        # 1 = main, 2 = set shallow, 3 = set deep, 4 = resume shallow, 5 = resume deep
        # disengage ACC when OP is disengaged
        if pcm_cancel_cmd:
          cruise_button = 1
        # turn main on if off and past start-up state
        elif not CS.out.cruiseState.available and CS.ready:
          cruise_button = 1
        else:
          cruise_button = CS.cruise_button

        # unstick previous mocked button press
        if cruise_button == 1 and self.cruise_button_prev == 1:
          cruise_button = 0
        self.cruise_button_prev = cruise_button

        can_sends.append(subarucan.create_preglobal_es_distance(self.packer, cruise_button, CS.es_distance_msg))

    else:
      if self.frame % 10 == 0:
        can_sends.append(subarucan.create_es_dashstatus(self.packer, self.frame // 10, CS.es_dashstatus_msg, CC.enabled,
                                                        self.CP.openpilotLongitudinalControl, CC.longActive, hud_control.leadVisible))

        can_sends.append(subarucan.create_es_lkas_state(self.packer, self.frame // 10, CS.es_lkas_state_msg, CC.enabled, hud_control.visualAlert,
                                                        hud_control.leftLaneVisible, hud_control.rightLaneVisible,
                                                        hud_control.leftLaneDepart, hud_control.rightLaneDepart))

        if self.CP.flags & SubaruFlags.SEND_INFOTAINMENT:
          can_sends.append(subarucan.create_es_infotainment(self.packer, self.frame // 10, CS.es_infotainment_msg, hud_control.visualAlert))

      if self.CP.openpilotLongitudinalControl:
        if self.frame % LONG_STEP == 0:
          can_sends.append(subarucan.create_es_status(self.packer, self.frame // 5, CS.es_status_msg,
                                                      self.CP.openpilotLongitudinalControl, CC.longActive, cruise_rpm))

          can_sends.append(subarucan.create_es_brake(self.packer, self.frame // 5, CS.es_brake_msg,
                                                     self.CP.openpilotLongitudinalControl, CC.longActive, cruise_brake))

          can_sends.append(subarucan.create_es_distance(self.packer, self.frame // 5, CS.es_distance_msg, 0, pcm_cancel_cmd,
                                                        self.CP.openpilotLongitudinalControl, cruise_brake > 0, cruise_throttle))
      else:
        if pcm_cancel_cmd:
          if not (self.CP.flags & SubaruFlags.HYBRID):
            bus = CanBus.alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else CanBus.main
            can_sends.append(subarucan.create_es_distance(self.packer, CS.es_distance_msg["COUNTER"] + 1, CS.es_distance_msg, bus, pcm_cancel_cmd))

      if self.CP.flags & SubaruFlags.DISABLE_EYESIGHT:
        # Tester present (keeps eyesight disabled)
        if self.frame % 100 == 0:
          can_sends.append(make_tester_present_msg(GLOBAL_ES_ADDR, CanBus.camera, suppress_response=True))

        # Create all of the other eyesight messages to keep the rest of the car happy when eyesight is disabled
        if self.frame % 5 == 0:
          can_sends.append(subarucan.create_es_highbeamassist(self.packer))

        if self.frame % 10 == 0:
          can_sends.append(subarucan.create_es_static_1(self.packer))

        if self.frame % 2 == 0:
          can_sends.append(subarucan.create_es_static_2(self.packer))

    new_actuators = actuators.as_builder()
    new_actuators.torque = self.apply_torque_last / self.p.STEER_MAX
    new_actuators.torqueOutputCan = self.apply_torque_last

    self.frame += 1
    return new_actuators, can_sends
