from pymavlink import mavutil, mavwp
import time


class UAVBackend:
    def __init__(self, connection_string):
        self.connection_string = connection_string
        self.master = None

        self.original_mission = None
        self.interrupt_mission = None

        self.resume_wp = 0  # important: saved waypoint index

    # -------------------------
    # CONNECT
    # -------------------------
    def connect(self):
        self.master = mavutil.mavlink_connection(self.connection_string)
        self.master.wait_heartbeat()
        print("Connected to UAV")

    # -------------------------
    # DOWNLOAD ORIGINAL MISSION
    # -------------------------
    def download_original_mission(self):
        loader = mavwp.MAVWPLoader()

        self.master.waypoint_request_list_send()
        count = self.master.recv_match(type='MISSION_COUNT', blocking=True)

        for i in range(count.count):
            self.master.waypoint_request_send(i)
            msg = self.master.recv_match(
                type=['MISSION_ITEM', 'MISSION_ITEM_INT'],
                blocking=True
            )
            loader.add(msg)

        self.original_mission = loader
        print("Original mission saved")

    # -------------------------
    # GET CURRENT WAYPOINT
    # -------------------------
    def get_current_wp(self):
        msg = self.master.recv_match(type='MISSION_CURRENT', blocking=True, timeout=2)
        if msg:
            return msg.seq
        return 0

    # -------------------------
    # BUILD INTERRUPT MISSION
    # -------------------------
    def build_interrupt_mission(self, lat, lon, alt):
        loader = mavwp.MAVWPLoader()
        seq = 0

        # target waypoint (from thumbnail)
        loader.add(
            mavutil.mavlink.MAVLink_mission_item_message(
                self.master.target_system,
                self.master.target_component,
                seq,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                mavutil.mavlink.MAV_CMD_NAV_WAYPOINT,
                0, 1,
                0, 0, 0, 0,
                lat, lon, alt
            )
        )
        seq += 1

        # servo action AFTER waypoint
        loader.add(
            mavutil.mavlink.MAVLink_mission_item_message(
                self.master.target_system,
                self.master.target_component,
                seq,
                mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0, 1,
                5, 1500,
                0, 0, 0, 0, 0
            )
        )

        self.interrupt_mission = loader
        print("Interrupt mission built")

    # -------------------------
    # UPLOAD MISSION
    # -------------------------
    def upload_mission(self, loader):
        self.master.mav.mission_clear_all_send(
            self.master.target_system,
            self.master.target_component
        )

        self.master.mav.mission_count_send(
            self.master.target_system,
            self.master.target_component,
            loader.count()
        )

        for i in range(loader.count()):
            req = self.master.recv_match(type='MISSION_REQUEST', blocking=True)
            wp = loader.wp(req.seq)

            self.master.mav.mission_item_send(
                self.master.target_system,
                self.master.target_component,
                wp.seq,
                wp.frame,
                wp.command,
                wp.current,
                wp.autocontinue,
                wp.param1,
                wp.param2,
                wp.param3,
                wp.param4,
                wp.x,
                wp.y,
                wp.z
            )

    # -------------------------
    # WAIT INTERRUPT END
    # -------------------------
    def wait_interrupt_complete(self):
        count = self.interrupt_mission.count()

        while True:
            msg = self.master.recv_match(type='MISSION_CURRENT', blocking=True)

            if msg.seq >= count - 1:
                return

    # -------------------------
    # START INTERRUPT (MAIN FUNCTION)
    # -------------------------
    def start_interrupt(self, lat, lon, alt):

        # save original mission once
        if self.original_mission is None:
            self.download_original_mission()

        # save current WP BEFORE interrupt
        self.resume_wp = self.get_current_wp()

        print("BRAKE 2 sec")
        self.master.set_mode_apm(17)
        time.sleep(2)

        # build + upload interrupt mission
        self.build_interrupt_mission(lat, lon, alt)
        self.upload_mission(self.interrupt_mission)

        self.master.set_mode_auto()

        # run interrupt mission
        self.wait_interrupt_complete()

        print("Interrupt finished → BRAKE")
        self.master.set_mode_apm(17)

        # notify GUI (if exists)
        if hasattr(self, "gui_callback"):
            self.gui_callback()

    # -------------------------
    # RESTORE + RESUME ORIGINAL
    # -------------------------
    def restore_and_resume(self):

        print("Restoring original mission")

        self.upload_mission(self.original_mission)

        self.master.mav.mission_set_current_send(
            self.master.target_system,
            self.master.target_component,
            self.resume_wp
        )

        self.master.set_mode_auto()