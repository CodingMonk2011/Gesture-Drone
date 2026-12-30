
import math

from direct.showbase.ShowBase import ShowBase
from direct.showbase.ShowBaseGlobal import globalClock
from direct.gui.OnscreenText import OnscreenText
from direct.task import Task

from panda3d.core import AmbientLight, DirectionalLight

from vision.hand_tracker import HandTracker


class VirtualDroneApp(ShowBase):

    def __init__(self):

        super().__init__()

        self.hand_tracker = None

        self.disableMouse()
        self.setBackgroundColor(0.06, 0.08, 0.13, 1)

        # Initialize webcam recognition
        self.hand_tracker = HandTracker()

        # --------------------------------
        # CAMERA
        # --------------------------------

        self.camera_views = ["FIXED", "FRONT", "TOP"]
        self.camera_view_index = 0

        self.camera.setPos(0, -16, 8)
        self.camera.lookAt(0, 0, 0)

        # --------------------------------
        # LIGHTING
        # --------------------------------

        ambient = AmbientLight("ambient")
        ambient.setColor((0.7, 0.7, 0.7, 1))

        self.render.setLight(
            self.render.attachNewNode(ambient)
        )

        directional = DirectionalLight("directional")
        directional.setColor((0.8, 0.8, 0.8, 1))

        light_node = self.render.attachNewNode(directional)
        light_node.setHpr(-45, -45, 0)

        self.render.setLight(light_node)

        # --------------------------------
        # VIRTUAL DRONE MODEL
        # --------------------------------

        self.virtual_drone = self.render.attachNewNode(
            "virtual_drone"
        )

        # Central body
        body = self.loader.loadModel("models/box")
        body.setTextureOff(1)
        body.setScale(0.5, 0.65, 0.2)
        body.setColor(0.1, 0.4, 0.95, 1)
        body.reparentTo(self.virtual_drone)

        # Horizontal arm
        arm_x = self.loader.loadModel("models/box")
        arm_x.setTextureOff(1)
        arm_x.setScale(1.5, 0.1, 0.07)
        arm_x.setPos(0, 0, 0.2)
        arm_x.setColor(0.8, 0.85, 0.95, 1)
        arm_x.reparentTo(self.virtual_drone)

        # Vertical arm
        arm_y = self.loader.loadModel("models/box")
        arm_y.setTextureOff(1)
        arm_y.setScale(0.1, 1.5, 0.07)
        arm_y.setPos(0, 0, 0.2)
        arm_y.setColor(0.8, 0.85, 0.95, 1)
        arm_y.reparentTo(self.virtual_drone)

        # Rotor markers
        for x in [-1.3, 1.3]:
            for y in [-1.3, 1.3]:

                rotor = self.loader.loadModel("models/box")
                rotor.setTextureOff(1)
                rotor.setScale(0.3, 0.3, 0.08)
                rotor.setPos(x, y, 0.2)
                rotor.setColor(0.2, 0.8, 0.9, 1)
                rotor.reparentTo(self.virtual_drone)

        # --------------------------------
        # VIRTUAL MOVEMENT
        # --------------------------------

        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

        self.speed = 2.0
        self.velocity = (0.0, 0.0, 0.0)

        # --------------------------------
        # VIRTUAL INTERFACE
        # --------------------------------

        self.setting_value = 0.5
        self.selected_item = "NONE"

        self.title = OnscreenText(
            text="GESTUREDRONE - VIRTUAL SIMULATOR",
            pos=(-1.25, 0.9),
            scale=0.055,
            fg=(1, 1, 1, 1),
            align=0
        )

        self.status = OnscreenText(
            text="WAITING FOR HAND",
            pos=(-1.25, 0.8),
            scale=0.045,
            fg=(0.3, 1, 0.5, 1),
            align=0
        )

        self.position_text = OnscreenText(
            text="POSITION: X=0.00 Y=0.00 Z=0.00",
            pos=(-1.25, 0.7),
            scale=0.04,
            fg=(1, 1, 1, 1),
            align=0
        )

        self.interface_text = OnscreenText(
            text="VIEW: FIXED | SETTING: 50% | SELECTED: NONE",
            pos=(-1.25, 0.58),
            scale=0.035,
            fg=(0.3, 0.9, 1, 1),
            align=0
        )

        self.instructions = OnscreenText(
            text="OPEN PALM: MOVE | FIST: STOP | THUMBS UP: CONFIRM | V: VIEW | POINT: SELECT | PINCH: ADJUST",
            pos=(0, -0.9),
            scale=0.028,
            fg=(0.8, 0.8, 0.8, 1)
        )

        # --------------------------------
        # EVENTS
        # --------------------------------

        self.accept("escape", self.close_application)

        self.taskMgr.add(
            self.update_from_camera,
            "update_from_camera"
        )

    # ====================================
    # COMMAND PROCESSING
    # ====================================

    def apply_command(self, command_data):

        command = command_data.get("command", "NO_COMMAND")

        # THUMBS UP: CONFIRM
        if command == "CONFIRM":

            self.velocity = (0.0, 0.0, 0.0)

            self.status.setText(
                f"CONFIRMED: {self.selected_item}"
            )

            return

        # VICTORY: CHANGE CAMERA VIEW
        if command == "CHANGE_VIEW":

            self.velocity = (0.0, 0.0, 0.0)

            self.camera_view_index = (
                self.camera_view_index + 1
            ) % len(self.camera_views)

            view = self.camera_views[self.camera_view_index]

            self.status.setText(f"CAMERA VIEW: {view}")
            self.update_interface_text()

            return

        # POINTING: SELECT INTERFACE ITEM
        if command == "SELECT":

            self.velocity = (0.0, 0.0, 0.0)

            pointer_y = command_data.get("pointer_y", 0.5)

            if pointer_y < 0.33:
                self.selected_item = "CAMERA"

            elif pointer_y < 0.66:
                self.selected_item = "SETTING"

            else:
                self.selected_item = "STATUS"

            self.status.setText(
                f"SELECTED: {self.selected_item}"
            )

            self.update_interface_text()

            return

        # PINCH: ADJUST VIRTUAL SETTING
        if command == "ADJUST":

            self.velocity = (0.0, 0.0, 0.0)

            self.setting_value = command_data.get(
                "value",
                self.setting_value
            )

            self.setting_value = max(
                0.0,
                min(1.0, self.setting_value)
            )

            self.status.setText(
                f"SETTING: {self.setting_value * 100:.0f}%"
            )

            self.update_interface_text()

            return

        # STOP, NEUTRAL, NO COMMAND
        if command in ("STOP", "NEUTRAL", "NO_COMMAND"):

            self.velocity = (0.0, 0.0, 0.0)

            if command == "STOP":
                self.status.setText("STATUS: STOPPED")

            elif command == "NEUTRAL":
                self.status.setText("STATUS: NEUTRAL")

            else:
                self.status.setText("WAITING FOR HAND")

            return

        # DEPTH MOVEMENT
        if command == "TOWARD_CAMERA":

            self.velocity = (0.0, -self.speed, 0.0)
            self.status.setText("MOVING: TOWARD CAMERA")

            return

        if command == "AWAY_FROM_CAMERA":

            self.velocity = (0.0, self.speed, 0.0)
            self.status.setText("MOVING: AWAY FROM CAMERA")

            return

        # HORIZONTAL AND VERTICAL MOVEMENT
        directions = command.split("_")

        dx = 0.0
        dz = 0.0

        if "RIGHT" in directions:
            dx += 1.0

        if "LEFT" in directions:
            dx -= 1.0

        if "UP" in directions:
            dz += 1.0

        if "DOWN" in directions:
            dz -= 1.0

        # Normalize diagonal movement
        magnitude = math.sqrt(dx ** 2 + dz ** 2)

        if magnitude > 0:

            dx /= magnitude
            dz /= magnitude

            self.velocity = (
                dx * self.speed,
                0.0,
                dz * self.speed
            )

            self.status.setText(f"MOVING: {command}")

        else:

            self.velocity = (0.0, 0.0, 0.0)
            self.status.setText("UNKNOWN COMMAND")

    # ====================================
    # UPDATE INTERFACE
    # ====================================

    def update_interface_text(self):

        view = self.camera_views[self.camera_view_index]

        self.interface_text.setText(
            f"VIEW: {view} | "
            f"SETTING: {self.setting_value * 100:.0f}% | "
            f"SELECTED: {self.selected_item}"
        )

    # ====================================
    # UPDATE CAMERA
    # ====================================

    def update_camera_view(self):

        view = self.camera_views[self.camera_view_index]

        if view == "FIXED":

            # Camera stays in one position
            self.camera.setPos(0, -16, 8)
            self.camera.lookAt(0, 0, 0)

        elif view == "FRONT":

            self.camera.setPos(0, -18, 2)
            self.camera.lookAt(0, 0, 0)

        elif view == "TOP":

            self.camera.setPos(0, 0, 20)
            self.camera.setHpr(0, -90, 0)

    # ====================================
    # MAIN UPDATE LOOP
    # ====================================

    def update_from_camera(self, task):

        # Get latest validated virtual command
        command_data = self.hand_tracker.update()

        # Process command
        self.apply_command(command_data)

        # Calculate elapsed time
        dt = min(globalClock.getDt(), 0.05)

        # Update virtual position
        self.x += self.velocity[0] * dt
        self.y += self.velocity[1] * dt
        self.z += self.velocity[2] * dt

        # Simulation boundaries
        self.x = max(-4, min(4, self.x))
        self.y = max(-4, min(4, self.y))
        self.z = max(-3, min(3, self.z))

        # Update virtual object
        self.virtual_drone.setPos(
            self.x,
            self.y,
            self.z
        )

        # Update camera
        self.update_camera_view()

        # Update position display
        self.position_text.setText(
            f"POSITION: X={self.x:.2f} "
            f"Y={self.y:.2f} "
            f"Z={self.z:.2f}"
        )

        return Task.cont

    # ====================================
    # CLEANUP
    # ====================================

    def close_application(self):

        tracker = self.hand_tracker

        if tracker is not None:

            self.hand_tracker = None
            tracker.close()

        self.userExit()


# ========================================
# START APPLICATION
# ========================================

app = VirtualDroneApp()
app.run()
