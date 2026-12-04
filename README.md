# Underground Drainage and Sewer Inspection Rover

Built by **Team Hail Mary, SJCE**, for **SUSTAINIQ 2026**. This prototype lets an operator drive through a drain, aim the camera at a pipe wall and inspect suspected defects from a Python dashboard.

The dashboard runs YOLO on the USB feed to flag features such as cracks, debris and joint offsets. Depth Anything V2 estimates relative depth, while simulated neuromorphic vision and optical flow show changes between frames.

The Arduino Uno controls the wheels, camera mount and three-servo inspection arm. A Raspberry Pi streams a second camera angle so the operator can watch both views while positioning the arm.

| Rover prototype | CAD assembly |
| --- | --- |
| ![Assembled rover showing the wheels and camera mount](images/IMG20261204000619.jpg) | ![CAD view of the chassis, camera mount and inspection arm](images/Screenshot%202026-12-03%20105910.png) |

## Run the dashboard

1. Connect the Uno and USB camera to the PC. Put the PC and `fruitpi` on the same Wi-Fi for the Pi feed.
2. For a new Uno, install **AccelStepper** and **Adafruit PWM Servo Driver Library** with its **Adafruit BusIO** dependency in Arduino IDE. Upload [camera_mount.ino](firmware/camera_mount/camera_mount.ino) and close Serial Monitor.
3. Open [dashboard.py](dashboard.py) in PyCharm and click **Run**. On **Navigation**, select the Uno’s COM port and click **Connect**. Select the USB camera and click **Start USB**. The Pi feed connects automatically.

On the configured Windows PC, you can also launch from this directory with `.\.venv\Scripts\python.exe dashboard.py`. For a fresh installation, create `.venv`, install [requirements.txt](requirements.txt), and place the Hugging Face `depth-anything/Depth-Anything-V2-Small-hf` model files in `models/depth-anything-v2-small/`. Depth inference uses CUDA when available.

## Dashboard

| Tab | What it shows |
| --- | --- |
| **Navigation** | USB camera, relative depth, COM port, drive controls, and pan and tilt speed sliders. |
| **Analysis** | Relative depth, simulated neuromorphic vision and optical flow from the USB camera. |
| **Inspection** | YOLO object detection on the USB feed using `model/best.pt`, alongside the Pi camera and mouse-controlled arm workspace. |

| Navigation | Analysis |
| --- | --- |
| ![USB feed beside its relative depth map](images/Screenshot%202026-12-04%20041439.png) | ![Depth, brightness changes and optical flow in the Analysis tab](images/Screenshot%202026-12-04%20041455.png) |

### YOLO object detection

On **Inspection**, YOLO draws a box around each predicted feature and displays its class and confidence. In this USB camera demo, the model labels a crack with a score of **0.80**, a joint offset with **0.29** and a utility intrusion with **0.25**.

![Inspection tab with three labeled YOLO predictions over a pipe image](images/Screenshot%202026-12-04%20103547.png)

### Neuromorphic vision and optical flow

On **Analysis**, the upper view below simulates an event camera by marking pixels that brighten or darken between USB frames in red and blue. The lower view uses yellow optical-flow arrows to show which way tracked features moved across the image.

![Red and blue brightness-change events above yellow optical-flow arrows tracking facial features](images/Screenshot%202026-12-04%20100934.png)

## Controls

| Input | Action |
| --- | --- |
| **W / S** | Drive forward / reverse. |
| **A / D** | Turn left / right. Combine with W or S to steer. |
| **← / →** | Pan the camera left / right. |
| **↑ / ↓** | Tilt the camera **down / up** with the current servo mounting. |
| **Left-click and drag in the blue arm workspace** | Position the wrist in Inspection. Release to hold. |
| **Space / Esc** | Stop motion / stop motion and disable the stepper driver. |

WASD and the arrow keys work together in every tab. Releasing a key stops its motion. Switching tabs or losing window focus stops active movement.

## Hardware connections

| Chassis viewed from above | Matching CAD view |
| --- | --- |
| ![Wheel layout and electronics on the assembled chassis](images/IMG20261204000641.jpg) | ![Top view of the wheel positions relative to the chassis rails](images/Screenshot%202026-12-03%20103240.png) |

| Raised arm from the side | Raised arm from the front | Annotated chassis layout |
| --- | --- | --- |
| ![Side view showing the arm extended above the rover](images/IMG20261204000759.jpg) | ![Front view showing the raised arm relative to the wheels](images/IMG20261204000802.jpg) | ![Top-view CAD drawing with a red line across the chassis](images/Screenshot%202026-12-03%20170500.png) |

| Device | Connection |
| --- | --- |
| Camera pan stepper | CNC shield Z socket with A4988. STEP D4, DIR D7, shared ENABLE D8. Only the middle microstep jumper is installed. |
| PCA9685 servo board | I²C address `0x40`. SDA A4, SCL A5. Channel **0** camera tilt, **1** shoulder, **2** elbow, **3** wrist. |
| L298N wheel driver | IN1 D9 (X+ signal), IN2 A0 (Abort), IN3 D10 (Y+ signal), IN4 A1 (Hold). Both driver channels must be enabled. |

Power the servos from a regulated supply rated for their combined load and connect its ground to the Uno ground. The [arm solver](arm_ik.py) uses 20 cm and 10 cm links. The camera pan has unrestricted rotation, so its physical travel depends on cable clearance.

## Pi camera

Run [pi_stream.py](pi_stream.py) for a standalone viewer. The default MJPEG endpoint is `http://fruitpi:8080/stream`. Set `PI_STREAM_URL` in PyCharm if the address changes. To check the server on the Pi, run `systemctl --user status sustainiq-pi-camera.service` as `piuser`.
