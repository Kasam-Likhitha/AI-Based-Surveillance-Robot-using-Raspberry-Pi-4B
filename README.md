AI-Based Surveillance Robot using Raspberry Pi 4B
An educational mobile robot that streams live USB-camera video, detects people using a YOLOv8 Nano ONNX model, and stops when a person or nearby obstacle is detected.
Features
- Live USB camera feed using OpenCV
- YOLOv8 ONNX person detection (COCO person class ID 0)
- Forward patrol when no person or nearby obstacle is detected
- Automatic motor stop when a person is detected
- HC-SR04 ultrasonic obstacle stop
- LED and active-buzzer alert when a person is detected
- Browser dashboard with live MJPEG video on port 8082
Hardware
- Raspberry Pi 4B and USB camera
- L298N motor driver and four DC motors
- Motor battery and separate regulated Raspberry Pi power supply
- HC-SR04 ultrasonic sensor
- LED with 220Ω resistor and active buzzer
GPIO connections (BCM numbering)
Function	BCM GPIO	Physical pin
L298N IN1	17	11
L298N IN2	27	13
L298N IN3	22	15
L298N IN4	23	16
L298N ENA	12	32
L298N ENB	13	33
HC-SR04 TRIG	5	29
HC-SR04 ECHO	6	31
LED (through 220Ω resistor)	19	35
Active buzzer control	26	37


Connect left motors to OUT1/OUT2 and right motors to OUT3/OUT4. If a motor pair runs backwards, reverse its two output wires.
Electrical precautions
- Raspberry Pi GPIO is 3.3V only. Never connect HC-SR04 ECHO directly to a Pi GPIO. Use a resistor voltage divider or a suitable 3.3V level shifter.
- Connect Raspberry Pi GND and L298N GND together.
- Remove L298N ENA and ENB jumpers when using GPIO12 and GPIO13 for PWM speed control.
- Power the Pi from a stable regulated USB-C supply. Do not power motors from the Pi.
- Check motor voltage/current ratings. A fully charged 2-cell lithium battery can reach 8.4V; use a suitable regulator if this exceeds the motors' rating.
- Use a transistor driver if the buzzer draws more current than a GPIO can safely provide. Do not connect a high-current buzzer directly to a GPIO.
- Test with wheels lifted and keep a physical motor power switch accessible.
Software installation
On Raspberry Pi OS:
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-gpiozero python3-lgpio python3-flask
The script expects your model at:
/home/likhitha/surveillance_robot/yolov8n_new.onnx
Edit MODEL_PATH near the top of surveillance_bot.py if your model is stored elsewhere.

Run:
python3 surveillance_bot.py
Find the Pi's IP address:
hostname -I
Open this address from a device on the same network:
http://PI_IP_ADDRESS:8082
Operating logic
- Person detected: motors stop, LED turns on, buzzer beeps.
- Obstacle within 25 cm: motors stop.
- No person and no nearby obstacle: robot moves forward.
The ultrasonic sensor stops the robot but this starter version does not steer around obstacles.
Model compatibility
The detector is written for a common YOLOv8 detection ONNX model exported for the 80-class COCO dataset, with person at class index 0 and the usual 84-values-per-prediction output. If your ONNX model uses a different output layout, input dimensions, or custom classes, the post-processing code may need adjustment.
Safety and limitations
This is an educational prototype, not a certified security or safety system. AI detection can miss people or produce false detections. Operate under supervision and keep the motor power switch accessible. Do not use it near stairs, roads, people, or pets without safeguards.
