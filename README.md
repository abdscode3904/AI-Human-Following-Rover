\# LOW-COST AI-BASED HUMAN-FOLLOWING ROVER



\### Real-Time Human Detection, Tracking and Autonomous Following



\## Project Overview



This project focuses on developing a low-cost AI-based human-following rover using computer vision, deep learning, and wireless motor control.



The rover uses a mobile phone camera to capture live video. A laptop processes the video using YOLO-based human detection and a person-tracking algorithm.



After the user selects a person, the system tracks that selected individual and controls the rover's movement according to their position and distance.



The objective is to demonstrate an affordable approach to autonomous human-following robotics using accessible hardware and software.



\## Problem Statement



Develop a cost-effective autonomous robotic system capable of detecting, selecting, tracking, and following a human in real time while maintaining controlled movement and safe stopping behaviour.



\## Key Features



\- Real-time human detection using YOLO11n.

\- Manual selection of the person to follow.

\- Appearance-based person tracking.

\- Target identity verification after temporary tracking loss.

\- Smooth steering and acceleration control.

\- Distance-based stopping and resuming.

\- Wireless UDP communication.

\- ESP8266-based motor control.

\- Watchdog-based motor safety.

\- Automatic recording of the detection and tracking display.



\## System Architecture



Mobile Phone Camera

↓

Live Camera Stream

↓

Laptop – Python and OpenCV

↓

YOLO11n Human Detection

↓

Person Selection and Tracking

↓

Following and Steering Controller

↓

Wireless UDP Communication

↓

ESP8266 (LOLIN Wemos D1 Mini)

↓

L298N Motor Driver

↓

DC Geared Motors

↓

Rover Movement



\## Hardware Components



\- LOLIN Wemos D1 Mini (ESP8266)

\- L298N Motor Driver

\- DC Geared Motors

\- Mobile Phone Camera

\- Motor Power Battery

\- Rover Chassis

\- Laptop for AI processing



\## Software and Technologies



\- Python

\- YOLO11n

\- Ultralytics

\- OpenCV

\- PyTorch

\- NumPy

\- ESP8266 Arduino Core

\- ArduinoJson

\- UDP Communication

\- mDNS



\## Hardware and Motor Control



The ESP8266 receives JSON commands over UDP from the Python application.



The motor driver is controlled through these connections:



| ESP8266 Pin | L298N Connection |

|---|---|

| D1 | Left motor input 1 |

| D2 | Left motor input 2 |

| D5 | Right motor input 1 |

| D6 | Right motor input 2 |



The Arduino firmware handles:



\- Wi-Fi connection.

\- UDP communication.

\- Motor direction and speed control.

\- Left and right motor calibration.

\- Watchdog-based automatic motor stopping.



\## Project Files



AI-Human-Following-Rover/

│

├── Working Video 1

├── Working Video 2

├── README.md

├── requirements.txt

├── Image 1

├── Image of Structure

├── human\_following.py

└── esp8266\_motor\_controller.ino

\## Installation and Setup



\### 1. Clone the Repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_LINK

```



\### 2. Install Python Dependencies



```bash

pip install -r requirements.txt

```



\### 3. Configure the Camera



Update the camera URL in `human\_following.py`:



```python

CAMERA\_URL = "http://YOUR\_PHONE\_IP:4747/video"

```



\### 4. Configure ESP8266



Upload `esp8266\_motor\_controller.ino` to the LOLIN Wemos D1 Mini.



Configure the Wi-Fi credentials in the Arduino sketch.



Check the ESP8266 IP address using the Arduino Serial Monitor and update `WEMOS\_IP` in the Python program to match the assigned IP address.



\### 5. Run the Python Program



Ensure that the YOLO model file `yolo11n.pt` is available or can be downloaded by Ultralytics.



Run:



```bash

python human\_following.py

```



\## Controls



| Key / Action | Function |

|---|---|

| Mouse click | Select the person to follow |

| SPACE | Emergency manual stop |

| R | Unlock and select another person |

| Q / ESC | Exit the application |



\## Working Demonstration



The repository includes a video demonstrating the actual rover's human-following operation.



\*\*Video:\*\* `videos/working\_video.mp4`



\## Real-World Applications



Potential applications include:



\- Industrial material transportation.

\- Warehouse assistance.

\- Carrying tools and equipment.

\- Personal assistance robotics.

\- Autonomous service robots.



\## Future Improvements



\- Voice interaction.

\- Edge AI deployment.

\- Advanced obstacle avoidance.

\- Improved tracking in crowded environments.

\- Autonomous navigation capabilities.



\## Project Objective



To demonstrate how artificial intelligence, computer vision, embedded systems, and affordable hardware can be integrated to develop practical autonomous robotic solutions.



\---



\*\*Developed as a Robotics and AI Engineering Project.\*\*

