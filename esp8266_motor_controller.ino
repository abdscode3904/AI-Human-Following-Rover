#include <ESP8266WiFi.h>
#include <WiFiUdp.h>
#include <ArduinoJson.h>
#include <ESP8266mDNS.h>

// =====================================================
// BARI CAM - FLEXIBLE IP MOTOR CONTROLLER
// DHCP + mDNS + UDP JSON
// Compatible with the latest Python human.py
// =====================================================

// ---------------- WIFI ----------------

const char* WIFI_SSID = "Airtel......";
const char* WIFI_PASSWORD = "12345678";

const char* HOSTNAME = "baricam-wemos";

// ---------------- UDP -----------------

WiFiUDP udp;

const unsigned int UDP_PORT = 4210;

// ---------------- MOTOR PINS ----------------

#define LEFT_IN1  D1
#define LEFT_IN2  D2

#define RIGHT_IN1 D5
#define RIGHT_IN2 D6

// ---------------- MOTOR SETTINGS ----------------

const float LEFT_CAL = 1.00;
const float RIGHT_CAL = 1.04;

const int PWM_MAX = 1023;

const int MIN_COMMAND = 35;
const int MAX_COMMAND = 145;

const int MIN_PWM = 350;

// ---------------- WATCHDOG ----------------

const unsigned long WATCHDOG_TIME = 700;

unsigned long lastCommandTime = 0;

// ---------------- CONNECTION ----------------

bool mdnsStarted = false;

// =====================================================
// MOTOR CONTROL
// =====================================================

int commandToPWM(int command) {

  command = abs(command);

  if (command < MIN_COMMAND) {
    return 0;
  }

  command = constrain(command, MIN_COMMAND, MAX_COMMAND);

  int pwm = map(
    command,
    MIN_COMMAND,
    MAX_COMMAND,
    MIN_PWM,
    PWM_MAX
  );

  return constrain(pwm, MIN_PWM, PWM_MAX);
}


void setMotor(
  int pinA,
  int pinB,
  int speedValue,
  float calibration
) {

  float calibratedSpeed = speedValue * calibration;

  int speed = constrain(
    (int)round(calibratedSpeed),
    -MAX_COMMAND,
    MAX_COMMAND
  );

  if (abs(speed) < MIN_COMMAND) {
    analogWrite(pinA, 0);
    analogWrite(pinB, 0);

    digitalWrite(pinA, LOW);
    digitalWrite(pinB, LOW);

    return;
  }

  int pwm = commandToPWM(speed);

  if (speed > 0) {
    analogWrite(pinA, pwm);
    analogWrite(pinB, 0);
  }
  else {
    analogWrite(pinA, 0);
    analogWrite(pinB, pwm);
  }
}


void driveMotors(int leftSpeed, int rightSpeed) {

  leftSpeed = constrain(
    leftSpeed,
    -MAX_COMMAND,
    MAX_COMMAND
  );

  rightSpeed = constrain(
    rightSpeed,
    -MAX_COMMAND,
    MAX_COMMAND
  );

  setMotor(
    LEFT_IN1,
    LEFT_IN2,
    leftSpeed,
    LEFT_CAL
  );

  setMotor(
    RIGHT_IN1,
    RIGHT_IN2,
    rightSpeed,
    RIGHT_CAL
  );
}


void stopMotors() {

  analogWrite(LEFT_IN1, 0);
  analogWrite(LEFT_IN2, 0);

  analogWrite(RIGHT_IN1, 0);
  analogWrite(RIGHT_IN2, 0);

  digitalWrite(LEFT_IN1, LOW);
  digitalWrite(LEFT_IN2, LOW);

  digitalWrite(RIGHT_IN1, LOW);
  digitalWrite(RIGHT_IN2, LOW);
}

// =====================================================
// WIFI CONNECTION
// =====================================================

void connectWiFi() {

  WiFi.mode(WIFI_STA);

  // Automatically assigned IP from router/hotspot
  WiFi.hostname(HOSTNAME);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to WiFi");

  while (WiFi.status() != WL_CONNECTED) {

    delay(500);
    Serial.print(".");

  }

  Serial.println();

  Serial.println("WiFi connected!");

  Serial.print("Assigned IP: ");
  Serial.println(WiFi.localIP());

  Serial.print("Hostname: ");
  Serial.print(HOSTNAME);
  Serial.println(".local");

  // Start mDNS hostname
  if (MDNS.begin(HOSTNAME)) {

    mdnsStarted = true;

    MDNS.addService("http", "tcp", 80);

    Serial.println("mDNS started successfully");

  }
  else {

    Serial.println("mDNS startup failed");

  }

  // Start UDP listener
  udp.begin(UDP_PORT);

  Serial.print("UDP listening on port: ");
  Serial.println(UDP_PORT);

  lastCommandTime = millis();
}

// =====================================================
// UDP RESPONSE
// =====================================================

void sendReply(
  IPAddress remoteIP,
  unsigned int remotePort,
  const char* status,
  const char* sid,
  int seq
) {

  JsonDocument response;

  response["status"] = status;
  response["sid"] = sid;
  response["seq"] = seq;

  char buffer[200];

  size_t length = serializeJson(
    response,
    buffer,
    sizeof(buffer)
  );

  udp.beginPacket(remoteIP, remotePort);

  udp.write(
    (const uint8_t*)buffer,
    length
  );

  udp.endPacket();
}

// =====================================================
// UDP COMMAND PROCESSING
// =====================================================

void processUDP() {

  int packetSize = udp.parsePacket();

  if (packetSize <= 0) {
    return;
  }

  IPAddress remoteIP = udp.remoteIP();

  unsigned int remotePort = udp.remotePort();

  char packet[400];

  int len = udp.read(
    packet,
    sizeof(packet) - 1
  );

  if (len <= 0) {
    return;
  }

  packet[len] = '\0';

  JsonDocument doc;

  DeserializationError error = deserializeJson(
    doc,
    packet
  );

  if (error) {

    Serial.println("Invalid JSON packet");

    return;
  }

  const char* cmd = doc["cmd"] | "";

  const char* sid = doc["sid"] | "";

  int seq = doc["seq"] | 0;

  // ---------------- PING ----------------

  if (strcmp(cmd, "PING") == 0) {

    sendReply(
      remoteIP,
      remotePort,
      "PONG",
      sid,
      seq
    );

    return;
  }

  // ---------------- STOP ----------------

  if (strcmp(cmd, "STOP") == 0) {

    stopMotors();

    lastCommandTime = millis();

    sendReply(
      remoteIP,
      remotePort,
      "STOPPED",
      sid,
      seq
    );

    return;
  }

  // ---------------- DRIVE ----------------

  if (strcmp(cmd, "DRIVE") == 0) {

    int leftSpeed = doc["left"] | 0;

    int rightSpeed = doc["right"] | 0;

    leftSpeed = constrain(
      leftSpeed,
      -MAX_COMMAND,
      MAX_COMMAND
    );

    rightSpeed = constrain(
      rightSpeed,
      -MAX_COMMAND,
      MAX_COMMAND
    );

    driveMotors(
      leftSpeed,
      rightSpeed
    );

    lastCommandTime = millis();

    sendReply(
      remoteIP,
      remotePort,
      "OK",
      sid,
      seq
    );

    return;
  }
}

// =====================================================
// SAFETY WATCHDOG
// =====================================================

void checkWatchdog() {

  if (
    millis() - lastCommandTime > WATCHDOG_TIME
  ) {

    stopMotors();

  }
}

// =====================================================
// SETUP
// =====================================================

void setup() {

  Serial.begin(115200);

  delay(500);

  pinMode(LEFT_IN1, OUTPUT);
  pinMode(LEFT_IN2, OUTPUT);

  pinMode(RIGHT_IN1, OUTPUT);
  pinMode(RIGHT_IN2, OUTPUT);

  analogWriteRange(PWM_MAX);
  analogWriteFreq(1000);

  stopMotors();

  Serial.println();
  Serial.println("==============================");
  Serial.println(" BARI CAM MOTOR CONTROLLER");
  Serial.println(" DHCP + mDNS + UDP");
  Serial.println("==============================");

  connectWiFi();
}

// =====================================================
// MAIN LOOP
// =====================================================

void loop() {

  if (WiFi.status() != WL_CONNECTED) {

    stopMotors();

    mdnsStarted = false;

    connectWiFi();

  }

  if (mdnsStarted) {
    MDNS.update();
  }

  processUDP();

  checkWatchdog();

  yield();
}