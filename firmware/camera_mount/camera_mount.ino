/* Continuous camera rotation on Uno CNC shield V3 Z axis, A4988.
   Uses AccelStepper. JOG -1 / JOG 1 rotates while the host holds a key;
   STOP decelerates, OFF disables, PING keeps the 2-second watchdog alive.
   Serial protocol: <id> <command> [value], ACK/ERR <id>, STATE <mode>.
   D8 is the shared enable for all driver sockets. */
#include <AccelStepper.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

const byte STEP_PIN = 4, DIR_PIN = 7, ENABLE_PIN = 8;
const bool INVERT_DIRECTION = false;
const float MOTOR_STEPS_PER_REV = 200.0;
const float MICROSTEPS = 4.0; // A4988: MS2 high, MS1 and MS3 low
const float GEAR_RATIO = 1.0; // motor revolutions per mount revolution
const float STEPS_PER_DEGREE = MOTOR_STEPS_PER_REV * MICROSTEPS * GEAR_RATIO / 360.0;
const float MAX_STEP_RATE = 800.0;
const float ACCELERATION = 25.0 * STEPS_PER_DEGREE;
const unsigned long WATCHDOG_MS = 2000;
// L298N four-input board: channel A and B are assumed to be enabled HIGH.
// D9/D10 use PWM; A0/A1 are ordinary digital direction inputs.
const byte DRIVE_A_PWM = 9, DRIVE_A_DIR = A0, DRIVE_B_PWM = 10, DRIVE_B_DIR = A1;
const bool INVERT_DRIVE_A = false, INVERT_DRIVE_B = false;
const unsigned long DRIVE_LEASE_MS = 700;
int driveA = 0, driveB = 0;
bool driveExpired = false;
unsigned long lastDriveCommand = 0;
// PCA9685 channel 0: default 90 degrees; user-specified range 0 to 180.
const byte PCA_ADDRESS = 0x40, TILT_CHANNEL = 0;
const int SERVO_PULSE_MIN_US = 1000, SERVO_PULSE_MAX_US = 2000;
const float TILT_MIN_DEG = 0.0, TILT_MAX_DEG = 180.0, TILT_START_DEG = 90.0;
float tiltSpeedDegPerSec = 20.0;
const bool INVERT_TILT = false; // change if Up moves the camera down
Adafruit_PWMServoDriver pca(PCA_ADDRESS);
bool pcaReady = false;
int tiltDirection = 0;
float tiltAngle = TILT_START_DEG;
unsigned long lastTiltUpdate = 0;
int lastTiltCounts = -1; // Do not rewrite an unchanged PCA9685 pulse.
AccelStepper motor(AccelStepper::DRIVER, STEP_PIN, DIR_PIN);
const byte ARM_CHANNELS[] = {1, 2, 3}; // shoulder, elbow, wrist
float armAngles[] = {90, 90, 90};
float armTargets[] = {90, 90, 90};
int armCounts[] = {-1, -1, -1};
bool armMoving = false;
unsigned long lastArmUpdate = 0, lastArmCommand = 0;
bool enabled = false;
int direction = 0;
float requestedSpeed = 15.0 * STEPS_PER_DEGREE;
float actualSpeed = 0;
unsigned long lastContact = 0, lastStatus = 0, lastRamp = 0;
char input[64];
byte inputLength = 0;
bool overflowed = false;

void reply(const char *prefix, unsigned long id, const char *reason = NULL) {
  Serial.print(prefix); Serial.print(' '); Serial.print(id);
  if (reason) { Serial.print(' '); Serial.print(reason); }
  Serial.println();
}
void driveChannel(byte pwmPin, byte dirPin, int percent, bool invert) {
  if (invert) percent = -percent;
  int duty = (abs(percent) * 255L) / 100;
  if (percent == 0) {
    analogWrite(pwmPin, 0);
    digitalWrite(dirPin, LOW); // both inputs LOW: coast
  } else if (percent > 0) {
    digitalWrite(dirPin, LOW);
    analogWrite(pwmPin, duty);
  } else {
    // PWM the other input logically: HIGH/HIGH brakes, LOW/HIGH reverses.
    analogWrite(pwmPin, 255 - duty);
    digitalWrite(dirPin, HIGH);
  }
}
void stopDrive() {
  driveA = driveB = 0;
  driveChannel(DRIVE_A_PWM, DRIVE_A_DIR, 0, false);
  driveChannel(DRIVE_B_PWM, DRIVE_B_DIR, 0, false);
}
void emergencyOff() {
  armMoving = false;
  stopDrive();
  direction = 0;
  tiltDirection = 0; // Stop changing the servo target; retain holding pulse.
  actualSpeed = 0;
  motor.setSpeed(0);
  digitalWrite(ENABLE_PIN, HIGH);
  enabled = false;
}
bool number(const char *text, float &value) {
  if (!text) return false;
  char *end;
  value = strtod(text, &end);
  return end != text && *end == '\0' && isfinite(value);
}
bool armTarget(char *shoulderText, char *elbowText, char *wristText) {
  float shoulder, elbow, wrist;
  if (!number(shoulderText, shoulder) || shoulder < 0 || shoulder > 150 ||
      !number(elbowText, elbow) || elbow < 0 || elbow > 180 ||
      !number(wristText, wrist) || wrist < 0 || wrist > 180) return false;
  armTargets[0] = shoulder;
  armTargets[1] = elbow;
  armTargets[2] = wrist;
  armMoving = true;
  lastArmCommand = millis();
  return true;
}

void runArm(unsigned long now) {
  if (!armMoving) return;
  if (now - lastArmCommand > 700 || !pcaReady) {
    armMoving = false;
    Serial.println(F("WARN ARM_HOLD"));
    return;
  }
  if (now - lastArmUpdate >= 20) {
    lastArmUpdate = now;
    // A shared fraction keeps all joints on the same interpolation step.
    // Between two level poses this also preserves their linear wrist compensation.
    float largestDelta = 0;
    for (byte i = 0; i < 3; i++) {
      float delta = fabs(armTargets[i] - armAngles[i]);
      largestDelta = max(largestDelta, delta);
    }
    float fraction = largestDelta > 1.2f ? 1.2f / largestDelta : 1.0f;
    for (byte i = 0; i < 3; i++) {
      float diff = armTargets[i] - armAngles[i];
      armAngles[i] += fraction * diff;
      float mapped = i == 0 ? armAngles[i] + 30 : i == 1 ? 180 - armAngles[i] : armAngles[i] - 20;
      int counts = lroundf(110 + constrain(mapped, 0.0f, 180.0f) * (400.0f / 180.0f));
      if (armCounts[i] != counts) {
        if (pca.setPWM(ARM_CHANNELS[i], 0, counts) != 0) {
          pcaReady = false;
          armMoving = false;
          Serial.println(F("WARN PCA9685_WRITE"));
          return;
        }
        armCounts[i] = counts;
      }
    }
  }
}
void command(char *line) {
  char *idText = strtok(line, " ");
  char *op = strtok(NULL, " ");
  char *arg = strtok(NULL, " ");
  char *arg2 = strtok(NULL, " ");
  char *arg3 = strtok(NULL, " ");
  char *extra = strtok(NULL, " ");
  if (!idText || !op) { reply("ERR", 0, "FORMAT"); return; }
  char *end;
  unsigned long id = strtoul(idText, &end, 10);
  bool isArm = !strcmp(op, "ARM");
  if (*end || *idText == '-' || extra || (!isArm && (arg3 || (arg2 && strcmp(op, "DRIVE"))))) { reply("ERR", id, "FORMAT"); return; }
  float value = 0, value2 = 0;
  bool hasValue = number(arg, value);
  if ((!strcmp(op, "PING") || !strcmp(op, "HELLO5") || !strcmp(op, "HELLO6")) && !arg) { lastContact = millis(); reply("ACK", id); return; }
  if (!strcmp(op, "OFF") && !arg) emergencyOff();
  else if (!strcmp(op, "ARMHOLD") && !arg) armMoving = false;
  else if (isArm) {
    if (!pcaReady) { reply("ERR", id, "PCA9685_NOT_FOUND"); return; }
    if (!armTarget(arg, arg2, arg3)) { reply("ERR", id, "COMMAND_OR_RANGE"); return; }
  }
  else if (!strcmp(op, "DRIVE") && hasValue && number(arg2, value2) &&
           value >= -100 && value <= 100 && value2 >= -100 && value2 <= 100) {
    if (driveExpired && (value != 0 || value2 != 0)) { reply("ERR", id, "DRIVE_TIMEOUT_RELEASE_KEYS"); return; }
    if (value == 0 && value2 == 0) driveExpired = false;
    driveA = (int)value; driveB = (int)value2;
    driveChannel(DRIVE_A_PWM, DRIVE_A_DIR, driveA, INVERT_DRIVE_A);
    driveChannel(DRIVE_B_PWM, DRIVE_B_DIR, driveB, INVERT_DRIVE_B);
    lastDriveCommand = millis();
  }
  else if (!strcmp(op, "STOP") && !arg) direction = 0;
  else if (!strcmp(op, "SPEED") && hasValue && value >= 1 && value <= 45) {
    requestedSpeed = min(value * STEPS_PER_DEGREE, MAX_STEP_RATE);
  }
  else if (!strcmp(op, "TSPEED") && hasValue && value >= 1 && value <= 60) {
    tiltSpeedDegPerSec = value;
  }
  else if (!strcmp(op, "TILT") && hasValue && (value == -1 || value == 0 || value == 1)) {
    if (!pcaReady && value != 0) { reply("ERR", id, "PCA9685_NOT_FOUND"); return; }
    tiltDirection = (int)value;
    if (tiltDirection != 0) lastTiltUpdate = millis();
  }
  else if (!strcmp(op, "JOG") && hasValue && (value == -1 || value == 1)) {
    if (!enabled) {
      digitalWrite(ENABLE_PIN, LOW);
      delay(2);
      enabled = true;
      lastRamp = millis();
    }
    direction = (int)value;
  }
  else { reply("ERR", id, "COMMAND_OR_RANGE"); return; }
  lastContact = millis();
  reply("ACK", id);
}
void setup() {
  pinMode(DRIVE_A_PWM, OUTPUT); pinMode(DRIVE_A_DIR, OUTPUT);
  pinMode(DRIVE_B_PWM, OUTPUT); pinMode(DRIVE_B_DIR, OUTPUT);
  stopDrive();
  pinMode(ENABLE_PIN, OUTPUT);
  digitalWrite(ENABLE_PIN, HIGH);
  motor.setPinsInverted(INVERT_DIRECTION, false, false);
  motor.setMinPulseWidth(20);
  motor.setMaxSpeed(MAX_STEP_RATE);
  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(25000, true);
#endif
  pcaReady = pca.begin();
  if (pcaReady) {
    pca.setPWMFreq(50);
    // No channel-0 command at boot. The first tilt command starts at 90 degrees.
  }
  Serial.begin(115200);
  Serial.println(F("READY CAMERA_DRIVE_ARM_V6"));
}
void loop() {
  // runSpeed must be called frequently; never wait for serial input.
  if (enabled) motor.runSpeed();
  for (byte n = 0; n < 16 && Serial.available(); n++) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      input[inputLength] = '\0';
      if (overflowed) reply("ERR", 0, "LINE_TOO_LONG");
      else if (inputLength) command(input);
      inputLength = 0; overflowed = false;
    } else if (!overflowed) {
      if (inputLength < sizeof(input) - 1) input[inputLength++] = c;
      else overflowed = true;
    }
    if (enabled) motor.runSpeed();
  }
  unsigned long now = millis();
  if ((enabled || tiltDirection != 0 || driveA != 0 || driveB != 0) && now - lastContact > WATCHDOG_MS) {
    emergencyOff(); Serial.println(F("FAULT TIMEOUT"));
  }
  runArm(now);
  // Independent deadman: heartbeats alone never sustain drive motion.
  if ((driveA != 0 || driveB != 0) && now - lastDriveCommand > DRIVE_LEASE_MS) {
    stopDrive(); driveExpired = true; Serial.println(F("WARN DRIVE_TIMEOUT_RELEASE_KEYS"));
  }
  if (tiltDirection != 0 && pcaReady && now - lastTiltUpdate >= 20) {
    unsigned long elapsed = now - lastTiltUpdate;
    lastTiltUpdate = now;
    // Do not jump the target after a long I2C or serial delay.
    float change = tiltSpeedDegPerSec * min(elapsed, 40UL) / 1000.0;
    tiltAngle = constrain(tiltAngle + (INVERT_TILT ? -tiltDirection : tiltDirection) * change,
                          TILT_MIN_DEG, TILT_MAX_DEG);
    // At 50 Hz the PCA9685 has 4096 counts in a 20,000 microsecond period.
    float pulse = SERVO_PULSE_MIN_US + (SERVO_PULSE_MAX_US - SERVO_PULSE_MIN_US) * tiltAngle / 180.0;
    uint16_t counts = (uint16_t)(pulse * 4096.0 / 20000.0 + 0.5);
    if ((int)counts != lastTiltCounts) {
      if (pca.setPWM(TILT_CHANNEL, 0, counts) != 0) {
        tiltDirection = 0;
        pcaReady = false;
        Serial.println(F("WARN PCA9685_WRITE"));
      } else {
        lastTiltCounts = counts;
      }
    }
  }
  if (enabled && now - lastRamp >= 5) {
    unsigned long elapsed = now - lastRamp;
    lastRamp = now;
    float target = direction * requestedSpeed;
    float change = ACCELERATION * elapsed / 1000.0;
    if (actualSpeed < target) actualSpeed = min(target, actualSpeed + change);
    else if (actualSpeed > target) actualSpeed = max(target, actualSpeed - change);
    // Periodically reset the internal counter to avoid signed overflow during
    // long operation. This does not home or constrain physical movement.
    long position = motor.currentPosition();
    if (position > 1000000L || position < -1000000L) motor.setCurrentPosition(0);
    motor.setSpeed(actualSpeed);
  }
  if (now - lastStatus >= 250) {
    lastStatus = now;
    const char *mode = !enabled ? "OFF" : direction ? "JOG" : actualSpeed != 0 ? "STOPPING" : "IDLE";
    char packet[24];
    int len = snprintf(packet, sizeof(packet), "STATE %s\n", mode);
    if (len > 0 && len < (int)sizeof(packet) && Serial.availableForWrite() >= len) Serial.print(packet);
  }
}
