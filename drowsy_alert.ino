// DrowsiGuard -> Arduino Uno R3 alert
// Receives one character over USB serial (115200 baud) from the Python backend:
//   '0' = awake / no face  -> everything off
//   '1' = drowsy           -> yellow LED + quieter tone + vibration
//   '2' = asleep / closed  -> red LED + loudest tone + vibration
//
// Wiring:
//   D7  -> 330 ohm -> red LED (+), LED (-) -> GND
//   D6  -> 330 ohm -> yellow LED (+), LED (-) -> GND
//   D9  -> 100 ohm -> buzzer (+), buzzer (-) -> GND
//   D11 -> vibration module IN, VCC -> 5V, GND -> GND

const int RED_LED = 7;
const int YELLOW_LED = 6;
const int BUZZER = 9;
const int VIB_MOTOR = 11;                    // on/off only (pin 11 shares tone()'s timer)

const unsigned int LOUD_FREQ = 2500;
const unsigned int QUIET_FREQ = 2500;
const unsigned int QUIET_PULSE_US = 40;
const unsigned long SIGNAL_TIMEOUT_MS = 3000;

char state = '0';
unsigned long lastRx = 0;
unsigned long cycleStart = 0;
bool pinHigh = false;

void setOutputs(char s) {
  noTone(BUZZER);
  digitalWrite(BUZZER, LOW);
  pinHigh = false;
  digitalWrite(RED_LED, s == '2' ? HIGH : LOW);
  digitalWrite(YELLOW_LED, s == '1' ? HIGH : LOW);

  if (s == '2') {
    tone(BUZZER, LOUD_FREQ);
    digitalWrite(VIB_MOTOR, HIGH);
  } else if (s == '1') {
    cycleStart = micros();
    digitalWrite(VIB_MOTOR, HIGH);
  } else {
    digitalWrite(VIB_MOTOR, LOW);
  }
}

void setup() {
  pinMode(RED_LED, OUTPUT);
  pinMode(YELLOW_LED, OUTPUT);
  pinMode(BUZZER, OUTPUT);
  pinMode(VIB_MOTOR, OUTPUT);
  Serial.begin(115200);
  setOutputs('0');
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '0' || c == '1' || c == '2') {
      lastRx = millis();
      if (c != state) {
        state = c;
        setOutputs(state);
      }
    }
  }

  // Safety: if the laptop stops sending, turn everything off (motor included)
  if (state != '0' && millis() - lastRx > SIGNAL_TIMEOUT_MS) {
    state = '0';
    setOutputs(state);
  }

  // Quieter constant tone for the drowsy state
  if (state == '1') {
    const unsigned long period = 1000000UL / QUIET_FREQ;
    unsigned long now = micros();
    if (now - cycleStart >= period) {
      cycleStart += period;
      digitalWrite(BUZZER, HIGH);
      pinHigh = true;
    } else if (pinHigh && now - cycleStart >= QUIET_PULSE_US) {
      digitalWrite(BUZZER, LOW);
      pinHigh = false;
    }
  }
}