
#include <LiquidCrystal.h>

// =============================================
// SMART PASSENGER MONITORING SYSTEM
// WFEO 2027 - CHALLENGE 3
// Developed by .....
// ATmega328P - Proteus Simulation
// =============================================

// LCD configuration: RS, E, D4, D5, D6, D7
LiquidCrystal lcd(8, 9, 10, 11, 12, 13);

// Sensor inputs
const byte SENSOR_A = 2;
const byte SENSOR_B = 3;

// Output devices
const byte GREEN_LED = A1;
const byte RED_LED = A0;
const byte BUZZER = A5;

// Passenger statistics
unsigned long totalEntries = 0;
unsigned long totalExits = 0;
unsigned long waitingPassengers = 0;
unsigned long rejectedEvents = 0;

// Timing configuration
const unsigned long DEBOUNCE = 30;
unsigned long lastReport = 0;
unsigned long ledStart = 0;

// Sensor structure
struct Sensor {
  byte pin;
  bool raw;
  bool stable;
  unsigned long changed;
};

Sensor A = {SENSOR_A, HIGH, HIGH, 0};
Sensor B = {SENSOR_B, HIGH, HIGH, 0};

// =============================================
// SENSOR DETECTION
// =============================================

bool newDetection(Sensor &s) {

  bool reading = digitalRead(s.pin);

  if (reading != s.raw) {
    s.raw = reading;
    s.changed = millis();
  }

  if (millis() - s.changed >= DEBOUNCE) {

    if (s.stable != s.raw) {

      s.stable = s.raw;

      if (s.stable == LOW) {
        return true;
      }
    }
  }

  return false;
}

// =============================================
// LCD DISPLAY
// =============================================

void updateLCD() {

  char line[17];

  snprintf(line, sizeof(line),
           "WAITING:%8lu",
           waitingPassengers % 100000000UL);

  lcd.setCursor(0, 0);
  lcd.print(line);

  snprintf(line, sizeof(line),
           "IN:%04lu OUT:%04lu ",
           totalEntries % 10000UL,
           totalExits % 10000UL);

  lcd.setCursor(0, 1);
  lcd.print(line);
}

// =============================================
// VIRTUAL TERMINAL
// =============================================

void report() {

  Serial.print(F("IN: "));
  Serial.print(totalEntries);

  Serial.print(F(" | OUT: "));
  Serial.print(totalExits);

  Serial.print(F(" | WAITING: "));
  Serial.print(waitingPassengers);

  Serial.print(F(" | REJECTED: "));
  Serial.println(rejectedEvents);
}

// =============================================
// JSON DATA GENERATION
// =============================================

void generateJSON() {

  Serial.println(F("[PASSENGER DATA]"));

  Serial.print(F("{\"device_id\":\"SPM-001\","));

  Serial.print(F("\"stop_id\":\"DEMO-STOP-001\","));

  Serial.print(F("\"total_entries\":"));
  Serial.print(totalEntries);

  Serial.print(F(",\"total_exits\":"));
  Serial.print(totalExits);

  Serial.print(F(",\"waiting_passengers\":"));
  Serial.print(waitingPassengers);

  Serial.print(F(",\"rejected_events\":"));
  Serial.print(rejectedEvents);

  Serial.print(F(",\"uptime_ms\":"));
  Serial.print(millis());

  Serial.println("}");
}

// =============================================
// LED AND SOUND INDICATORS
// =============================================

void signalEvent(bool valid) {

  if (valid) {

    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, LOW);

    tone(BUZZER, 2000, 100);

  } else {

    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, HIGH);

    tone(BUZZER, 500, 300);
  }

  ledStart = millis();
}

// =============================================
// PASSENGER ENTRY
// =============================================

void passengerEntry() {

  totalEntries++;
  waitingPassengers++;

  Serial.println();
  Serial.println(F("[ENTRY] Passenger arrived"));

  signalEvent(true);

  updateLCD();
  report();
  generateJSON();
}

// =============================================
// PASSENGER EXIT
// =============================================

void passengerExit() {

  Serial.println();

  if (waitingPassengers > 0) {

    totalExits++;
    waitingPassengers--;

    Serial.println(F("[EXIT] Passenger departed"));

    signalEvent(true);

  } else {

    rejectedEvents++;

    Serial.println(
      F("[ERROR] No passengers waiting")
    );

    signalEvent(false);
  }

  updateLCD();
  report();
  generateJSON();
}

// =============================================
// SYSTEM INITIALIZATION
// =============================================

void setup() {

  Serial.begin(9600);

  pinMode(SENSOR_A, INPUT_PULLUP);
  pinMode(SENSOR_B, INPUT_PULLUP);

  pinMode(GREEN_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(BUZZER, OUTPUT);

  digitalWrite(GREEN_LED, LOW);
  digitalWrite(RED_LED, LOW);
  digitalWrite(BUZZER, LOW);

  lcd.begin(16, 2);

  // Startup screen
  lcd.setCursor(0, 0);
  lcd.print("SMART PASSENGER");

  lcd.setCursor(0, 1);
  lcd.print("WFEO 2027 V1.0");

  delay(2000);

  lcd.clear();
  updateLCD();

  Serial.println(F("================================"));
  Serial.println(F("SMART PASSENGER MONITOR"));
  Serial.println(F("WFEO 2027 - CHALLENGE 3"));
  Serial.println(F("PROTEUS SIMULATION V1.0"));
  Serial.println(F("DEVICE ID: SPM-001"));
  Serial.println(F("SENSOR A: ENTRY"));
  Serial.println(F("SENSOR B: EXIT"));
  Serial.println(F("SYSTEM READY"));
  Serial.println(F("================================"));

  report();
}

// =============================================
// MAIN PROGRAM
// =============================================

void loop() {

  bool entryDetected = newDetection(A);
  bool exitDetected = newDetection(B);

  // Sensor A: Independent entry detection
  if (entryDetected) {
    passengerEntry();
  }

  // Sensor B: Independent exit detection
  if (exitDetected) {
    passengerExit();
  }

  // Turn off indicators after 500 ms
  if (millis() - ledStart >= 500) {

    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, LOW);
  }

  // Periodic statistics
  if (millis() - lastReport >= 5000) {

    lastReport = millis();

    report();
  }

  delay(2);
}
