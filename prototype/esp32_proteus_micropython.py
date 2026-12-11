
# =====================================================
# SMART PASSENGER MONITORING SYSTEM
# WFEO 2027 - CHALLENGE 3
# Smart, Digital and Data-Driven Transport
# Developed by Thato Maelane
# ESP32-S3-DEVKITC-1 | Proteus MicroPython
# Version 2.2 - UART Compatibility Update
# =====================================================

from machine import Pin, PWM, UART
import time

# =====================================================
# GPIO CONFIGURATION
# =====================================================

# Passenger detection inputs
sensor_a = Pin(4, Pin.IN, Pin.PULL_UP)
sensor_b = Pin(5, Pin.IN, Pin.PULL_UP)

# Status indicators
green_led = Pin(41, Pin.OUT)
red_led = Pin(42, Pin.OUT)

green_led.value(0)
red_led.value(0)

# Audible feedback
buzzer = PWM(Pin(40))
buzzer.duty_u16(0)

# LCD control pins
lcd_rs = Pin(9, Pin.OUT)
lcd_en = Pin(10, Pin.OUT)

# LCD data pins: D4, D5, D6, D7
lcd_data = [
    Pin(48, Pin.OUT),
    Pin(47, Pin.OUT),
    Pin(16, Pin.OUT),
    Pin(17, Pin.OUT)
]

# =====================================================
# OPTIONAL UART COMMUNICATION
# =====================================================

uart = None

try:
    uart = UART(0, baudrate=9600)
    print("UART initialized successfully")

except Exception as error:
    uart = None
    print("UART initialization unavailable")
    print(error)
    print("Continuing without Virtual Terminal")

# =====================================================
# SYSTEM VARIABLES
# =====================================================

total_entries = 0
total_exits = 0
waiting_passengers = 0
rejected_events = 0

DEVICE_ID = "SPM-ESP32-001"
STOP_ID = "5108905"
ROUTE_ID = "900"

DEBOUNCE_MS = 30
REPORT_INTERVAL = 5000

last_report = time.ticks_ms()
system_start = time.ticks_ms()

feedback_active = False
feedback_start = 0
sound_duration = 0
sound_active = False

# =====================================================
# LCD DRIVER - 4 BIT MODE
# =====================================================

def lcd_pulse():

    lcd_en.value(0)
    time.sleep_us(2)

    lcd_en.value(1)
    time.sleep_us(2)

    lcd_en.value(0)
    time.sleep_us(50)

def lcd_nibble(value):

    for i in range(4):
        lcd_data[i].value((value >> i) & 1)

    lcd_pulse()

def lcd_send(value, mode):

    lcd_rs.value(mode)

    lcd_nibble((value >> 4) & 0x0F)
    lcd_nibble(value & 0x0F)

def lcd_command(command):

    lcd_send(command, 0)

    if command == 0x01 or command == 0x02:
        time.sleep_ms(2)

def lcd_character(character):

    lcd_send(ord(character), 1)

def lcd_print(message):

    for character in message:
        lcd_character(character)

def lcd_cursor(column, row):

    if row == 0:
        address = 0x80 + column
    else:
        address = 0xC0 + column

    lcd_command(address)

def lcd_clear():

    lcd_command(0x01)

def lcd_init():

    lcd_rs.value(0)
    lcd_en.value(0)

    time.sleep_ms(50)

    lcd_nibble(0x03)
    time.sleep_ms(5)

    lcd_nibble(0x03)
    time.sleep_us(150)

    lcd_nibble(0x03)
    time.sleep_us(150)

    lcd_nibble(0x02)

    lcd_command(0x28)
    lcd_command(0x08)
    lcd_command(0x01)
    lcd_command(0x06)
    lcd_command(0x0C)

# =====================================================
# LCD PASSENGER DISPLAY
# =====================================================

def update_lcd():

    if waiting_passengers > 99999999:
        line1 = "WAITING:OVERFLOW"
    else:
        line1 = "WAITING:%8d" % waiting_passengers

    if total_entries > 9999:
        in_text = "MAX+"
    else:
        in_text = "%04d" % total_entries

    if total_exits > 9999:
        out_text = "MAX+"
    else:
        out_text = "%04d" % total_exits

    line2 = "IN:%s OUT:%s" % (in_text, out_text)

    lcd_cursor(0, 0)
    lcd_print(line1)

    lcd_cursor(0, 1)
    lcd_print(line2)

# =====================================================
# SAFE SERIAL COMMUNICATION
# =====================================================

def serial_print(message):

    global uart

    message = str(message)

    if uart is not None:

        try:
            uart.write(message + "\r\n")

        except Exception:
            uart = None
            print(message)

    else:

        print(message)

def report():

    message = (
        "IN: %d | OUT: %d | WAITING: %d | REJECTED: %d"
        % (
            total_entries,
            total_exits,
            waiting_passengers,
            rejected_events
        )
    )

    serial_print(message)

# =====================================================
# JSON DATA GENERATION
# No external JSON library required
# =====================================================

def generate_json():

    uptime = time.ticks_diff(
        time.ticks_ms(), system_start
    )

    payload = (
        '{"device_id":"%s",'
        '"stop_id":"%s",'
        '"route_id":"%s",'
        '"controller":"ESP32-S3",'
        '"total_entries":%d,'
        '"total_exits":%d,'
        '"waiting_passengers":%d,'
        '"rejected_events":%d,'
        '"uptime_ms":%d}'
    ) % (
        DEVICE_ID,
        STOP_ID,
        ROUTE_ID,
        total_entries,
        total_exits,
        waiting_passengers,
        rejected_events,
        uptime
    )

    serial_print("[PASSENGER DATA]")
    serial_print(payload)

# =====================================================
# LED AND AUDIBLE FEEDBACK
# =====================================================

def signal_event(valid):

    global feedback_active
    global feedback_start
    global sound_duration
    global sound_active

    if valid:

        green_led.value(1)
        red_led.value(0)

        buzzer.freq(2000)
        buzzer.duty_u16(32768)

        sound_duration = 100

    else:

        green_led.value(0)
        red_led.value(1)

        buzzer.freq(500)
        buzzer.duty_u16(32768)

        sound_duration = 300

    feedback_start = time.ticks_ms()
    feedback_active = True
    sound_active = True

def update_feedback():

    global feedback_active
    global sound_active

    if feedback_active:

        elapsed = time.ticks_diff(
            time.ticks_ms(), feedback_start
        )

        if sound_active and elapsed >= sound_duration:

            buzzer.duty_u16(0)
            sound_active = False

        if elapsed >= 500:

            green_led.value(0)
            red_led.value(0)

            feedback_active = False

# =====================================================
# SENSOR DEBOUNCING
# =====================================================

class PassengerSensor:

    def __init__(self, pin):

        self.pin = pin
        self.raw = pin.value()
        self.stable = self.raw
        self.changed = time.ticks_ms()

    def detected(self):

        reading = self.pin.value()
        now = time.ticks_ms()

        if reading != self.raw:

            self.raw = reading
            self.changed = now

        if time.ticks_diff(
            now, self.changed
        ) >= DEBOUNCE_MS:

            if self.stable != self.raw:

                self.stable = self.raw

                if self.stable == 0:
                    return True

        return False

entry_sensor = PassengerSensor(sensor_a)
exit_sensor = PassengerSensor(sensor_b)

# =====================================================
# PASSENGER ENTRY
# =====================================================

def passenger_entry():

    global total_entries
    global waiting_passengers

    total_entries += 1
    waiting_passengers += 1

    signal_event(True)

    update_lcd()

    serial_print("")
    serial_print("[ENTRY] Passenger arrived")

    report()
    generate_json()

# =====================================================
# PASSENGER EXIT
# =====================================================

def passenger_exit():

    global total_exits
    global waiting_passengers
    global rejected_events

    if waiting_passengers > 0:

        total_exits += 1
        waiting_passengers -= 1

        signal_event(True)

        serial_print("")
        serial_print("[EXIT] Passenger departed")

    else:

        rejected_events += 1

        signal_event(False)

        serial_print("")
        serial_print("[ERROR] No passengers waiting")

    update_lcd()
    report()
    generate_json()

# =====================================================
# SYSTEM INITIALIZATION
# =====================================================

lcd_init()

lcd_cursor(0, 0)
lcd_print("SMART PASSENGER ")

lcd_cursor(0, 1)
lcd_print("ESP32-S3 V2.2   ")

time.sleep_ms(2000)

lcd_clear()
update_lcd()

serial_print("================================")
serial_print("SMART PASSENGER MONITOR")
serial_print("WFEO 2027 - CHALLENGE 3")
serial_print("ESP32-S3 PROTEUS EDITION")
serial_print("MICROPYTHON VERSION 2.2")
serial_print("DEVICE ID: " + DEVICE_ID)
serial_print("STOP ID: " + STOP_ID)
serial_print("ROUTE ID: " + ROUTE_ID)
serial_print("SENSOR A: ENTRY")
serial_print("SENSOR B: EXIT")

if uart is not None:
    serial_print("UART: INITIALIZED")
else:
    serial_print("UART: FALLBACK MODE")

serial_print("SYSTEM READY")
serial_print("================================")

report()
generate_json()

last_report = time.ticks_ms()

# =====================================================
# MAIN PROGRAM LOOP
# =====================================================

while True:

    update_feedback()

    if entry_sensor.detected():
        passenger_entry()

    if exit_sensor.detected():
        passenger_exit()

    update_feedback()

    now = time.ticks_ms()

    if time.ticks_diff(
        now, last_report
    ) >= REPORT_INTERVAL:

        last_report = now
        report()

    time.sleep_ms(2)