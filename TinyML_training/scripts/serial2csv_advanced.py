import serial
import csv
import time
import threading
import sys
import re
import math
from datetime import datetime
from serial.tools import list_ports

# --- Configuration ---
BAUD_RATE = 115200
FILE_NAME = "sensor_data_collecting.csv"
START_TIME = time.time()

# --- Anomaly Thresholds ---
TEMP_MIN, TEMP_MAX = 15.0, 35.0
HUM_MIN, HUM_MAX = 30.0, 80.0

# --- Global State ---
state = {
    "location_id": 0,
    "manual_label": None,
    "is_paused": False,
    "running": True,
    "stats": {"valid": 0, "invalid": 0, "normal": 0, "anomaly": 0}
}

def get_cyclical_time():
    """Calculates Sine and Cosine for time cycles with ms precision"""
    now = datetime.now()
    current_hour_float = now.hour + now.minute/60.0 + now.second/3600.0 + now.microsecond/3600000000.0
    hour_sin = math.sin(2 * math.pi * current_hour_float / 24.0)
    hour_cos = math.cos(2 * math.pi * current_hour_float / 24.0)
    return round(hour_sin, 10), round(hour_cos, 10)

def parse_raw_data(line):
    """
    Fixed parsing logic:
    Ensures Temperature and Humidity are correctly assigned.
    """
    try:
        # Strategy 1: Named labels (e.g., T:25 H:60)
        t_match = re.search(r'(?:T|Temp)[:\s]*([-+]?[\d.]+)', line, re.I)
        h_match = re.search(r'(?:H|Hum)[:\s]*([-+]?[\d.]+)', line, re.I)
        
        if t_match and h_match:
            return float(t_match.group(1)), float(h_match.group(1))
        
        # Strategy 2: Raw numbers (Swapped as per your request)
        # Assuming your ESP32 sends: Humidity, Temperature
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", line)
        if len(nums) >= 2:
            return float(nums[1]), float(nums[0]) # index 1 is Temp, index 0 is Hum
            
    except Exception: pass
    return None, None

def print_manual():
    """Prints usage instructions for the command interface"""
    print("\n" + "="*75)
    print("USER MANUAL & COMMAND GUIDE")
    print("-" * 75)
    print("  loc [id]        | Change the location index (e.g., 'loc 5')")
    print("  label [0|1|auto]| 0: Force Normal, 1: Force Anomaly, 'auto': Use logic")
    print("  pause           | Toggle data logging without stopping the script")
    print("  exit            | Save all data and exit with final statistics")
    print("-" * 75)
    print("  Note: Data updates in place. Type commands at the prompt below.")
    print("="*75 + "\n")

def command_handler():
    """Thread for interactive commands"""
    while state["running"]:
        try:
            cmd = input().strip().lower()
            if cmd.startswith("loc "):
                state["location_id"] = int(cmd.split(" ")[1])
                print(f"\n>> SUCCESS: Location updated to {state['location_id']}")
            elif cmd.startswith("label "):
                mode = cmd.split(" ")[1]
                state["manual_label"] = None if mode == "auto" else int(mode)
                print(f"\n>> SUCCESS: Labeling set to {mode.upper()}")
            elif cmd == "pause":
                state["is_paused"] = not state["is_paused"]
                print(f"\n>> SUCCESS: Paused status is now {state['is_paused']}")
            elif cmd == "exit":
                state["running"] = False
                break
        except: print("\n>> ERROR: Invalid syntax")

def main():
    ports = list(list_ports.comports())
    if not ports:
        print("CRITICAL: No Serial devices found."); return

    print("Select Serial Port Index:")
    for i, p in enumerate(ports):
        print(f"  {i}: {p.device}")
    
    try:
        idx = int(input("\nIndex: "))
        selected_port = ports[idx].device
        ser = serial.Serial(selected_port, BAUD_RATE, timeout=1)
        time.sleep(2)
        print(f"INFO: Monitoring {selected_port}...\n")
    except Exception as e:
        print(f"CRITICAL: {e}"); return

    # Display User Guide
    print_manual()

    # Start the input thread
    threading.Thread(target=command_handler, daemon=True).start()

    fieldnames = ['timestamp_ms', 'iso_time', 'hour_sin', 'hour_cos', 'location_id', 'temperature', 'humidity', 'label']

    try:
        with open(FILE_NAME, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if f.tell() == 0: writer.writeheader()

            while state["running"]:
                if ser.in_waiting > 0:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    if not line or state["is_paused"]: continue

                    temp, hum = parse_raw_data(line)
                    
                    if temp is not None and hum is not None:
                        current_iso = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                        h_sin, h_cos = get_cyclical_time()
                        
                        label = state["manual_label"] if state["manual_label"] is not None else (
                            1 if (temp < TEMP_MIN or temp > TEMP_MAX or hum < HUM_MIN or hum > HUM_MAX) else 0
                        )

                        row = {
                            'timestamp_ms': int((time.time() - START_TIME) * 1000),
                            'iso_time': current_iso,
                            'hour_sin': h_sin,
                            'hour_cos': h_cos,
                            'location_id': state["location_id"],
                            'temperature': f"{temp:.2f}",
                            'humidity': f"{hum:.2f}",
                            'label': label
                        }

                        writer.writerow(row)
                        f.flush()
                        
                        state["stats"]["valid"] += 1
                        if label == 0: state["stats"]["normal"] += 1
                        else: state["stats"]["anomaly"] += 1

                        # Dashboard Output (Overwrite)
                        log = f"[{state['stats']['valid']}] {current_iso} | T:{temp:.2f}C H:{hum:.2f}% | Sin:{h_sin:.2f} Cos:{h_cos:.2f} | L:{label} | Loc:{state['location_id']}   "
                        sys.stdout.write("\r" + log)
                        sys.stdout.flush()
                    else:
                        state["stats"]["invalid"] += 1
                
                time.sleep(0.001)

    except KeyboardInterrupt: pass
    finally:
        state["running"] = False
        ser.close()
        print(f"\n\nSession Statistics: {state['stats']['valid']} records saved to {FILE_NAME}")

if __name__ == "__main__":
    main()