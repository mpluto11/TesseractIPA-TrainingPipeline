#!/opt/homebrew/bin/python3
import psutil
import time

# Find lstmtraining
lstm_proc = None
for proc in psutil.process_iter(['name', 'pid']):
    if 'lstmtraining' in proc.info['name']:
        lstm_proc = psutil.Process(proc.info['pid'])
        break

if not lstm_proc:
    print("lstmtraining not found")
    exit(1)

print(f"Monitoring PID {lstm_proc.pid}\n")

for i in range(30):
    # Get total CPU % for lstmtraining
    lstm_cpu = lstm_proc.cpu_percent(interval=1)
    threads = lstm_proc.num_threads()
    
    # Get system-wide per-core usage
    per_core = psutil.cpu_percent(percpu=True, interval=1)
    
    print(f"[{i+1:2d}] LSTM total: {lstm_cpu:6.1f}% ({threads} threads)")
    print(f"    System cores: {per_core}")
    print()