#!/usr/bin/env python3

import psutil, time

for i in range(1200):  # 60 s total if interval = 2 s
    print(psutil.cpu_percent(percpu=True))
    time.sleep(2)
    