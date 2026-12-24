#!/usr/bin/env python3
"""
make_stage_main.py -- write the USER CODE sections of the CubeIDE project's main.c for a given stage.

Only text between /* USER CODE BEGIN x */ and /* USER CODE END x */ is touched (exactly what CubeMX
preserves), and main.c is backed up first as main.c.before_stage<N>.

    python make_stage_main.py <project_dir> --stage 1     # PWM bring-up: Phase-7 link kept + self-test
    python make_stage_main.py <project_dir> --stage 2     # application: adas_app (D0 diagnostic removed)

    python make_stage_main.py <project_dir> --stage 5     # FreeRTOS: adas_app_init + adas_rtos_create_tasks

Stage 3 (watchdog) needs no main.c change: enable IWDG in CubeMX and set ADAS_USE_IWDG to 1 in adas_app.h.
Stage 5 needs FREERTOS (CMSIS_V2) enabled in CubeMX first, so that main.c (or freertos.c) has the RTOS_THREADS
user section; then set ADAS_USE_RTOS to 1 in adas_app.h and add Core/Src/adas_rtos.c to the project.
"""
import argparse
import os
import re
import shutil
import sys

STAGES = {
    1: {  # additive: keep every Phase-7 section, add the PWM self-test
        "Includes": "#include <string.h>\n#include <stdbool.h>\n#include \"adas_app.h\"\n",
        "2": ("  HAL_UART_Receive_DMA(&huart2, rx_buf, RX_BUF_SIZE);\n"
              "  last_valid_pkt_tick = HAL_GetTick();\n"
              "  adas_pwm_selftest_start();      /* Stage 1: PWM bring-up, actuators disconnected */\n"),
        # NOTE: CubeMX puts the while(1) closing brace INSIDE the USER CODE 3 section -- keep it.
        "3": "    uart_poll();\n    adas_pwm_selftest_poll();\n  }\n",
    },
    2: {  # replace: the Phase-7 protocol code now lives in adas_app.c
        "Includes": "#include <string.h>\n#include <stdbool.h>\n#include \"adas_app.h\"\n",
        "PD": "\n",
        "PV": "\n",
        "0": "\n",
        "2": "  adas_app_init();                /* safe outputs, PWM start, UART DMA start */\n",
        "3": "    adas_app_loop();                /* parse, supervise, 100 Hz actuator update */\n  }\n",
    },
    5: {  # FreeRTOS: same init; the loop is replaced by three tasks (adas_rtos.c), while(1) is never reached
        "Includes": "#include <string.h>\n#include <stdbool.h>\n#include \"adas_app.h\"\n",
        "PD": "\n",
        "PV": "\n",
        "0": "\n",
        "2": "  adas_app_init();                /* safe outputs, PWM start, UART DMA start (before the scheduler) */\n",
        "3": "  }\n",
    },
}
RTOS_THREADS = "  adas_rtos_create_tasks();       /* Stage 5: CommTask, ControlTask, SafetyTask + lock (adas_rtos.c) */\n"


def set_section(text, name, body):
    pat = re.compile(r"(/\* USER CODE BEGIN " + re.escape(name) + r" \*/\n)(.*?)(\s*/\* USER CODE END "
                     + re.escape(name) + r" \*/)", re.S)
    m = pat.search(text)
    if not m:
        sys.exit(f"USER CODE section {name!r} not found -- regenerate with CubeMX first")
    sep = "" if m.group(3)[:1] in ("\n", "\r") else "\n"   # END marker directly after BEGIN: keep it on its own line
    return text[:m.start(2)] + body.rstrip("\n") + sep + text[m.end(2):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--stage", type=int, choices=(1, 2, 5), required=True)
    a = ap.parse_args()
    path = os.path.join(a.project, "Core", "Src", "main.c")
    text = open(path, encoding="utf-8").read()
    if a.stage == 1 and "uart_poll" not in text:
        sys.exit("Stage 1 expects the Phase-7 main.c (uart_poll present)")
    for name, body in STAGES[a.stage].items():
        text = set_section(text, name, body)
    writes = [(path, text)]
    if a.stage == 5:
        if "osKernelStart" not in text:
            sys.exit("Stage 5: main.c has no osKernelStart() -- enable FREERTOS (CMSIS_V2) in CubeMX and regenerate")
        if "USER CODE BEGIN RTOS_THREADS" in text:            # tasks generated in main.c (usual for F4)
            writes = [(path, set_section(text, "RTOS_THREADS", RTOS_THREADS))]
        else:                                                 # tasks generated in freertos.c / app_freertos.c
            for name in ("freertos.c", "app_freertos.c"):
                fpath = os.path.join(a.project, "Core", "Src", name)
                if os.path.exists(fpath):
                    ftext = open(fpath, encoding="utf-8").read()
                    if "adas_app.h" not in ftext:
                        ftext = ftext.replace('#include "main.h"', '#include "main.h"\n#include "adas_app.h"', 1)
                    writes.append((fpath, set_section(ftext, "RTOS_THREADS", RTOS_THREADS)))
                    break
            else:
                sys.exit("Stage 5: no RTOS_THREADS user section in main.c or freertos.c -- regenerate with CubeMX")
    for fpath, ftext in writes:
        bak = f"{fpath}.before_stage{a.stage}"
        if not os.path.exists(bak):                       # a rerun must not overwrite the original backup
            shutil.copy2(fpath, bak)
        open(fpath, "w", encoding="utf-8", newline="\n").write(ftext)
        print(f"{os.path.basename(fpath)} written for stage {a.stage} (backup: {bak})")


if __name__ == "__main__":
    main()
