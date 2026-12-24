/* Host-only CMSIS-RTOS v2 shim on Windows threads, so the Stage-5 task version (adas_rtos.c) runs in the
 * firmware-in-the-loop simulation. Built only with -DADAS_USE_RTOS=1 (tests/test_firmware_sim.py, env
 * ADAS_SIM_RTOS=1). Preemption and priorities are the host OS's, not FreeRTOS's: this checks the task split,
 * the locking and the timing logic, not real-time behaviour on the MCU. */
#include <windows.h>
#include "cmsis_os2.h"

extern uint32_t HAL_GetTick(void);

typedef struct { osThreadFunc_t f; void *a; } start_t;

static DWORD WINAPI trampoline(LPVOID p)
{
    start_t s = *(start_t *)p;
    HeapFree(GetProcessHeap(), 0, p);
    s.f(s.a);
    return 0;
}

osThreadId_t osThreadNew(osThreadFunc_t func, void *argument, const osThreadAttr_t *attr)
{
    start_t *s = HeapAlloc(GetProcessHeap(), 0, sizeof(*s));
    s->f = func; s->a = argument;
    HANDLE h = CreateThread(NULL, attr ? attr->stack_size : 0, trampoline, s, 0, NULL);
    if (h && attr) {
        int p = attr->priority >= osPriorityHigh ? THREAD_PRIORITY_HIGHEST
              : attr->priority >= osPriorityAboveNormal ? THREAD_PRIORITY_ABOVE_NORMAL : THREAD_PRIORITY_NORMAL;
        SetThreadPriority(h, p);
    }
    return (osThreadId_t)h;
}

osMutexId_t osMutexNew(const osMutexAttr_t *attr) { (void)attr; return (osMutexId_t)CreateMutex(NULL, FALSE, NULL); }
osStatus_t osMutexAcquire(osMutexId_t m, uint32_t t) { return WaitForSingleObject((HANDLE)m, t) == WAIT_OBJECT_0 ? osOK : osError; }
osStatus_t osMutexRelease(osMutexId_t m) { return ReleaseMutex((HANDLE)m) ? osOK : osError; }
osStatus_t osDelay(uint32_t ticks) { Sleep(ticks); return osOK; }
uint32_t osKernelGetTickCount(void) { return HAL_GetTick(); }
osStatus_t osDelayUntil(uint32_t ticks)
{
    int32_t d = (int32_t)(ticks - HAL_GetTick());
    if (d > 0) Sleep((DWORD)d);
    return osOK;
}
void sim_rtos_init(void) { timeBeginPeriod(1); }   /* 1 ms Sleep() resolution, like a 1 kHz RTOS tick */
