/* Host-only stand-in for CMSIS-RTOS v2 (cmsis_os2.h): just the declarations adas_rtos.c uses, so the file can
 * be compile-checked on a PC (gcc -fsyntax-only). Never part of the STM32 build, which uses CubeMX's own
 * Middlewares/Third_Party/FreeRTOS/Source/CMSIS_RTOS_V2/cmsis_os2.h. Signatures follow CMSIS-RTOS2 v2.1. */
#ifndef CMSIS_OS2_H_HOSTSIM
#define CMSIS_OS2_H_HOSTSIM
#include <stdint.h>
#include <stddef.h>

typedef enum { osOK = 0, osError = -1 } osStatus_t;
typedef enum { osPriorityNormal = 24, osPriorityAboveNormal = 32, osPriorityHigh = 40 } osPriority_t;
typedef void *osThreadId_t;
typedef void *osMutexId_t;
typedef void (*osThreadFunc_t)(void *argument);
#define osWaitForever     0xFFFFFFFFU
#define osMutexPrioInherit 0x00000002U

typedef struct { const char *name; uint32_t attr_bits; void *cb_mem; uint32_t cb_size; void *stack_mem;
                 uint32_t stack_size; osPriority_t priority; uint32_t tz_module; uint32_t reserved; } osThreadAttr_t;
typedef struct { const char *name; uint32_t attr_bits; void *cb_mem; uint32_t cb_size; } osMutexAttr_t;

osThreadId_t osThreadNew(osThreadFunc_t func, void *argument, const osThreadAttr_t *attr);
osMutexId_t  osMutexNew(const osMutexAttr_t *attr);
osStatus_t   osMutexAcquire(osMutexId_t mutex_id, uint32_t timeout);
osStatus_t   osMutexRelease(osMutexId_t mutex_id);
osStatus_t   osDelay(uint32_t ticks);
osStatus_t   osDelayUntil(uint32_t ticks);
uint32_t     osKernelGetTickCount(void);
#endif
