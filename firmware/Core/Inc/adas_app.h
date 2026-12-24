/*
 * adas_app.h -- ADAS command reception, safety supervision and actuator PWM (STM32F446RE).
 *
 * Hardware (rev-3 car design, 4 Oct 2026):
 *   Jetson link   USART2 PA2/PA3 via ST-LINK VCP, 115200 8-N-1, RX by circular DMA (DMA1 Stream5)
 *   Steering      MG996R servo, TIM2_CH3 on PB10, 50 Hz, 1 us/tick
 *   Drive         2 brushed DC motors via dual H-bridge: PWM TIM1_CH1 PA8 (left), TIM1_CH2 PA9 (right),
 *                 10 kHz; direction GPIO PB12/PB13 (left IN1/IN2), PB14/PB15 (right IN1/IN2)
 *   No separate brake actuator: "brake" = PWM 0 + H-bridge pins at MOTOR_BRAKE_LEVEL.
 *
 * Clock (from the project's own CubeMX clock tree): HSI 16 MHz, no PLL, AHB/APB1/APB2 = /1,
 * so TIM1 (APB2) and TIM2 (APB1) both count at 16 MHz.
 *
 * Protocol: docs/PROTOCOL.md (9-byte command frame unchanged; CRC-8 0x31 MSB-first init 0, ref ...C2).
 */
#ifndef ADAS_APP_H
#define ADAS_APP_H

#include "main.h"
#include <stdint.h>
#include <stdbool.h>

/* ---------------- build options ---------------- */
#ifndef ADAS_USE_IWDG
#define ADAS_USE_IWDG          0      /* Stage 3: set to 1 after enabling IWDG in CubeMX */
#endif
#ifndef ADAS_IWDG_TEST
#define ADAS_IWDG_TEST         0      /* Stage 3 test only: holding B1 (PC13) hangs the firmware on purpose so the
                                         IWDG must reset the MCU. Set back to 0 for normal use / the car. */
#endif
#ifndef ADAS_USE_RTOS
#define ADAS_USE_RTOS          0      /* Stage 5: set to 1 after enabling FREERTOS (CMSIS_V2) + TIM6 timebase in
                                         CubeMX; then adas_rtos.c runs comm / control / safety as tasks */
#endif

/* ---------------- timing ---------------- */
#define FAILSAFE_TIMEOUT_MS    500U   /* no valid ADAS_CONTROL for longer -> COMMS_FAILSAFE */
#define CONTROL_TICK_MS        10U    /* actuator update / ramp period (100 Hz) */

/* ---------------- vehicle limits (report Table 6-2, rev-3 design) ---------------- */
#define STEER_LIMIT_DEG10      300    /* +/-30.0 deg, in 0.1 deg (protocol allows +/-45.0) */
#define SPEED_LIMIT_MPS        0.30f  /* operating speed; protocol allows 100 km/h */

/* ---------------- servo calibration  (UNCALIBRATED DEFAULTS -- measure, see docs) ---------------- */
#define SERVO_CENTER_US        1500   /* pulse for straight wheels */
#define SERVO_US_PER_DEG       11.1f  /* MG996R typical ~1000 us per 90 deg; measure on the car */
#define SERVO_DIR              1      /* +1: larger pulse = steer RIGHT; -1 to invert */
#define SERVO_MIN_US           1167   /* hard limits = centre -/+ 30 deg * 11.1 us/deg */
#define SERVO_MAX_US           1833

/* ---------------- timer set-up the code assumes (checked at start-up by adas_app_init) ----------------
 * If CubeMX generates anything else, the firmware refuses to start the PWM outputs, latches the safe
 * state (LD2 very fast blink) and sets STATUS BITS.5 -- fix the .ioc, regenerate, rebuild. */
#define TIMER_CLOCK_HZ         16000000U  /* HCLK = PCLK1 = PCLK2 = 16 MHz -> both timer clocks 16 MHz */
#define MOTOR_PWM_PSC          0U         /* TIM1 prescaler */
#define SERVO_PWM_PSC          15U        /* TIM2: 16 MHz / 16 = 1 MHz -> 1 us per tick */
#define SERVO_PWM_ARR          19999U     /* TIM2: 20000 us = 50 Hz */

/* ---------------- drive calibration  (UNCALIBRATED DEFAULTS -- measure, see docs) ---------------- */
#define MOTOR_PWM_ARR          1599U  /* 16 MHz / 1600 = 10 kHz */
#define V_FULL_SCALE_MPS       0.52f  /* rev-3: ~0.52 m/s theoretical at 100 % duty, 12 V, no load */
#define DUTY_MAX               0.80f  /* rev-3: <= ~80 % worst case */
#define DUTY_MIN_RUN           0.00f  /* stall threshold; set after the stall test */
#define DUTY_RAMP_PER_S        1.50f  /* acceleration ramp (stopping is immediate) */
#define HALF_TRACK_OVER_WB     (0.103f / 0.26f)  /* rev-3 rear speed split v(1 -/+ 0.103 tan(d)/0.26) */
#define MOTOR_BRAKE_LEVEL      GPIO_PIN_RESET    /* IN1=IN2 level for "brake"; check driver truth table */

/* ---------------- states (STATUS byte 1) ---------------- */
typedef enum {
    ADAS_BOOT_SAFE      = 0,   /* powered, no valid ADAS_CONTROL yet  -> safe outputs */
    ADAS_ACTIVE         = 1,   /* following commands                  */
    ADAS_COMMS_FAILSAFE = 2,   /* > FAILSAFE_TIMEOUT_MS without valid ADAS_CONTROL -> safe outputs */
    ADAS_ESTOP_LATCHED  = 3    /* EMERGENCY_STOP received; cleared only by reset -> safe outputs */
} adas_state_t;

/* Stage 1 (PWM bring-up, actuators DISCONNECTED): cycles fixed pulse widths for the oscilloscope. */
void adas_pwm_selftest_start(void);
void adas_pwm_selftest_poll(void);

/* Stage 2+: full application. Call init once after MX_*_Init, loop() every main-loop iteration. */
void adas_app_init(void);
void adas_app_loop(void);          /* bare metal: comm, safety, control in this order, then IWDG refresh */

/* The three parts of adas_app_loop(), also called by the FreeRTOS tasks of adas_rtos.c (Stage 5). Each takes
 * the shared-state lock itself; only adas_comm_step() transmits on the UART. */
void adas_comm_step(void);         /* UART error recovery, frame parsing, ACK/NACK/STATUS replies */
void adas_safety_step(uint32_t now);   /* 500 ms comms failsafe + LD2 state pattern */
void adas_control_step(uint32_t now);  /* actuator ramp + PWM write, every CONTROL_TICK_MS */
bool adas_iwdg_test_hang_requested(void);  /* ADAS_IWDG_TEST: true while B1 is held (else always false) */

#if ADAS_USE_RTOS
/* Stage 5 (adas_rtos.c): create the lock and the comm / control / safety tasks. Call after adas_app_init(),
 * before osKernelStart() -- from the RTOS_THREADS user section of main.c or freertos.c. */
void adas_rtos_create_tasks(void);
void adas_lock(void);
void adas_unlock(void);
#define ADAS_LOCK()   adas_lock()
#define ADAS_UNLOCK() adas_unlock()
#else
#define ADAS_LOCK()   ((void)0)
#define ADAS_UNLOCK() ((void)0)
#endif

#endif /* ADAS_APP_H */
