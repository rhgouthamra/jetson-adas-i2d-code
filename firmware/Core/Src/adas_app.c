/*
 * adas_app.c -- see adas_app.h and docs/PROTOCOL.md.
 *
 * Kept from the verified Phase-7 firmware: crc8() (poly 0x31, MSB-first, init 0x00; reference frame
 * AA 10 00 00 00 17 70 01 C2), the 72-byte circular-DMA receive buffer, START-byte frame sync, the
 * 4-byte ACK/NACK and the big-endian field decoding.
 *
 * Changed, each for a reason found in the Phase 1-5 review:
 *   - a CRC failure advances the parser by ONE byte (0xAA occurs inside payloads), not by 9;
 *   - only a valid ADAS_CONTROL refreshes the communication timer (heartbeats cannot keep a frozen
 *     decision layer driving);
 *   - EMERGENCY_STOP latches until reset;
 *   - values outside the PROTOCOL range are rejected (NACK), values inside it but beyond the VEHICLE
 *     limits are clamped (STATUS bit 4);
 *   - a UART error restarts the DMA reception instead of leaving the MCU deaf;
 *   - the temporary 0xD0 frame after every packet is removed; REQUEST_STATUS returns a STATUS frame.
 */
#include "adas_app.h"
#include <string.h>

extern UART_HandleTypeDef huart2;
extern TIM_HandleTypeDef  htim1;
extern TIM_HandleTypeDef  htim2;
#if ADAS_USE_IWDG
extern IWDG_HandleTypeDef hiwdg;
#endif

/* ------------------------------------------------------------------ protocol */
#define PKT_LEN               9U
#define RX_BUF_SIZE           (PKT_LEN * 8U)     /* 72 bytes, as in Phase 7 */
#define START_BYTE            0xAAU
#define STATUS_START          0xABU
#define STATUS_LEN            16U
#define CMD_ADAS_CONTROL      0x10U
#define CMD_EMERGENCY_STOP    0x11U
#define CMD_HEARTBEAT         0x12U
#define CMD_REQUEST_STATUS    0x13U
#define ACK_STATUS            0x06U
#define NACK_STATUS           0x15U
#define FLAG_AEB_ACTIVE       0x08U

#define BIT_MOTOR_BRAKE       0x01U
#define BIT_AEB_OVERRIDE      0x02U
#define BIT_UART_RECOVERED    0x04U
#define BIT_IWDG_RESET        0x08U
#define BIT_CLAMPED           0x10U
#define BIT_CONFIG_FAULT      0x20U

static uint8_t  rx_buf[RX_BUF_SIZE];
static uint8_t  pkt[PKT_LEN];
static uint32_t read_pos = 0U;
static volatile uint8_t uart_error_pending = 0U;

/* last decoded command (as received, before clamping) */
static int16_t  rx_steer_raw = 0;     /* 0.1 deg, + = right */
static uint8_t  rx_brake = 0;
static uint16_t rx_speed_raw = 0;     /* 0.01 km/h */
static uint8_t  rx_flags = 0;

/* supervision */
static adas_state_t state = ADAS_BOOT_SAFE;
static uint32_t last_ctrl_tick = 0U;
static uint32_t last_tick = 0U;
static uint8_t  status_bits = 0U;
static uint16_t crc_errors = 0U;

/* actuator targets and outputs */
static float    duty_l_target = 0.0f, duty_r_target = 0.0f;
static float    duty_l = 0.0f, duty_r = 0.0f;
static uint16_t servo_us_target = SERVO_CENTER_US, servo_us = SERVO_CENTER_US;
static bool     motor_brake = true;

static uint8_t crc8(const uint8_t *data, uint8_t len)
{
    uint8_t crc = 0x00U;
    for (uint8_t i = 0U; i < len; i++) {
        crc ^= data[i];
        for (uint8_t b = 0U; b < 8U; b++) {
            crc = (crc & 0x80U) ? (uint8_t)((crc << 1U) ^ 0x31U) : (uint8_t)(crc << 1U);
        }
    }
    return crc;
}

/* ------------------------------------------------------------------ actuators */
static void motor_pins(bool forward_l, bool forward_r, bool brake)
{
    if (brake) {
        HAL_GPIO_WritePin(ML_IN1_GPIO_Port, ML_IN1_Pin, MOTOR_BRAKE_LEVEL);
        HAL_GPIO_WritePin(ML_IN2_GPIO_Port, ML_IN2_Pin, MOTOR_BRAKE_LEVEL);
        HAL_GPIO_WritePin(MR_IN1_GPIO_Port, MR_IN1_Pin, MOTOR_BRAKE_LEVEL);
        HAL_GPIO_WritePin(MR_IN2_GPIO_Port, MR_IN2_Pin, MOTOR_BRAKE_LEVEL);
        return;
    }
    /* forward only: the decision layer never commands reverse */
    HAL_GPIO_WritePin(ML_IN1_GPIO_Port, ML_IN1_Pin, forward_l ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(ML_IN2_GPIO_Port, ML_IN2_Pin, GPIO_PIN_RESET);
    HAL_GPIO_WritePin(MR_IN1_GPIO_Port, MR_IN1_Pin, forward_r ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(MR_IN2_GPIO_Port, MR_IN2_Pin, GPIO_PIN_RESET);
}

static void write_outputs(void)
{
    uint32_t cl = (uint32_t)(duty_l * (float)(MOTOR_PWM_ARR + 1U) + 0.5f);
    uint32_t cr = (uint32_t)(duty_r * (float)(MOTOR_PWM_ARR + 1U) + 0.5f);
    if (cl > MOTOR_PWM_ARR + 1U) cl = MOTOR_PWM_ARR + 1U;
    if (cr > MOTOR_PWM_ARR + 1U) cr = MOTOR_PWM_ARR + 1U;
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, cl);          /* PA8  left  */
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_2, cr);          /* PA9  right */
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_3, servo_us);    /* PB10 servo, 1 us per tick */
    motor_pins(duty_l > 0.0f, duty_r > 0.0f, motor_brake);
}

static void apply_safe_outputs(void)
{
    duty_l = duty_r = duty_l_target = duty_r_target = 0.0f;
    servo_us = servo_us_target = SERVO_CENTER_US;
    motor_brake = true;
    write_outputs();
}

/* tan() for |x| <= 0.53 rad (30 deg), avoids libm; error < 1e-4 */
static float tan_small(float x)
{
    float x2 = x * x;
    return x * (1.0f + x2 * (1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (17.0f / 315.0f))));
}

static float duty_for_speed(float v)
{
    if (v <= 0.0f) return 0.0f;
    float d = v / V_FULL_SCALE_MPS;
    if (d < DUTY_MIN_RUN) d = DUTY_MIN_RUN;
    if (d > DUTY_MAX) d = DUTY_MAX;
    return d;
}

/* Command (protocol units) -> actuator targets. Returns true if anything was clamped. */
static bool set_targets_from_command(int16_t steer_raw, uint8_t brake, uint16_t speed_raw, uint8_t flags)
{
    bool clamped = false;
    int32_t s = steer_raw;
    if (s > STEER_LIMIT_DEG10)  { s = STEER_LIMIT_DEG10;  clamped = true; }
    if (s < -STEER_LIMIT_DEG10) { s = -STEER_LIMIT_DEG10; clamped = true; }
    float steer_deg_right = (float)s / 10.0f;

    float us = (float)SERVO_CENTER_US + (float)SERVO_DIR * steer_deg_right * SERVO_US_PER_DEG;
    if (us < (float)SERVO_MIN_US) us = (float)SERVO_MIN_US;
    if (us > (float)SERVO_MAX_US) us = (float)SERVO_MAX_US;
    servo_us_target = (uint16_t)(us + 0.5f);

    float v = (float)speed_raw / 360.0f;                /* 0.01 km/h -> m/s */
    if (v > SPEED_LIMIT_MPS) { v = SPEED_LIMIT_MPS; clamped = true; }
    v *= (float)(100U - brake) / 100.0f;                /* brake 1..99 scales speed, 100 stops */

    bool stop = (brake >= 100U) || ((flags & FLAG_AEB_ACTIVE) != 0U) || (v <= 0.0f);
    if (flags & FLAG_AEB_ACTIVE) status_bits |= BIT_AEB_OVERRIDE; else status_bits &= (uint8_t)~BIT_AEB_OVERRIDE;
    if (stop) {
        duty_l_target = duty_r_target = 0.0f;
        motor_brake = true;
    } else {
        float k = HALF_TRACK_OVER_WB * tan_small(-steer_deg_right * 0.01745329f);   /* + = turning left */
        duty_l_target = duty_for_speed(v * (1.0f - k));      /* inner (left) wheel slower in a left turn */
        duty_r_target = duty_for_speed(v * (1.0f + k));
        motor_brake = false;
    }
    return clamped;
}

static void control_tick(void)
{
    if (state != ADAS_ACTIVE) {
        apply_safe_outputs();
        return;
    }
    const float step = DUTY_RAMP_PER_S * (float)CONTROL_TICK_MS / 1000.0f;
    servo_us = servo_us_target;
    /* ramp up, stop immediately */
    duty_l = (duty_l_target < duty_l) ? duty_l_target : ((duty_l + step < duty_l_target) ? duty_l + step : duty_l_target);
    duty_r = (duty_r_target < duty_r) ? duty_r_target : ((duty_r + step < duty_r_target) ? duty_r + step : duty_r_target);
    write_outputs();
}

/* ------------------------------------------------------------------ replies */
static void send_ack(uint8_t status, uint8_t cmd)
{
    uint8_t ack[4] = {START_BYTE, status, cmd, 0U};
    ack[3] = crc8(&ack[1], 2U);
    HAL_UART_Transmit(&huart2, ack, sizeof(ack), 10U);
}

static void send_status(void)
{
    uint8_t f[STATUS_LEN];
    uint32_t age = (HAL_GetTick() - last_ctrl_tick) / 10U;
    f[0]  = STATUS_START;
    f[1]  = (uint8_t)state;
    f[2]  = (uint8_t)(((uint16_t)rx_steer_raw >> 8) & 0xFFU);
    f[3]  = (uint8_t)((uint16_t)rx_steer_raw & 0xFFU);
    f[4]  = rx_brake;
    f[5]  = (uint8_t)(rx_speed_raw >> 8);
    f[6]  = (uint8_t)(rx_speed_raw & 0xFFU);
    f[7]  = rx_flags;
    f[8]  = (uint8_t)(servo_us >> 8);
    f[9]  = (uint8_t)(servo_us & 0xFFU);
    f[10] = (uint8_t)(duty_l * 100.0f + 0.5f);
    f[11] = (uint8_t)(duty_r * 100.0f + 0.5f);
    f[12] = (uint8_t)(status_bits | (motor_brake ? BIT_MOTOR_BRAKE : 0U));
    f[13] = (uint8_t)(crc_errors > 255U ? 255U : crc_errors);
    f[14] = (uint8_t)(age > 255U ? 255U : age);
    f[15] = crc8(&f[1], 14U);
    HAL_UART_Transmit(&huart2, f, sizeof(f), 10U);
}

/* ------------------------------------------------------------------ packet handling */
static void process_packet(const uint8_t *p)
{
    uint8_t cmd = p[1];
    if (cmd == CMD_REQUEST_STATUS) {                    /* allowed in every state, never refreshes */
        send_ack(ACK_STATUS, cmd);
        send_status();
        return;
    }
    if (state == ADAS_ESTOP_LATCHED) {                  /* latched: refuse everything else */
        send_ack(NACK_STATUS, cmd);
        return;
    }
    switch (cmd) {
    case CMD_ADAS_CONTROL: {
        int16_t  steer = (int16_t)(((uint16_t)p[2] << 8) | p[3]);
        uint8_t  brake = p[4];
        uint16_t speed = (uint16_t)(((uint16_t)p[5] << 8) | p[6]);
        if (steer < -450 || steer > 450 || brake > 100U || speed > 10000U) {
            send_ack(NACK_STATUS, cmd);                 /* outside the PROTOCOL range: reject */
            return;
        }
        rx_steer_raw = steer; rx_brake = brake; rx_speed_raw = speed; rx_flags = p[7];
        if (set_targets_from_command(steer, brake, speed, p[7])) status_bits |= BIT_CLAMPED;
        else status_bits &= (uint8_t)~BIT_CLAMPED;
        state = ADAS_ACTIVE;
        last_ctrl_tick = HAL_GetTick();                 /* ONLY a valid control refreshes the timer */
        send_ack(ACK_STATUS, cmd);
        break;
    }
    case CMD_EMERGENCY_STOP:
        state = ADAS_ESTOP_LATCHED;
        apply_safe_outputs();
        send_ack(ACK_STATUS, cmd);
        break;
    case CMD_HEARTBEAT:
        send_ack(ACK_STATUS, cmd);                      /* link check only: does NOT refresh */
        break;
    default:
        send_ack(NACK_STATUS, cmd);
        break;
    }
}

static void uart_poll(void)
{
    uint32_t write_pos = RX_BUF_SIZE - __HAL_DMA_GET_COUNTER(huart2.hdmarx);
    if (write_pos >= RX_BUF_SIZE) write_pos = 0U;

    while (read_pos != write_pos) {
        if (rx_buf[read_pos] != START_BYTE) {
            read_pos = (read_pos + 1U) % RX_BUF_SIZE;
            continue;
        }
        uint32_t available = (write_pos >= read_pos) ? (write_pos - read_pos)
                                                     : (RX_BUF_SIZE - read_pos + write_pos);
        if (available < PKT_LEN) break;                 /* wait for the rest of the frame */
        for (uint32_t i = 0U; i < PKT_LEN; i++) pkt[i] = rx_buf[(read_pos + i) % RX_BUF_SIZE];
        if (crc8(&pkt[1], 7U) == pkt[8]) {
            read_pos = (read_pos + PKT_LEN) % RX_BUF_SIZE;
            ADAS_LOCK();                                /* command update is atomic w.r.t. control/safety */
            process_packet(pkt);
            ADAS_UNLOCK();
        } else {
            if (crc_errors < 0xFFFFU) crc_errors++;
            send_ack(NACK_STATUS, pkt[1]);
            read_pos = (read_pos + 1U) % RX_BUF_SIZE;   /* resynchronise byte by byte */
        }
    }
}

static void uart_restart(void)
{
    HAL_UART_AbortReceive(&huart2);
    memset(rx_buf, 0, sizeof(rx_buf));
    read_pos = 0U;
    HAL_UART_Receive_DMA(&huart2, rx_buf, RX_BUF_SIZE);
    status_bits |= BIT_UART_RECOVERED;
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    if (huart->Instance == USART2) uart_error_pending = 1U;   /* handled in the main loop */
}

/* ------------------------------------------------------------------ LED: state at a glance */
static void led_update(uint32_t now)
{
    uint32_t period;
    switch (state) {
    case ADAS_ACTIVE:         HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_SET); return;
    case ADAS_BOOT_SAFE:      period = 1000U; break;   /* slow blink: waiting for the Jetson */
    case ADAS_COMMS_FAILSAFE: period = 250U;  break;   /* fast blink: link lost */
    default:                  period = 100U;  break;   /* very fast: e-stop latched */
    }
    HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, ((now / (period / 2U)) & 1U) ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

/* ------------------------------------------------------------------ public */
/* Every pulse width and duty in this file assumes these clocks and timer settings. Read back from the
 * hardware registers, not from the CubeMX structs, so what is checked is what will run. HCLK == PCLKx
 * means the APB dividers are /1, so each timer clock equals its PCLK (no x2 timer-clock doubling). */
static bool timers_config_ok(void)
{
    return HAL_RCC_GetHCLKFreq()  == TIMER_CLOCK_HZ
        && HAL_RCC_GetPCLK1Freq() == TIMER_CLOCK_HZ
        && HAL_RCC_GetPCLK2Freq() == TIMER_CLOCK_HZ
        && htim1.Instance->PSC == MOTOR_PWM_PSC && htim1.Instance->ARR == MOTOR_PWM_ARR
        && htim2.Instance->PSC == SERVO_PWM_PSC && htim2.Instance->ARR == SERVO_PWM_ARR;
}

void adas_app_init(void)
{
    if (__HAL_RCC_GET_FLAG(RCC_FLAG_IWDGRST)) status_bits |= BIT_IWDG_RESET;
    __HAL_RCC_CLEAR_RESET_FLAGS();
#if ADAS_USE_IWDG
    __HAL_DBGMCU_FREEZE_IWDG();                         /* breakpoints must not trigger a reset */
#endif
    state = ADAS_BOOT_SAFE;
    apply_safe_outputs();                               /* compare values set BEFORE outputs start */
    if (timers_config_ok()) {
        HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_3);       /* servo: centred pulse from the first frame */
        HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_1);       /* motors: duty 0 (HAL also sets TIM1 MOE) */
        HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_2);
    } else {
        /* Wrong CubeMX clock/timer set-up: never start the PWM outputs. Latched until reset (same
         * handling as EMERGENCY_STOP); direction pins stay at brake level; STATUS still answers. */
        status_bits |= BIT_CONFIG_FAULT;
        state = ADAS_ESTOP_LATCHED;
    }
    HAL_UART_Receive_DMA(&huart2, rx_buf, RX_BUF_SIZE);
    last_ctrl_tick = last_tick = HAL_GetTick();
}

/* ---- the three parts of the main loop (Stage 5: one FreeRTOS task each, see adas_rtos.c) ---- */
void adas_comm_step(void)
{
    if (uart_error_pending) {
        uart_error_pending = 0U;
        uart_restart();
    }
    uart_poll();
}

void adas_safety_step(uint32_t now)
{
    /* 'now' must be read AFTER the comm step: handling a burst of frames (ACK 0.35 ms, STATUS 1.7 ms on the
     * wire) can cross a tick boundary, so last_ctrl_tick may be later than a 'now' read before it. The unsigned
     * difference then wrapped to ~4e9 and forced a false COMMS_FAILSAFE (bench, 21 Nov). The signed
     * comparison also keeps any such case harmless (and covers the task version, where comm runs apart). */
    ADAS_LOCK();
    if (state == ADAS_ACTIVE && (int32_t)(now - last_ctrl_tick) > (int32_t)FAILSAFE_TIMEOUT_MS) {
        state = ADAS_COMMS_FAILSAFE;
        apply_safe_outputs();
    }
    ADAS_UNLOCK();
    led_update(now);
}

void adas_control_step(uint32_t now)
{
    if ((now - last_tick) >= CONTROL_TICK_MS) {
        last_tick = now;
        ADAS_LOCK();
        control_tick();
        ADAS_UNLOCK();
    }
}

/* ---- Stage 3 test: deliberate hang, to prove the IWDG resets the MCU ---- */
bool adas_iwdg_test_hang_requested(void)
{
#if ADAS_IWDG_TEST
#if !defined(B1_Pin) || !defined(B1_GPIO_Port)
#error "ADAS_IWDG_TEST needs the Nucleo user button: in CubeMX set PC13 = GPIO_Input with User Label B1"
#endif
    return HAL_GPIO_ReadPin(B1_GPIO_Port, B1_Pin) == GPIO_PIN_RESET;   /* B1 is active low on the Nucleo */
#else
    return false;
#endif
}

void adas_app_loop(void)
{
    adas_comm_step();
    uint32_t now = HAL_GetTick();       /* after the comm step, see adas_safety_step() */
    adas_safety_step(now);
    adas_control_step(now);
#if ADAS_IWDG_TEST
    if (adas_iwdg_test_hang_requested()) {
        for (;;) { }                    /* hang: no refresh -> IWDG reset within 170-470 ms */
    }
#endif
#if ADAS_USE_IWDG
    HAL_IWDG_Refresh(&hiwdg);
#endif
}

/* ------------------------------------------------------------------ Stage 1: PWM self-test */
/* Actuators DISCONNECTED. Every 2 s the outputs step through the table; measure each on the scope. */
static const struct { uint16_t servo_us; uint8_t duty_l_pct; uint8_t duty_r_pct; } selftest[] = {
    {1500U,  0U,  0U},     /* step 0: servo centre, motors off (brake pins) */
    {1167U, 25U, 50U},     /* step 1: servo -30 deg endpoint, L 25 %, R 50 % */
    {1833U, 50U, 25U},     /* step 2: servo +30 deg endpoint, L 50 %, R 25 % */
    {1500U, 80U, 80U},     /* step 3: centre, both at DUTY_MAX 80 % */
};
static uint32_t st_t0 = 0U;
static uint8_t  st_step = 0xFFU;

void adas_pwm_selftest_start(void)
{
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_3, SERVO_CENTER_US);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, 0U);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_2, 0U);
    motor_pins(false, false, true);
    HAL_TIM_PWM_Start(&htim2, TIM_CHANNEL_3);
    HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_1);
    HAL_TIM_PWM_Start(&htim1, TIM_CHANNEL_2);
    st_t0 = HAL_GetTick();
}

void adas_pwm_selftest_poll(void)
{
    uint8_t step = (uint8_t)(((HAL_GetTick() - st_t0) / 2000U) % (sizeof(selftest) / sizeof(selftest[0])));
    if (step == st_step) return;
    st_step = step;
    __HAL_TIM_SET_COMPARE(&htim2, TIM_CHANNEL_3, selftest[step].servo_us);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_1, (uint32_t)selftest[step].duty_l_pct * (MOTOR_PWM_ARR + 1U) / 100U);
    __HAL_TIM_SET_COMPARE(&htim1, TIM_CHANNEL_2, (uint32_t)selftest[step].duty_r_pct * (MOTOR_PWM_ARR + 1U) / 100U);
    motor_pins(selftest[step].duty_l_pct > 0U, selftest[step].duty_r_pct > 0U,
               selftest[step].duty_l_pct == 0U && selftest[step].duty_r_pct == 0U);
}
