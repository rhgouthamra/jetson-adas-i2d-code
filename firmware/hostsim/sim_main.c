/* Firmware-in-the-loop host simulation: runs the UNCHANGED adas_app.c on a PC as a virtual serial device.
 *   stdin  = bytes the Jetson sends (written into the circular "DMA" buffer like USART2 RX DMA would)
 *   stdout = bytes the STM32 transmits (ACK/NACK, STATUS)
 * Main thread = the STM32 main loop calling adas_app_loop(); reader thread = the DMA engine. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <io.h>
#include <fcntl.h>
#include "main.h"
#include "adas_app.h"

GPIO_TypeDef sim_gpioa, sim_gpiob, sim_gpioc;
IWDG_HandleTypeDef hiwdg;                 /* used only when built with ADAS_USE_IWDG=1 */
static volatile unsigned long iwdg_refreshes = 0;
volatile int sim_iwdg_reset_flag = 0;     /* RCC_FLAG_IWDGRST after an emulated watchdog reset */
static volatile uint32_t b1_press_tick = 0; static volatile int b1_pressed = 0;
DMA_HandleTypeDef hdma_usart2_rx;
UART_HandleTypeDef huart2 = {USART2, &hdma_usart2_rx};
/* Timer registers as the CubeMX init leaves them (Stage 1 verified on the scope). Environment variable
 * ADAS_SIM_BAD_TIMER=1 reproduces the 21 Nov CubeMX slip (TIM1 ARR 65535) to test the start-up check. */
static TIM_TypeDef sim_tim1 = {0U, 1599U}, sim_tim2 = {15U, 19999U};
TIM_HandleTypeDef htim1 = {.Instance = &sim_tim1}, htim2 = {.Instance = &sim_tim2};
uint32_t HAL_RCC_GetHCLKFreq(void)  { return 16000000U; }
uint32_t HAL_RCC_GetPCLK1Freq(void) { return 16000000U; }
uint32_t HAL_RCC_GetPCLK2Freq(void) { return 16000000U; }

static volatile uint8_t *dma_buf = NULL;
static volatile uint32_t dma_size = 0, dma_wpos = 0;
static volatile int stdin_open = 1;
static LARGE_INTEGER t0, freq;

uint32_t sim_dma_counter(void) { return dma_buf ? dma_size - dma_wpos : dma_size; }
uint32_t HAL_GetTick(void)
{
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (uint32_t)((t.QuadPart - t0.QuadPart) * 1000 / freq.QuadPart);
}
void HAL_GPIO_WritePin(GPIO_TypeDef *p, uint16_t pin, GPIO_PinState s)
{
    if (s) p->odr |= pin; else p->odr &= (uint32_t)~pin;
}
HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *h, const uint8_t *d, uint16_t n, uint32_t to)
{
    (void)h; (void)to;
    fwrite(d, 1, n, stdout); fflush(stdout);
    /* Blocking for the real wire time at 115200 8-N-1 (86.8 us per byte), as HAL_UART_Transmit does on
     * the STM32. Without this the sim hid the 21 Nov tick-wrap failsafe bug that the hardware exposed. */
    LARGE_INTEGER a, b; QueryPerformanceCounter(&a);
    LONGLONG wait = freq.QuadPart * (LONGLONG)n * 868 / 10000000;
    do { QueryPerformanceCounter(&b); } while (b.QuadPart - a.QuadPart < wait);
    return HAL_OK;
}
HAL_StatusTypeDef HAL_UART_Receive_DMA(UART_HandleTypeDef *h, uint8_t *d, uint16_t n)
{
    (void)h; dma_size = n; dma_wpos = 0; dma_buf = d; return HAL_OK;
}
HAL_StatusTypeDef HAL_UART_AbortReceive(UART_HandleTypeDef *h) { (void)h; dma_buf = NULL; return HAL_OK; }
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *h, uint32_t ch) { h->started[(ch >> 2) + 1] = 1; return HAL_OK; }
HAL_StatusTypeDef HAL_IWDG_Refresh(IWDG_HandleTypeDef *h) { (void)h; iwdg_refreshes++; return HAL_OK; }
/* B1 is never pressed in the sim (pin high = released); ADAS_SIM_B1_PRESSED=1 holds it down from start-up. */
/* Test hook 0xEE 0xB1 on stdin = B1 pressed for 500 ms (like a short press on the board). */
GPIO_PinState HAL_GPIO_ReadPin(GPIO_TypeDef *p, uint16_t pin)
{
    (void)p; (void)pin;
    if (getenv("ADAS_SIM_B1_PRESSED")) return GPIO_PIN_RESET;
    return (b1_pressed && HAL_GetTick() - b1_press_tick < 500U) ? GPIO_PIN_RESET : GPIO_PIN_SET;
}

static DWORD WINAPI dma_engine(LPVOID arg)
{
    (void)arg;
    unsigned char b[64];
    for (;;) {
        int n = _read(0, b, sizeof(b));
        if (n <= 0) { stdin_open = 0; return 0; }
        for (int i = 0; i < n; i++) {
            if (b[i] == 0xEE && i + 1 < n && b[i + 1] == 0xEE) {  /* test hook: 0xEE 0xEE = UART error */
                HAL_UART_ErrorCallback(&huart2); i++; continue;
            }
            if (b[i] == 0xEE && i + 1 < n && b[i + 1] == 0xB1) {  /* test hook: 0xEE 0xB1 = press B1 */
                b1_press_tick = HAL_GetTick(); b1_pressed = 1; i++; continue;
            }
            if (dma_buf) { dma_buf[dma_wpos] = b[i]; dma_wpos = (dma_wpos + 1U) % dma_size; }
        }
    }
}

#if ADAS_USE_IWDG && !ADAS_USE_RTOS
/* IWDG emulation (bare-metal build): if the main loop stops refreshing for 250 ms (the CubeMX setting), do
 * what the MCU does -- a full reset: this process starts a fresh copy of itself on the SAME serial pipes
 * (inherited stdin/stdout, so the host keeps its link like the ST-LINK VCP does), with RCC_FLAG_IWDGRST set
 * through ADAS_SIM_IWDGRST=1, and exits. All RAM state is therefore reset, as on the MCU. */
static DWORD WINAPI iwdg_emulator(LPVOID arg)
{
    (void)arg;
    unsigned long last = iwdg_refreshes; uint32_t t_last = HAL_GetTick();
    while (stdin_open) {
        Sleep(5);
        if (iwdg_refreshes != last) { last = iwdg_refreshes; t_last = HAL_GetTick(); continue; }
        if (HAL_GetTick() - t_last >= 250U) {
            fprintf(stderr, "[sim] IWDG reset after %lu ms without refresh\n", (unsigned long)(HAL_GetTick() - t_last));
            char exe[MAX_PATH];
            GetModuleFileNameA(NULL, exe, sizeof(exe));
            SetEnvironmentVariableA("ADAS_SIM_IWDGRST", "1");
            STARTUPINFOA si; PROCESS_INFORMATION pi;
            ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
            si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
            si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
            if (!CreateProcessA(exe, NULL, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi))
                fprintf(stderr, "[sim] IWDG restart failed: %lu\n", (unsigned long)GetLastError());
            ExitProcess(0);
        }
    }
    return 0;
}
#endif

int main(void)
{
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    QueryPerformanceFrequency(&freq); QueryPerformanceCounter(&t0);
    if (getenv("ADAS_SIM_BAD_TIMER")) sim_tim1.ARR = 65535U;
    if (getenv("ADAS_SIM_IWDGRST")) sim_iwdg_reset_flag = 1;   /* started by the IWDG emulation */
    adas_app_init();
    CreateThread(NULL, 0, dma_engine, NULL, 0, NULL);
#if ADAS_USE_RTOS
    {   /* Stage 5: the three tasks of adas_rtos.c on host threads (hostsim/sim_rtos.c) */
        extern void sim_rtos_init(void);
        sim_rtos_init();
        adas_rtos_create_tasks();
        while (stdin_open) Sleep(5);
    }
#else
#if ADAS_USE_IWDG
    CreateThread(NULL, 0, iwdg_emulator, NULL, 0, NULL);
#endif
    while (stdin_open) {
        adas_app_loop();
        Sleep(0);
    }
#endif
    fprintf(stderr, "[sim] IWDG refreshes: %lu\n", iwdg_refreshes);
    return 0;
}
