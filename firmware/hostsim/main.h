/* Host-simulation stand-in for the CubeMX main.h: just enough HAL for adas_app.c to compile UNCHANGED
 * on a PC. Used only by hostsim/sim_main.c (firmware-in-the-loop tests); never part of the STM32 build. */
#ifndef MAIN_H_HOSTSIM
#define MAIN_H_HOSTSIM
#include <stdint.h>

typedef enum { HAL_OK = 0, HAL_ERROR = 1 } HAL_StatusTypeDef;
typedef struct { int dummy; } DMA_HandleTypeDef;
typedef struct { int Instance; DMA_HandleTypeDef *hdmarx; } UART_HandleTypeDef;
typedef struct { uint32_t PSC; uint32_t ARR; } TIM_TypeDef;
typedef struct { TIM_TypeDef *Instance; uint32_t ccr[5]; int started[5]; } TIM_HandleTypeDef;
typedef struct { int dummy; } IWDG_HandleTypeDef;
typedef struct { uint32_t odr; } GPIO_TypeDef;
typedef enum { GPIO_PIN_RESET = 0, GPIO_PIN_SET = 1 } GPIO_PinState;

#define USART2 2
#define TIM_CHANNEL_1 0x00U
#define TIM_CHANNEL_2 0x04U
#define TIM_CHANNEL_3 0x08U
#define __HAL_TIM_SET_COMPARE(h, ch, v) ((h)->ccr[((ch) >> 2) + 1] = (uint32_t)(v))
#define __HAL_DMA_GET_COUNTER(h) sim_dma_counter()
#define RCC_FLAG_IWDGRST 0
#define __HAL_RCC_GET_FLAG(f) (sim_iwdg_reset_flag)   /* set by the sim's IWDG emulation */
#define __HAL_RCC_CLEAR_RESET_FLAGS() (sim_iwdg_reset_flag = 0)
#define __HAL_DBGMCU_FREEZE_IWDG() ((void)0)

extern GPIO_TypeDef sim_gpioa, sim_gpiob, sim_gpioc;
#define GPIOA (&sim_gpioa)
#define GPIOB (&sim_gpiob)
#define GPIOC (&sim_gpioc)
#define GPIO_PIN_5  0x0020U
#define GPIO_PIN_12 0x1000U
#define GPIO_PIN_13 0x2000U
#define GPIO_PIN_14 0x4000U
#define GPIO_PIN_15 0x8000U
#define LD2_Pin GPIO_PIN_5
#define LD2_GPIO_Port GPIOA
#define ML_IN1_Pin GPIO_PIN_12
#define ML_IN1_GPIO_Port GPIOB
#define ML_IN2_Pin GPIO_PIN_13
#define ML_IN2_GPIO_Port GPIOB
#define MR_IN1_Pin GPIO_PIN_14
#define MR_IN1_GPIO_Port GPIOB
#define MR_IN2_Pin GPIO_PIN_15
#define MR_IN2_GPIO_Port GPIOB
#define B1_Pin GPIO_PIN_13          /* Nucleo user button PC13 (Stage 3 IWDG test) */
#define B1_GPIO_Port GPIOC

extern volatile int sim_iwdg_reset_flag;
uint32_t sim_dma_counter(void);
uint32_t HAL_GetTick(void);
void HAL_GPIO_WritePin(GPIO_TypeDef *port, uint16_t pin, GPIO_PinState s);
GPIO_PinState HAL_GPIO_ReadPin(GPIO_TypeDef *port, uint16_t pin);
HAL_StatusTypeDef HAL_UART_Transmit(UART_HandleTypeDef *h, const uint8_t *d, uint16_t n, uint32_t to);
HAL_StatusTypeDef HAL_UART_Receive_DMA(UART_HandleTypeDef *h, uint8_t *d, uint16_t n);
HAL_StatusTypeDef HAL_UART_AbortReceive(UART_HandleTypeDef *h);
HAL_StatusTypeDef HAL_TIM_PWM_Start(TIM_HandleTypeDef *h, uint32_t ch);
HAL_StatusTypeDef HAL_IWDG_Refresh(IWDG_HandleTypeDef *h);
uint32_t HAL_RCC_GetHCLKFreq(void);
uint32_t HAL_RCC_GetPCLK1Freq(void);
uint32_t HAL_RCC_GetPCLK2Freq(void);
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart);
#endif
