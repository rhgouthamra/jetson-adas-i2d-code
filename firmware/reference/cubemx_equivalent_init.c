/*
 * cubemx_equivalent_init.c -- REFERENCE ONLY. What CubeMX generates for the Stage-1/Stage-3 settings
 * (TIM1 CH1/CH2 PWM 10 kHz, TIM2 CH3 PWM 50 Hz on PB10, PB12-PB15 outputs, IWDG ~250 ms), written by
 * hand so the application can be compile- and link-checked before CubeMX is run. In the real project
 * these functions come from CubeMX (main.c / stm32f4xx_hal_msp.c); compare against them, do not copy.
 */
#include "main.h"

TIM_HandleTypeDef htim1;
TIM_HandleTypeDef htim2;
IWDG_HandleTypeDef hiwdg;

void HAL_TIM_MspPostInit(TIM_HandleTypeDef *htim);

void MX_TIM1_Init(void)
{
    TIM_OC_InitTypeDef oc = {0};
    TIM_BreakDeadTimeConfigTypeDef bdt = {0};
    htim1.Instance = TIM1;
    htim1.Init.Prescaler = 0;                     /* 16 MHz */
    htim1.Init.CounterMode = TIM_COUNTERMODE_UP;
    htim1.Init.Period = 1599;                     /* 10 kHz */
    htim1.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
    htim1.Init.RepetitionCounter = 0;
    htim1.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_ENABLE;
    if (HAL_TIM_PWM_Init(&htim1) != HAL_OK) Error_Handler();
    oc.OCMode = TIM_OCMODE_PWM1;
    oc.Pulse = 0;
    oc.OCPolarity = TIM_OCPOLARITY_HIGH;
    oc.OCNPolarity = TIM_OCNPOLARITY_HIGH;
    oc.OCFastMode = TIM_OCFAST_DISABLE;
    oc.OCIdleState = TIM_OCIDLESTATE_RESET;
    oc.OCNIdleState = TIM_OCNIDLESTATE_RESET;
    if (HAL_TIM_PWM_ConfigChannel(&htim1, &oc, TIM_CHANNEL_1) != HAL_OK) Error_Handler();
    if (HAL_TIM_PWM_ConfigChannel(&htim1, &oc, TIM_CHANNEL_2) != HAL_OK) Error_Handler();
    bdt.OffStateRunMode = TIM_OSSR_DISABLE;
    bdt.OffStateIDLEMode = TIM_OSSI_DISABLE;
    bdt.LockLevel = TIM_LOCKLEVEL_OFF;
    bdt.DeadTime = 0;
    bdt.BreakState = TIM_BREAK_DISABLE;
    bdt.BreakPolarity = TIM_BREAKPOLARITY_HIGH;
    bdt.AutomaticOutput = TIM_AUTOMATICOUTPUT_DISABLE;
    if (HAL_TIMEx_ConfigBreakDeadTime(&htim1, &bdt) != HAL_OK) Error_Handler();
    HAL_TIM_MspPostInit(&htim1);
}

void MX_TIM2_Init(void)
{
    TIM_OC_InitTypeDef oc = {0};
    htim2.Instance = TIM2;
    htim2.Init.Prescaler = 15;                    /* 16 MHz / 16 = 1 MHz -> 1 us per tick */
    htim2.Init.CounterMode = TIM_COUNTERMODE_UP;
    htim2.Init.Period = 19999;                    /* 20 ms = 50 Hz */
    htim2.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
    htim2.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_ENABLE;
    if (HAL_TIM_PWM_Init(&htim2) != HAL_OK) Error_Handler();
    oc.OCMode = TIM_OCMODE_PWM1;
    oc.Pulse = 1500;
    oc.OCPolarity = TIM_OCPOLARITY_HIGH;
    oc.OCFastMode = TIM_OCFAST_DISABLE;
    if (HAL_TIM_PWM_ConfigChannel(&htim2, &oc, TIM_CHANNEL_3) != HAL_OK) Error_Handler();
    HAL_TIM_MspPostInit(&htim2);
}

void MX_IWDG_Init(void)
{
    hiwdg.Instance = IWDG;
    hiwdg.Init.Prescaler = IWDG_PRESCALER_32;     /* 32 kHz / 32 = 1 kHz */
    hiwdg.Init.Reload = 249;                      /* 250 ms */
    if (HAL_IWDG_Init(&hiwdg) != HAL_OK) Error_Handler();
}

void MX_GPIO_Motor_Init(void)                     /* the PB12-PB15 part CubeMX adds to MX_GPIO_Init */
{
    GPIO_InitTypeDef g = {0};
    __HAL_RCC_GPIOB_CLK_ENABLE();
    HAL_GPIO_WritePin(GPIOB, ML_IN1_Pin | ML_IN2_Pin | MR_IN1_Pin | MR_IN2_Pin, GPIO_PIN_RESET);
    g.Pin = ML_IN1_Pin | ML_IN2_Pin | MR_IN1_Pin | MR_IN2_Pin;
    g.Mode = GPIO_MODE_OUTPUT_PP;
    g.Pull = GPIO_NOPULL;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOB, &g);
}

void HAL_TIM_PWM_MspInit(TIM_HandleTypeDef *htim)
{
    if (htim->Instance == TIM1) __HAL_RCC_TIM1_CLK_ENABLE();
    else if (htim->Instance == TIM2) __HAL_RCC_TIM2_CLK_ENABLE();
}

void HAL_TIM_MspPostInit(TIM_HandleTypeDef *htim)
{
    GPIO_InitTypeDef g = {0};
    if (htim->Instance == TIM1) {                 /* PA8 TIM1_CH1, PA9 TIM1_CH2 */
        __HAL_RCC_GPIOA_CLK_ENABLE();
        g.Pin = GPIO_PIN_8 | GPIO_PIN_9;
        g.Mode = GPIO_MODE_AF_PP;
        g.Pull = GPIO_NOPULL;
        g.Speed = GPIO_SPEED_FREQ_LOW;
        g.Alternate = GPIO_AF1_TIM1;
        HAL_GPIO_Init(GPIOA, &g);
    } else if (htim->Instance == TIM2) {          /* PB10 TIM2_CH3 */
        __HAL_RCC_GPIOB_CLK_ENABLE();
        g.Pin = GPIO_PIN_10;
        g.Mode = GPIO_MODE_AF_PP;
        g.Pull = GPIO_NOPULL;
        g.Speed = GPIO_SPEED_FREQ_LOW;
        g.Alternate = GPIO_AF1_TIM2;
        HAL_GPIO_Init(GPIOB, &g);
    }
}
