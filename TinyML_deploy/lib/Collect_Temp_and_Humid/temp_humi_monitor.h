#ifndef __TEMP_HUMI_MONITOR__
#define __TEMP_HUMI_MONITOR__
#include <Arduino.h>
#include "LiquidCrystal_I2C.h"
#include "DHT20.h"
#include <WiFi.h>
#include "time.h"

// Cấu trúc để nhận dữ liệu từ Queue cảm biến
struct RawSensorData {
    float temperature;
    float humidity;
};

extern QueueHandle_t sensorQueue;

void temp_humi_monitor(void *pvParameters);

#endif