#include "temp_humi_monitor.h"

DHT20 dht20;
RawSensorData data;
QueueHandle_t sensorQueue;

void temp_humi_monitor(void *pvParameters){

    Wire.begin(SDA, SCL);
    dht20.begin();

    while (1){
        /* code */
        
        dht20.read();
        // Reading temperature in Celsius
        float temperature = dht20.getTemperature();
        // Reading humidity
        float humidity = dht20.getHumidity();

        // Check if any reads failed and exit early
        if (isnan(temperature) || isnan(humidity)) {
            Serial.println("Failed to read from DHT sensor!");
            temperature = humidity =  -1;
            //return;
        }

        //Update global variables for temperature and humidity
        data.temperature = temperature;
        data.humidity = humidity;
        
        xQueueSend(sensorQueue, &data, portMAX_DELAY);

        // Print the results
        // Serial.print("Humidity: ");
        // Serial.print(humidity);
        // Serial.print("%  Temperature: ");
        // Serial.print(temperature);
        // Serial.println("°C");
        
        vTaskDelay(500);
    }
    
}