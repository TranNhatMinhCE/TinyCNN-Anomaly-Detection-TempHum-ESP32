#include <Arduino.h>
#include "temp_humi_monitor.h"
#include "AnomalyDetector.h"
#include "AIFeatureEngine.h"

extern QueueHandle_t sensorQueue;

void tinyMLTask(void *pvParameters) {
    // 1. Khởi tạo các đối tượng cục bộ bên trong Task (Không biến toàn cục)
    static AnomalyDetector detector;
    static FeatureEngine engine;
    
    // Khởi tạo detector (nạp model, phân bổ tensor)
    if (!detector.begin()) {
        Serial.println("[-] AI Detector initialization failed!");
        vTaskDelete(NULL);
    }

    RawSensorData receivedData;

    Serial.println("[+] tinyMLTask is running...");

    while (1) {
        // 2. Chờ nhận dữ liệu từ Queue cảm biến
        // Ở đây ta chờ tối đa 2 giây, nếu không có dữ liệu thì loop lại
        if (xQueueReceive(sensorQueue, &receivedData, pdMS_TO_TICKS(2000)) == pdPASS) {

            Serial.print("Humidity: ");
            Serial.print(receivedData.humidity);
            Serial.print("%  Temperature: ");
            Serial.print(receivedData.temperature);
            Serial.println("°C");
            
            // 3. Tiền xử lý: Biến đổi 2 thông số thô thành mảng phẳng 220 đặc trưng
            // Hàm này tự thực hiện: Median Filter, Gradient, Std Dev, FFT và Scaling
            float* input_tensor = engine.get_ai_input(
                receivedData.temperature, 
                receivedData.humidity
            );

            // 4. Suy luận (Inference)
            unsigned long start_time = millis();
            float anomaly_score = detector.predict(input_tensor);
            unsigned long inference_time = millis() - start_time;

            Serial.print("[+] AI inference result: anomaly_score = ");
            Serial.println(anomaly_score);

            // 5. Xử lý kết quả dựa trên ngưỡng 0.5 (Sigmoid)
            if (anomaly_score >= 0.0f) { // Kiểm tra nếu không có lỗi (-1.0f)
                if (anomaly_score > 0.5f) {
                    Serial.printf("!!! CẢNH BÁO: Phát hiện bất thường (%.4f) !!!\n", anomaly_score);
                    // Gửi lệnh bật chuông hoặc ngắt thiết bị tại đây
                } else {
                    Serial.printf("[OK] Trạng thái bình thường (%.4f)\n", anomaly_score);
                }
                
                // Log hiệu suất để đánh giá (Nhiệm vụ 5)
                Serial.printf("   > Thời gian suy luận: %lu ms\n", inference_time);
            }
            else {
                Serial.println("[!] Predict failed due to invalid input or inference error.");
            }
            
            Serial.println("-----------------------------------");
        }
        
        // Task delay để nhường tài nguyên cho các Task khác
        vTaskDelay(pdMS_TO_TICKS(10)); 
    }
}

void runAIModelMockTest(AnomalyDetector &detector);

void setup() {
    Serial.begin(115200);
    setupTime();
    sensorQueue = xQueueCreate(10, sizeof(RawSensorData));

    // global_setup();
    // device_setup();
    // task_create();

    xTaskCreate(temp_humi_monitor, "Task TEMP HUMI Monitor", 2048, NULL, 2, NULL);
    xTaskCreate(tinyMLTask, "TinyML_Task", 16384, NULL, 2, NULL);
    
    // static AnomalyDetector detector;
    // if (detector.begin()) {
    //     runAIModelMockTest(detector);
    // }
}

void loop() {
    vTaskDelete(NULL); // Everything is handled in tasks
}

void runAIModelMockTest(AnomalyDetector &detector) {
    Serial.println("\n========== STARTING AI MOCK TEST ==========");
    
    // Tạo buffer giả lập 220 phần tử (20 frames x 11 features)
    float mock_input[220];

    // KỊCH BẢN 1: Dữ liệu "Trung tính" (Tất cả là 0.5f)
    for(int i=0; i<220; i++) mock_input[i] = 0.5f;
    float score1 = detector.predict(mock_input);
    Serial.printf("[Test 1 - Neutral] Input: All 0.5f | Result Score: %.4f\n", score1);

    // KỊCH BẢN 2: Dữ liệu "Cực đoan" (Tất cả là 1.0f)
    for(int i=0; i<220; i++) mock_input[i] = 1.0f;
    float score2 = detector.predict(mock_input);
    Serial.printf("[Test 2 - Extreme] Input: All 1.0f | Result Score: %.4f\n", score2);

    // KỊCH BẢN 3: Kiểm tra sự "Nhiễm độc" (Chèn 1 giá trị NAN)
    mock_input[0] = NAN;
    float score3 = detector.predict(mock_input);
    Serial.printf("[Test 3 - NaN Poison] Input: Contains NaN | Result Score: %.4f\n", score3);

    // KỊCH BẢN 4: Lấy 1 dòng nhãn 0 từ CSV
    float real_normal_sample[11] = {
        0.9998512678485263,  // Feature 0: hour_sin
        0.9994665334872302,  // Feature 1: hour_cos
        0.0000000000000000,  // Feature 2: location_id
        0.0301810865191151,  // Feature 3: temp_smooth
        0.45931758530183725, // Feature 4: hum_smooth
        0.3196721311475417,  // Feature 5: temp_gradient
        0.4779874213836483,  // Feature 6: hum_gradient
        0.027266373370666536,// Feature 7: temp_std
        0.0023846799372223607, // Feature 8: hum_std
        0.02016589427614187,  // Feature 9: temp_fft
        0.0017591283161080542  // Feature 10: hum_fft
    };
    for(int i=0; i<20; i++) {
        memcpy(mock_input + (i*11), real_normal_sample, 11 * sizeof(float));
    }
    float score = detector.predict(mock_input);
    Serial.printf("[Test 4 - Real Normal] Result: %.4f\n", score);
    
    Serial.println("========== MOCK TEST FINISHED ==========\n");
}