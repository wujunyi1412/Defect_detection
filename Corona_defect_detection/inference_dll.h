#pragma once

#ifdef _WIN32
#define DLL_EXPORT __declspec(dllexport)
#else
#define DLL_EXPORT __attribute__((visibility("default")))
#endif

#include <memory>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace InspectionDLL {

struct DetectionResult {
    std::string name;
    int area;
    float x, y, w, h;
    float contrast;
    float score;
    cv::Mat mask;
};

struct FilteredDetectionResult {
    DetectionResult detail;
    std::string source;
    std::string reason;
};

struct MaskOverlayOptions {
    bool enabled = false;
    int color_r = 255;
    int color_g = 0;
    int color_b = 0;
    float alpha = 0.35f;
};

struct InferenceResult {
    std::string result; // "OK" or "NG"
    std::vector<DetectionResult> details;
    // Diagnostic-only results used by the overlay. They do not affect result/details.
    std::vector<FilteredDetectionResult> filtered_details;
    float yolo_score;
    float patchcore_score;
    float patchcore_area_ratio;
    bool zone_mono_valid = false;
    bool draw_zone_mono = false;
    std::vector<cv::Point2f> zone_mono_polygon;
};

class InspectionEngine {
public:
    DLL_EXPORT InspectionEngine();
    DLL_EXPORT ~InspectionEngine();

    DLL_EXPORT bool Initialize(const std::string& config_path);

    DLL_EXPORT bool ProcessImage(const cv::Mat& input_image, InferenceResult& output);
    
    DLL_EXPORT bool ProcessImagePath(const std::string& image_path, InferenceResult& output);

    DLL_EXPORT bool ProcessFloatArry(const float* image_arry, InferenceResult& output, int width, int height);
    
    DLL_EXPORT void SetThresholds(float score_thresh, float area_thresh, float mask_area_thresh);

    DLL_EXPORT void SetYoloNmsMode(bool class_aware);

    DLL_EXPORT bool ShouldDrawDefectBox() const;

    DLL_EXPORT bool ShouldExpandDefectBox() const;

    DLL_EXPORT bool ShouldDrawBoxDetails() const;

    DLL_EXPORT bool ShouldConcatOriginalImage() const;

    DLL_EXPORT MaskOverlayOptions GetMaskOverlayOptions() const;

    DLL_EXPORT const std::string& GetLastError() const;
    
    DLL_EXPORT void Release();

private:
    class Impl;
    std::unique_ptr<Impl> pImpl;
};

} // namespace InspectionDLL
