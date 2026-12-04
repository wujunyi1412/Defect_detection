#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace InspectionConfig {

enum class TraditionalMeasureMode {
    None,
    Dark,
    Bright,
};

// Selects the geometry-refinement algorithm independently from defect polarity.
// MaskGuided uses the YOLO mask as a spatial prior and image residuals to refine
// the final foreground boundary. HybridCascade is the GrayAdaptive V2 path: its
// grayscale segmentation remains authoritative and the mask is only a soft prior.
enum class DefectRefinementMethod {
    None,
    GrayAdaptive,
    MaskGuided,
    HybridCascade,
    Invalid,
};

enum class DefectPolarity {
    Auto,
    Dark,
    Bright,
    Invalid,
};

// Type-name compatibility for code built during the transition.
using DefectRefinementPolarity = DefectPolarity;

enum class ContrastFilterDirection {
    LessEqual,
    GreaterEqual,
    Invalid,
};

enum class FilteredDefectSource {
    All,
    Yolo,
    PatchCore,
    Invalid,
};

struct FilteredDefectSizeFilterConfig {
    bool enable = false;
    float max_width = 50.0f;
    float max_height = 50.0f;
};

struct CategoryFilterConfig {
    bool enable = true;
    float confidence_threshold = 0.0f;
    float contrast_threshold = 0.0f;
    int min_width = 0;
    int min_height = 0;
    float contrast_threshold_1 = 0.0f;
    float contrast_threshold_2 = 0.0f;
    float contrast_threshold_3 = 0.0f;
    ContrastFilterDirection contrast_direction = ContrastFilterDirection::LessEqual;
    float confidence_threshold_0 = 0.0f;
    int min_width_0 = 0;
    int min_height_0 = 0;
    int min_area_0 = 0;
    float confidence_threshold_1 = 0.0f;
    int min_width_1 = 0;
    int min_height_1 = 0;
    int min_area_1 = 0;
    float confidence_threshold_2 = 0.0f;
    int min_width_2 = 0;
    int min_height_2 = 0;
    int min_area_2 = 0;
    float confidence_threshold_3 = 0.0f;
    int min_width_3 = 0;
    int min_height_3 = 0;
    int min_area_3 = 0;
    int min_area = 0;
    DefectRefinementMethod refinement_method = DefectRefinementMethod::None;
    DefectPolarity defect_polarity = DefectPolarity::Auto;
    // Deprecated compatibility field. New code should use refinement_method
    // and defect_polarity.
    TraditionalMeasureMode traditional_measure_mode = TraditionalMeasureMode::None;
};

struct AbnormalFilterConfig {
    bool enable = true;
    float score_threshold_1 = 1.4f;
    float score_threshold_2 = 2.0f;
    float area_threshold_1 = 0.3f;
    float contrast_threshold = 0.0f;
    int min_width = 0;
    int min_height = 0;
    int min_area = 0;
};

using CategoryFilterMap = std::unordered_map<std::string, CategoryFilterConfig>;
using CategoryNameMap = std::unordered_map<std::string, std::string>;

inline CategoryFilterMap DefaultCategoryFilters() {
    return {
        {"Glue_overflow", {}},
        {"Decolorization", {}},
        {"Stain", {}},
        {"Stripes", {}},
        {"BrightStripes", {}},
        {"Bright_clusters", {}},
        {"Line_artifacts", {}},
        {"LineArtifacts", {}},
        {"Stripe_horizontal", {}},
        {"Stripe_vertical", {}},
    };
}

struct AaLocationFilterConfig {
    bool enable = false;
    float center_x_min = 0.0f;
    float center_x_max = 0.0f;
    float center_y_min = 0.0f;
    float center_y_max = 0.0f;
    float width_min = 0.0f;
    float width_max = 0.0f;
    float height_min = 0.0f;
    float height_max = 0.0f;
    float contrast_min = 0.0f;
    float contrast_max = 0.0f;
    int area_min = 0;
    int area_max = 0;
    std::vector<std::string> categories = {"Stain"};
};

struct AaFilterConfig {
    bool enable = false;
    float center_y_min = 665.0f;
    float center_y_max = 715.0f;
    float min_width_height_ratio = 3.0f;
    float max_width = 0.0f;
    std::vector<std::string> categories = {"Stain"};

    bool position_filter_enable = false;
    float position_x_min = 430.0f;
    float position_x_max = 480.0f;
    float position_y_min = 280.0f;
    float position_y_max = 340.0f;
    float position_width_min = 145.0f;
    float position_width_max = 200.0f;
    float position_height_min = 175.0f;
    float position_height_max = 245.0f;
    std::vector<std::string> position_categories = {"Stain"};

    // Two additional, independently enabled location rules. A detection is
    // removed only when all configured inclusive ranges match.
    AaLocationFilterConfig location_filter_1;
    AaLocationFilterConfig location_filter_2;

    bool black_spot_filter_enable = false;
    bool black_spot_debug_log_enable = false;
    float black_spot_width_min = 145.0f;
    float black_spot_width_max = 240.0f;
    float black_spot_height_min = 145.0f;
    float black_spot_height_max = 260.0f;
    int black_spot_mask_area_min = 3000;
    int black_spot_mask_area_max = 50000;
    float black_spot_min_center_darkness = 12.0f;
    float black_spot_min_monotonic_ratio = 0.71f;
    float black_spot_monotonic_tolerance = 2.0f;
    float black_spot_max_center_offset_ratio = 0.45f;
    std::vector<std::string> black_spot_categories = {"Stain"};
};

struct IqtFilterConfig {
    bool enable = false;
    float center_y_min = 665.0f;
    float center_y_max = 715.0f;
    float min_width_height_ratio = 3.0f;
    float max_width = 0.0f;
    std::vector<std::string> categories = {"Stain"};
};

struct YoloLargeBoxShrinkConfig {
    bool enable = true;
    float min_width = 200.0f;
    float min_height = 200.0f;
    float ratio = 0.05f;
};

enum class BoardZoneFallbackMode {
    FullImage,
    HalfImage,
    Invalid,
};

struct BoardZoneFilterConfig {
    bool enable = false;
    int board_width_px = 576;
    int board_height_px = 768;
    float efl_mm = 4.29f;
    float pixel_size_um = 2.8f;
    float board_rotation_to_image = 90.0f;

    float zonep_center_x_deg = 0.04f;
    float zonep_center_y_deg = 0.26f;
    float zonep_width_deg = 21.0f;
    float zonep_height_deg = 27.5f;
    float zonemono_center_x_deg = 0.0f;
    float zonemono_center_y_deg = 6.85f;
    float zonemono_width_deg = 20.8f;
    float zonemono_height_deg = 14.5f;

    int white_gray_threshold = 15;
    float min_zonep_width_ratio = 0.80f;
    float min_zonep_height_ratio = 0.80f;
    BoardZoneFallbackMode fallback_mono_mode = BoardZoneFallbackMode::FullImage;
    bool fixed_calibration_enable = false;
    int fixed_calibration_image_width = 0;
    int fixed_calibration_image_height = 0;
    // Input-image zoneP corners in TL, TR, BR, BL order.
    std::array<float, 8> fixed_zonep_corners = {};
    bool draw_zonemono = true;
};

struct InspectionConfigData {
    bool yolo_enabled = true;
    bool patchcore_enabled = true;
    std::string yolo_model_path;
    std::string patchcore_model_path;
    std::string faiss_index_path;
    std::string metadata_path;
    float yolo_score_threshold = 0.25f;
    float yolo_mask_threshold = 0.25f;
    float yolo_iou_threshold = 0.2f;
    bool yolo_nms_class_aware = false;
    YoloLargeBoxShrinkConfig yolo_large_box_shrink;
    BoardZoneFilterConfig board_zone_filter;
    int ort_intra_threads = 4;
    float patchcore_score_threshold = 1.4f;
    float patchcore_area_threshold = 1.4f;
    float patchcore_mask_area_threshold = 0.3f;
    float patchcore_yolo_iou_threshold = 0.0f;
    int contrast_mode = 1;
    bool draw_defect_box = true;
    bool expand_defect_box = false;
    bool draw_box_details = true;
    bool draw_filtered_defects = false;
    FilteredDefectSource draw_filtered_defect_source = FilteredDefectSource::All;
    std::vector<std::string> draw_filtered_defect_categories;
    FilteredDefectSizeFilterConfig filtered_defect_size_filter;
    bool draw_defect_mask = false;
    bool concat_original_image = false;
    int defect_mask_color_r = 255;
    int defect_mask_color_g = 0;
    int defect_mask_color_b = 0;
    float defect_mask_alpha = 0.35f;
    bool log_enabled = true;
    std::string log_level = "info";
    bool log_to_stderr = true;
    bool log_to_file = false;
    std::string log_file_path;
    AaFilterConfig aa_filter;
    IqtFilterConfig iqt_filter;
    AbnormalFilterConfig abnormal_filter;
    CategoryFilterMap category_filters = DefaultCategoryFilters();
    CategoryNameMap category_name_mapping;
};

bool LoadInspectionConfig(const std::string& config_path, InspectionConfigData& out, std::string& err);

}  // namespace InspectionConfig
