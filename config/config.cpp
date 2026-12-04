#include "config.h"

#include "ini_parser.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <vector>

namespace InspectionConfig {
namespace {

namespace fs = std::filesystem;

constexpr std::array<std::pair<const char*, const char*>, 10> kYoloCategorySections = {{
    {"Glue_overflow", "glue_overflow_config"},
    {"Decolorization", "decolorization_config"},
    {"Stain", "stain_config"},
    {"Stripes", "stripes_config"},
    {"BrightStripes", "brightstripes_config"},
    {"Bright_clusters", "bright_clusters_config"},
    {"Line_artifacts", "line_artifacts_config"},
    {"LineArtifacts", "lineartifacts_config"},
    {"Stripe_horizontal", "stripe_horizontal_config"},
    {"Stripe_vertical", "stripe_vertical_config"},
}};

std::string TrimCopy(const std::string& value) {
    const auto begin = std::find_if_not(value.begin(), value.end(),
                                        [](unsigned char ch) { return std::isspace(ch); });
    if (begin == value.end()) return {};
    const auto end = std::find_if_not(value.rbegin(), value.rend(),
                                      [](unsigned char ch) { return std::isspace(ch); }).base();
    return std::string(begin, end);
}

std::string ToLowerCopy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

DefectPolarity ParseDefectPolarity(const std::string& configured_value) {
    const std::string polarity = ToLowerCopy(TrimCopy(configured_value));
    if (polarity == "auto") return DefectPolarity::Auto;
    if (polarity == "dark") return DefectPolarity::Dark;
    if (polarity == "bright") return DefectPolarity::Bright;
    return DefectPolarity::Invalid;
}

std::string CanonicalYoloCategory(const std::string& category) {
    const std::string lowered = ToLowerCopy(TrimCopy(category));
    for (const auto& entry : kYoloCategorySections) {
        if (lowered == ToLowerCopy(entry.first)) return entry.first;
    }
    return {};
}

std::vector<std::string> ParseFilterCategories(const std::string& value) {
    std::vector<std::string> categories;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        const std::string trimmed = TrimCopy(item);
        if (!trimmed.empty()) categories.push_back(trimmed);
    }
    return categories;
}

AaLocationFilterConfig LoadAaLocationFilter(const IniData& ini,
                                            const std::string& prefix) {
    AaLocationFilterConfig filter;
    filter.enable = GetBoolOr(ini, "AA", prefix + "_enabled", filter.enable);
    filter.center_x_min = GetFloatOr(ini, "AA", prefix + "_center_x_min", filter.center_x_min);
    filter.center_x_max = GetFloatOr(ini, "AA", prefix + "_center_x_max", filter.center_x_max);
    filter.center_y_min = GetFloatOr(ini, "AA", prefix + "_center_y_min", filter.center_y_min);
    filter.center_y_max = GetFloatOr(ini, "AA", prefix + "_center_y_max", filter.center_y_max);
    filter.width_min = GetFloatOr(ini, "AA", prefix + "_width_min", filter.width_min);
    filter.width_max = GetFloatOr(ini, "AA", prefix + "_width_max", filter.width_max);
    filter.height_min = GetFloatOr(ini, "AA", prefix + "_height_min", filter.height_min);
    filter.height_max = GetFloatOr(ini, "AA", prefix + "_height_max", filter.height_max);
    filter.contrast_min = GetFloatOr(ini, "AA", prefix + "_contrast_min", filter.contrast_min);
    filter.contrast_max = GetFloatOr(ini, "AA", prefix + "_contrast_max", filter.contrast_max);
    filter.area_min = GetIntOr(ini, "AA", prefix + "_area_min", filter.area_min);
    filter.area_max = GetIntOr(ini, "AA", prefix + "_area_max", filter.area_max);

    std::string categories;
    if (TryGetString(ini, "AA", prefix + "_categories", categories)) {
        filter.categories = ParseFilterCategories(categories);
    }
    return filter;
}

AaFilterConfig LoadAaFilter(const IniData& ini) {
    AaFilterConfig filter;
    filter.enable = GetBoolOr(ini, "AA", "enabled", filter.enable);
    filter.center_y_min = GetFloatOr(ini, "AA", "center_y_min", filter.center_y_min);
    filter.center_y_max = GetFloatOr(ini, "AA", "center_y_max", filter.center_y_max);
    filter.min_width_height_ratio = GetFloatOr(
        ini, "AA", "min_width_height_ratio", filter.min_width_height_ratio);
    filter.max_width = GetFloatOr(ini, "AA", "max_width", filter.max_width);

    std::string categories;
    if (TryGetString(ini, "AA", "categories", categories)) {
        filter.categories = ParseFilterCategories(categories);
    }

    filter.position_filter_enable = GetBoolOr(
        ini, "AA", "position_filter_enabled", filter.position_filter_enable);
    filter.position_x_min = GetFloatOr(ini, "AA", "position_x_min", filter.position_x_min);
    filter.position_x_max = GetFloatOr(ini, "AA", "position_x_max", filter.position_x_max);
    filter.position_y_min = GetFloatOr(ini, "AA", "position_y_min", filter.position_y_min);
    filter.position_y_max = GetFloatOr(ini, "AA", "position_y_max", filter.position_y_max);
    filter.position_width_min = GetFloatOr(
        ini, "AA", "position_width_min", filter.position_width_min);
    filter.position_width_max = GetFloatOr(
        ini, "AA", "position_width_max", filter.position_width_max);
    filter.position_height_min = GetFloatOr(
        ini, "AA", "position_height_min", filter.position_height_min);
    filter.position_height_max = GetFloatOr(
        ini, "AA", "position_height_max", filter.position_height_max);

    std::string position_categories;
    if (TryGetString(ini, "AA", "position_categories", position_categories)) {
        filter.position_categories = ParseFilterCategories(position_categories);
    }

    filter.location_filter_1 = LoadAaLocationFilter(ini, "location_filter_1");
    filter.location_filter_2 = LoadAaLocationFilter(ini, "location_filter_2");

    filter.black_spot_filter_enable = GetBoolOr(
        ini, "AA", "black_spot_filter_enabled", filter.black_spot_filter_enable);
    filter.black_spot_debug_log_enable = GetBoolOr(
        ini, "AA", "black_spot_debug_log_enabled", filter.black_spot_debug_log_enable);
    filter.black_spot_width_min = GetFloatOr(
        ini, "AA", "black_spot_width_min", filter.black_spot_width_min);
    filter.black_spot_width_max = GetFloatOr(
        ini, "AA", "black_spot_width_max", filter.black_spot_width_max);
    filter.black_spot_height_min = GetFloatOr(
        ini, "AA", "black_spot_height_min", filter.black_spot_height_min);
    filter.black_spot_height_max = GetFloatOr(
        ini, "AA", "black_spot_height_max", filter.black_spot_height_max);
    filter.black_spot_mask_area_min = GetIntOr(
        ini, "AA", "black_spot_mask_area_min", filter.black_spot_mask_area_min);
    filter.black_spot_mask_area_max = GetIntOr(
        ini, "AA", "black_spot_mask_area_max", filter.black_spot_mask_area_max);
    filter.black_spot_min_center_darkness = GetFloatOr(
        ini, "AA", "black_spot_min_center_darkness", filter.black_spot_min_center_darkness);
    filter.black_spot_min_monotonic_ratio = GetFloatOr(
        ini, "AA", "black_spot_min_monotonic_ratio", filter.black_spot_min_monotonic_ratio);
    filter.black_spot_monotonic_tolerance = GetFloatOr(
        ini, "AA", "black_spot_monotonic_tolerance", filter.black_spot_monotonic_tolerance);
    filter.black_spot_max_center_offset_ratio = GetFloatOr(
        ini, "AA", "black_spot_max_center_offset_ratio", filter.black_spot_max_center_offset_ratio);
    std::string black_spot_categories;
    if (TryGetString(ini, "AA", "black_spot_categories", black_spot_categories)) {
        filter.black_spot_categories = ParseFilterCategories(black_spot_categories);
    }
    return filter;
}

IqtFilterConfig LoadIqtFilter(const IniData& ini) {
    IqtFilterConfig filter;
    filter.enable = GetBoolOr(ini, "IQT", "enabled", filter.enable);
    filter.center_y_min = GetFloatOr(ini, "IQT", "center_y_min", filter.center_y_min);
    filter.center_y_max = GetFloatOr(ini, "IQT", "center_y_max", filter.center_y_max);
    filter.min_width_height_ratio = GetFloatOr(
        ini, "IQT", "min_width_height_ratio", filter.min_width_height_ratio);
    filter.max_width = GetFloatOr(ini, "IQT", "max_width", filter.max_width);

    std::string categories;
    if (TryGetString(ini, "IQT", "categories", categories)) {
        filter.categories = ParseFilterCategories(categories);
    }
    return filter;
}

CategoryFilterConfig LoadCategoryFilter(const IniData& ini, const std::string& section) {
    CategoryFilterConfig filter;
    filter.enable = GetBoolOr(ini, section, "Enable", true);
    filter.confidence_threshold = GetFloatOr(ini, section, "confidence_threshold", 0.0f);
    filter.contrast_threshold = GetFloatOr(ini, section, "contrast_threshold", 0.0f);
    filter.min_width = GetIntOr(ini, section, "min_width", 0);
    filter.min_height = GetIntOr(ini, section, "min_height", 0);
    filter.min_area = GetIntOr(ini, section, "min_area", 0);
    filter.contrast_threshold_1 = GetFloatOr(ini, section, "contrast_threshold_1", 0.0f);
    filter.contrast_threshold_2 = GetFloatOr(ini, section, "contrast_threshold_2", 0.0f);
    filter.contrast_threshold_3 = GetFloatOr(ini, section, "contrast_threshold_3", 0.0f);
    filter.confidence_threshold_0 = GetFloatOr(
        ini, section, "confidence_threshold_0", 0.0f);
    filter.min_width_0 = GetIntOr(ini, section, "min_width_0", 0);
    filter.min_height_0 = GetIntOr(ini, section, "min_height_0", 0);
    filter.min_area_0 = GetIntOr(ini, section, "min_area_0", 0);
    filter.confidence_threshold_1 = GetFloatOr(
        ini, section, "confidence_threshold_1", 0.0f);
    filter.min_width_1 = GetIntOr(ini, section, "min_width_1", filter.min_width);
    filter.min_height_1 = GetIntOr(ini, section, "min_height_1", filter.min_height);
    filter.min_area_1 = GetIntOr(ini, section, "min_area_1", filter.min_area);
    filter.confidence_threshold_2 = GetFloatOr(
        ini, section, "confidence_threshold_2", 0.0f);
    filter.min_width_2 = GetIntOr(ini, section, "min_width_2", filter.min_width);
    filter.min_height_2 = GetIntOr(ini, section, "min_height_2", filter.min_height);
    filter.min_area_2 = GetIntOr(ini, section, "min_area_2", filter.min_area);
    filter.confidence_threshold_3 = GetFloatOr(
        ini, section, "confidence_threshold_3", 0.0f);
    filter.min_width_3 = GetIntOr(ini, section, "min_width_3", filter.min_width);
    filter.min_height_3 = GetIntOr(ini, section, "min_height_3", filter.min_height);
    filter.min_area_3 = GetIntOr(ini, section, "min_area_3", filter.min_area);
    const std::string direction = ToLowerCopy(TrimCopy(
        GetStringOr(ini, section, "contrast_direction", "less_equal")));
    if (direction == "less_equal" || direction == "less" || direction == "below") {
        filter.contrast_direction = ContrastFilterDirection::LessEqual;
    } else if (direction == "greater_equal" || direction == "greater" || direction == "above") {
        filter.contrast_direction = ContrastFilterDirection::GreaterEqual;
    } else {
        filter.contrast_direction = ContrastFilterDirection::Invalid;
    }
    // Parse legacy refinement settings first, then let the unified settings
    // override them. Legacy polarity is intentionally applied to both initial
    // contrast and refinement so the two stages cannot disagree.
    std::string configured_mode;
    if (TryGetString(ini, section, "traditional_measure_mode", configured_mode)) {
        const std::string mode = ToLowerCopy(TrimCopy(configured_mode));
        if (mode == "dark") {
            filter.traditional_measure_mode = TraditionalMeasureMode::Dark;
            filter.refinement_method = DefectRefinementMethod::GrayAdaptive;
            filter.defect_polarity = DefectPolarity::Dark;
        } else if (mode == "bright") {
            filter.traditional_measure_mode = TraditionalMeasureMode::Bright;
            filter.refinement_method = DefectRefinementMethod::GrayAdaptive;
            filter.defect_polarity = DefectPolarity::Bright;
        }
    } else if (GetBoolOr(ini, section, "use_traditional_measure", false)) {
        // Backward compatibility: the legacy boolean only supported dark defects.
        filter.traditional_measure_mode = TraditionalMeasureMode::Dark;
        filter.refinement_method = DefectRefinementMethod::GrayAdaptive;
        filter.defect_polarity = DefectPolarity::Dark;
    }

    std::string configured_refinement_method;
    if (TryGetString(ini, section, "refinement_method", configured_refinement_method)) {
        const std::string method = ToLowerCopy(TrimCopy(configured_refinement_method));
        if (method == "none") {
            filter.refinement_method = DefectRefinementMethod::None;
        } else if (method == "gray_adaptive") {
            filter.refinement_method = DefectRefinementMethod::GrayAdaptive;
        } else if (method == "mask_guided") {
            filter.refinement_method = DefectRefinementMethod::MaskGuided;
        } else if (method == "hybrid_cascade") {
            filter.refinement_method = DefectRefinementMethod::HybridCascade;
        } else {
            filter.refinement_method = DefectRefinementMethod::Invalid;
        }
    }

    std::string configured_refinement_polarity;
    if (TryGetString(ini, section, "refinement_polarity", configured_refinement_polarity)) {
        filter.defect_polarity = ParseDefectPolarity(configured_refinement_polarity);
    }

    std::string configured_defect_polarity;
    if (TryGetString(ini, section, "defect_polarity", configured_defect_polarity)) {
        // The unified setting is parsed last and therefore wins over every
        // legacy polarity source.
        filter.defect_polarity = ParseDefectPolarity(configured_defect_polarity);
    }
    return filter;
}

CategoryNameMap LoadCategoryNameMapping(const IniData& ini) {
    CategoryNameMap mapping;
    const auto section = ini.sections.find("category_mapping");
    if (section == ini.sections.end()) return mapping;

    for (const auto& [source_name, configured_name] : section->second) {
        const std::string output_name = TrimCopy(configured_name);
        if (!source_name.empty() && !output_name.empty()) {
            // INI keys are normalized to lower case by the parser. The mapper
            // performs the same normalization on detected category names.
            mapping[source_name] = output_name;
        }
    }
    return mapping;
}

AbnormalFilterConfig LoadAbnormalFilter(const IniData& ini) {
    const bool use_legacy_section = ini.sections.find("abormal_config") != ini.sections.end();
    const std::string section = use_legacy_section ? "Abormal_config" : "Abnormal_config";

    AbnormalFilterConfig filter;
    filter.enable = GetBoolOr(ini, section, "Enable", true);
    filter.score_threshold_1 = GetFloatOr(ini, section, "score_threshold_1", 1.4f);
    filter.score_threshold_2 = GetFloatOr(ini, section, "score_threshold_2", 2.0f);
    filter.area_threshold_1 = GetFloatOr(ini, section, "area_threshold_1", 0.3f);
    filter.contrast_threshold = GetFloatOr(ini, section, "contrast_threshold", 0.0f);
    filter.min_width = GetIntOr(ini, section, "min_width", 0);
    filter.min_height = GetIntOr(ini, section, "min_height", 0);
    filter.min_area = GetIntOr(ini, section, "min_area", 0);
    return filter;
}

bool IsSupportedLogLevel(const std::string& level) {
    return level == "error" || level == "warn" || level == "warning" || level == "info" || level == "debug";
}

bool ValidateNonNegative(float value, const char* name, std::string& err) {
    if (value < 0.0f) {
        err = std::string(name) + " must be >= 0";
        return false;
    }
    return true;
}

bool ValidateColorChannel(int value, const char* name, std::string& err) {
    if (value < 0 || value > 255) {
        err = std::string(name) + " must be in [0, 255]";
        return false;
    }
    return true;
}

bool ValidateConfig(const InspectionConfigData& out, std::string& err) {
    if (out.yolo_enabled && !fs::exists(out.yolo_model_path)) {
        err = "yolo_model_path does not exist: " + out.yolo_model_path;
        return false;
    }
    if (out.patchcore_enabled && !fs::exists(out.patchcore_model_path)) {
        err = "patchcore_model_path does not exist: " + out.patchcore_model_path;
        return false;
    }
    if (out.patchcore_enabled && !fs::exists(out.faiss_index_path)) {
        err = "faiss_index_path does not exist: " + out.faiss_index_path;
        return false;
    }
    if (out.patchcore_enabled && !fs::exists(out.metadata_path)) {
        err = "metadata_path does not exist: " + out.metadata_path;
        return false;
    }
    if (out.ort_intra_threads <= 0) {
        err = "ort.intra_threads must be > 0";
        return false;
    }
    if (out.yolo_iou_threshold < 0.0f || out.yolo_iou_threshold > 1.0f) {
        err = "yolo.iou_threshold must be in [0, 1]";
        return false;
    }
    if (out.yolo_mask_threshold < 0.0f || out.yolo_mask_threshold > 1.0f) {
        err = "yolo.mask_threshold must be in [0, 1]";
        return false;
    }
    if (!ValidateNonNegative(out.yolo_score_threshold, "yolo.score_threshold", err)) return false;
    if (out.yolo_large_box_shrink.min_width < 0.0f ||
        out.yolo_large_box_shrink.min_height < 0.0f) {
        err = "yolo large-box shrink width/height thresholds must be >= 0";
        return false;
    }
    if (out.yolo_large_box_shrink.ratio < 0.0f ||
        out.yolo_large_box_shrink.ratio >= 1.0f) {
        err = "yolo.large_box_shrink_ratio must be in [0, 1)";
        return false;
    }
    if (!ValidateNonNegative(out.patchcore_score_threshold, "patchcore.score_threshold", err)) return false;
    if (!ValidateNonNegative(out.patchcore_area_threshold, "patchcore.area_threshold", err)) return false;
    if (!ValidateNonNegative(out.patchcore_mask_area_threshold, "patchcore.mask_area_threshold", err)) return false;
    if (out.patchcore_yolo_iou_threshold < 0.0f || out.patchcore_yolo_iou_threshold > 1.0f) {
        err = "post.patchcore_yolo_iou_threshold must be in [0, 1]";
        return false;
    }
    if (out.contrast_mode < 0 || out.contrast_mode > 2) {
        err = "post.contrast_mode must be one of: 0, 1, 2";
        return false;
    }
    if (out.board_zone_filter.enable) {
        const auto& board = out.board_zone_filter;
        if (!std::isfinite(board.board_rotation_to_image)) {
            err = "board_zone_filter.board_rotation_to_image must be a finite angle in degrees";
            return false;
        }
        if (board.board_width_px <= 0 || board.board_height_px <= 0 ||
            !std::isfinite(board.efl_mm) || board.efl_mm <= 0.0f ||
            !std::isfinite(board.pixel_size_um) || board.pixel_size_um <= 0.0f) {
            err = "board_zone_filter board dimensions, efl_mm, and pixel_size_um must be > 0";
            return false;
        }
        if (board.white_gray_threshold < 0 || board.white_gray_threshold >= 255) {
            err = "board_zone_filter.white_gray_threshold must be in [0, 254]";
            return false;
        }
        const std::array<float, 8> zone_values = {
            board.zonep_center_x_deg, board.zonep_center_y_deg,
            board.zonep_width_deg, board.zonep_height_deg,
            board.zonemono_center_x_deg, board.zonemono_center_y_deg,
            board.zonemono_width_deg, board.zonemono_height_deg};
        if (!std::all_of(zone_values.begin(), zone_values.end(),
                         [](float value) { return std::isfinite(value); }) ||
            board.zonep_width_deg <= 0.0f || board.zonep_height_deg <= 0.0f ||
            board.zonemono_width_deg <= 0.0f || board.zonemono_height_deg <= 0.0f) {
            err = "board_zone_filter zone values must be finite and width/height values must be > 0";
            return false;
        }
        const auto valid_angle_interval = [](float center, float extent) {
            return std::abs(center - extent * 0.5f) < 89.0f &&
                   std::abs(center + extent * 0.5f) < 89.0f;
        };
        if (!valid_angle_interval(board.zonep_center_x_deg, board.zonep_width_deg) ||
            !valid_angle_interval(board.zonep_center_y_deg, board.zonep_height_deg) ||
            !valid_angle_interval(board.zonemono_center_x_deg, board.zonemono_width_deg) ||
            !valid_angle_interval(board.zonemono_center_y_deg, board.zonemono_height_deg)) {
            err = "board_zone_filter zone angle edges must be within (-89, 89) degrees";
            return false;
        }
        const auto valid_size_ratio = [](float ratio) {
            return std::isfinite(ratio) && ratio > 0.0f && ratio <= 1.0f;
        };
        if (!valid_size_ratio(board.min_zonep_width_ratio) ||
            !valid_size_ratio(board.min_zonep_height_ratio)) {
            err = "board_zone_filter minimum zoneP width and height ratios must be in (0, 1]";
            return false;
        }
        if (board.fallback_mono_mode == BoardZoneFallbackMode::Invalid) {
            err = "board_zone_filter.fallback_mono_mode must be full_image or half_image";
            return false;
        }
        if (board.fixed_calibration_enable) {
            if (board.fixed_calibration_image_width <= 0 ||
                board.fixed_calibration_image_height <= 0) {
                err = "board_zone_filter fixed calibration image size must be > 0";
                return false;
            }
            for (float coordinate : board.fixed_zonep_corners) {
                if (!std::isfinite(coordinate)) {
                    err = "board_zone_filter fixed zoneP corners must be finite";
                    return false;
                }
            }
            double twice_area = 0.0;
            for (size_t i = 0; i < 4; ++i) {
                const size_t next = (i + 1) % 4;
                twice_area +=
                    static_cast<double>(board.fixed_zonep_corners[i * 2]) *
                        board.fixed_zonep_corners[next * 2 + 1] -
                    static_cast<double>(board.fixed_zonep_corners[next * 2]) *
                        board.fixed_zonep_corners[i * 2 + 1];
            }
            if (std::abs(twice_area) <= 2.0) {
                err = "board_zone_filter fixed zoneP corners must form a non-zero-area quadrilateral";
                return false;
            }
        }
    }
    if (out.draw_filtered_defect_source == FilteredDefectSource::Invalid) {
        err = "post.draw_filtered_defect_source must be one of: all, yolo, patchcore";
        return false;
    }
    const auto& filtered_size = out.filtered_defect_size_filter;
    if (filtered_size.enable &&
        (!std::isfinite(filtered_size.max_width) || filtered_size.max_width <= 0.0f ||
         !std::isfinite(filtered_size.max_height) || filtered_size.max_height <= 0.0f)) {
        err = "post.draw_filtered_defect_max_width and draw_filtered_defect_max_height must be finite and > 0";
        return false;
    }
    if (!ValidateColorChannel(out.defect_mask_color_r, "post.defect_mask_color_r", err)) return false;
    if (!ValidateColorChannel(out.defect_mask_color_g, "post.defect_mask_color_g", err)) return false;
    if (!ValidateColorChannel(out.defect_mask_color_b, "post.defect_mask_color_b", err)) return false;
    if (out.defect_mask_alpha < 0.0f || out.defect_mask_alpha > 1.0f) {
        err = "post.defect_mask_alpha must be in [0, 1]";
        return false;
    }

    for (const auto& [category, filter] : out.category_filters) {
        const std::string prefix = category + ".";
        if (filter.refinement_method == DefectRefinementMethod::Invalid) {
            err = prefix +
                  "refinement_method must be none, gray_adaptive, mask_guided, or hybrid_cascade";
            return false;
        }
        if (filter.defect_polarity == DefectPolarity::Invalid) {
            err = prefix + "defect_polarity must be auto, dark, or bright";
            return false;
        }
        if (filter.contrast_direction == ContrastFilterDirection::Invalid) {
            err = prefix + "contrast_direction must be less_equal or greater_equal";
            return false;
        }
        if (!ValidateNonNegative(filter.contrast_threshold_1,
                                 (prefix + "contrast_threshold_1").c_str(), err) ||
            !ValidateNonNegative(filter.contrast_threshold_2,
                                 (prefix + "contrast_threshold_2").c_str(), err) ||
            !ValidateNonNegative(filter.contrast_threshold_3,
                                 (prefix + "contrast_threshold_3").c_str(), err) ||
            !ValidateNonNegative(filter.confidence_threshold_0,
                                 (prefix + "confidence_threshold_0").c_str(), err) ||
            !ValidateNonNegative(filter.confidence_threshold_1,
                                 (prefix + "confidence_threshold_1").c_str(), err) ||
            !ValidateNonNegative(filter.confidence_threshold_2,
                                 (prefix + "confidence_threshold_2").c_str(), err) ||
            !ValidateNonNegative(filter.confidence_threshold_3,
                                 (prefix + "confidence_threshold_3").c_str(), err)) {
            return false;
        }
        if (filter.contrast_threshold_1 > filter.contrast_threshold_2) {
            err = prefix + "contrast_threshold_2 must be >= contrast_threshold_1";
            return false;
        }
        if (filter.contrast_threshold_3 > 0.0f) {
            if (CanonicalYoloCategory(category) != "Stain") {
                err = prefix + "contrast_threshold_3 is supported only for Stain";
                return false;
            }
            if (filter.contrast_threshold_1 <= 0.0f || filter.contrast_threshold_2 <= 0.0f) {
                err = prefix + "contrast_threshold_1/2 must be > 0 when contrast_threshold_3 is enabled";
                return false;
            }
            if (filter.contrast_threshold_3 < filter.contrast_threshold_2) {
                err = prefix + "contrast_threshold_3 must be >= contrast_threshold_2";
                return false;
            }
        }
        if (filter.min_width_0 < 0 || filter.min_height_0 < 0 || filter.min_area_0 < 0 ||
            filter.min_width_1 < 0 || filter.min_height_1 < 0 || filter.min_area_1 < 0 ||
            filter.min_width_2 < 0 || filter.min_height_2 < 0 || filter.min_area_2 < 0 ||
            filter.min_width_3 < 0 || filter.min_height_3 < 0 || filter.min_area_3 < 0) {
            err = prefix + "group width/height/area thresholds must be >= 0";
            return false;
        }
    }

    if (out.aa_filter.enable) {
        if (out.aa_filter.center_y_max < out.aa_filter.center_y_min) {
            err = "AA.center_y_max must be >= AA.center_y_min";
            return false;
        }
        if (out.aa_filter.min_width_height_ratio < 0.0f) {
            err = "AA.min_width_height_ratio must be >= 0";
            return false;
        }
        if (out.aa_filter.max_width < 0.0f) {
            err = "AA.max_width must be >= 0";
            return false;
        }
        if (out.aa_filter.categories.empty()) {
            err = "AA.categories must contain at least one category when AA is enabled";
            return false;
        }
        for (const auto& category : out.aa_filter.categories) {
            if (CanonicalYoloCategory(category).empty()) {
                err = "AA.categories contains unsupported category: " + category;
                return false;
            }
        }
    }
    if (out.aa_filter.position_filter_enable) {
        if (out.aa_filter.position_x_max < out.aa_filter.position_x_min) {
            err = "AA.position_x_max must be >= AA.position_x_min";
            return false;
        }
        if (out.aa_filter.position_y_max < out.aa_filter.position_y_min) {
            err = "AA.position_y_max must be >= AA.position_y_min";
            return false;
        }
        if (out.aa_filter.position_width_max < out.aa_filter.position_width_min) {
            err = "AA.position_width_max must be >= AA.position_width_min";
            return false;
        }
        if (out.aa_filter.position_height_max < out.aa_filter.position_height_min) {
            err = "AA.position_height_max must be >= AA.position_height_min";
            return false;
        }
        if (out.aa_filter.position_categories.empty()) {
            err = "AA.position_categories must contain at least one category when the position filter is enabled";
            return false;
        }
        for (const auto& category : out.aa_filter.position_categories) {
            if (CanonicalYoloCategory(category).empty()) {
                err = "AA.position_categories contains unsupported category: " + category;
                return false;
            }
        }
    }
    const auto validate_aa_location_filter = [&](const AaLocationFilterConfig& filter,
                                                 const std::string& prefix) {
        if (!filter.enable) return true;
        if (filter.center_x_max < filter.center_x_min ||
            filter.center_y_max < filter.center_y_min ||
            filter.width_max < filter.width_min ||
            filter.height_max < filter.height_min ||
            filter.contrast_max < filter.contrast_min ||
            filter.area_min < 0 || filter.area_max < filter.area_min) {
            err = "AA." + prefix + " contains an invalid min/max range";
            return false;
        }
        if (filter.categories.empty()) {
            err = "AA." + prefix + "_categories must not be empty when enabled";
            return false;
        }
        for (const auto& category : filter.categories) {
            if (CanonicalYoloCategory(category).empty()) {
                err = "AA." + prefix + "_categories contains unsupported category: " + category;
                return false;
            }
        }
        return true;
    };
    if (!validate_aa_location_filter(out.aa_filter.location_filter_1, "location_filter_1") ||
        !validate_aa_location_filter(out.aa_filter.location_filter_2, "location_filter_2")) {
        return false;
    }
    if (out.aa_filter.black_spot_filter_enable) {
        const auto& filter = out.aa_filter;
        if (filter.black_spot_width_max < filter.black_spot_width_min) {
            err = "AA.black_spot_width_max must be >= AA.black_spot_width_min";
            return false;
        }
        if (filter.black_spot_height_max < filter.black_spot_height_min) {
            err = "AA.black_spot_height_max must be >= AA.black_spot_height_min";
            return false;
        }
        if (filter.black_spot_mask_area_min < 0 ||
            filter.black_spot_mask_area_max < filter.black_spot_mask_area_min) {
            err = "AA black-spot mask-area range is invalid";
            return false;
        }
        if (filter.black_spot_min_center_darkness < 0.0f ||
            filter.black_spot_monotonic_tolerance < 0.0f) {
            err = "AA black-spot darkness and tolerance values must be >= 0";
            return false;
        }
        if (filter.black_spot_min_monotonic_ratio < 0.0f ||
            filter.black_spot_min_monotonic_ratio > 1.0f ||
            filter.black_spot_max_center_offset_ratio < 0.0f ||
            filter.black_spot_max_center_offset_ratio > 1.0f) {
            err = "AA black-spot ratio values must be within [0, 1]";
            return false;
        }
        if (filter.black_spot_categories.empty()) {
            err = "AA.black_spot_categories must not be empty when the black-spot filter is enabled";
            return false;
        }
        for (const auto& category : filter.black_spot_categories) {
            if (CanonicalYoloCategory(category).empty()) {
                err = "AA.black_spot_categories contains unsupported category: " + category;
                return false;
            }
        }
    }

    if (out.iqt_filter.enable) {
        if (out.iqt_filter.center_y_max < out.iqt_filter.center_y_min) {
            err = "IQT.center_y_max must be >= IQT.center_y_min";
            return false;
        }
        if (out.iqt_filter.min_width_height_ratio < 0.0f) {
            err = "IQT.min_width_height_ratio must be >= 0";
            return false;
        }
        if (out.iqt_filter.max_width < 0.0f) {
            err = "IQT.max_width must be >= 0";
            return false;
        }
        if (out.iqt_filter.categories.empty()) {
            err = "IQT.categories must contain at least one category when IQT is enabled";
            return false;
        }
        for (const auto& category : out.iqt_filter.categories) {
            if (CanonicalYoloCategory(category).empty()) {
                err = "IQT.categories contains unsupported category: " + category;
                return false;
            }
        }
    }

    if (!IsSupportedLogLevel(out.log_level)) {
        err = "log.level must be one of: error, warn, info, debug";
        return false;
    }

    if (out.log_to_file) {
        if (out.log_file_path.empty()) {
            err = "log.file_path must be set when log_to_file=1";
            return false;
        }
        const fs::path parent = fs::path(out.log_file_path).parent_path();
        if (!parent.empty() && !fs::exists(parent)) {
            err = "log file parent directory does not exist: " + parent.string();
            return false;
        }
    }

    return true;
}

}  // namespace

bool LoadInspectionConfig(const std::string& config_path, InspectionConfigData& out, std::string& err) {
    IniData ini;
    if (!ParseIniFile(config_path, ini, err)) {
        return false;
    }

    out.yolo_enabled = GetBoolOr(ini, "yolo", "enabled", out.yolo_enabled);
    out.patchcore_enabled = GetBoolOr(ini, "patchcore", "enabled", out.patchcore_enabled);

    std::vector<std::string> missing_keys;
    if (!TryGetString(ini, "models", "yolo_model_path", out.yolo_model_path) && out.yolo_enabled) missing_keys.push_back("yolo_model_path");
    if (!TryGetString(ini, "models", "patchcore_model_path", out.patchcore_model_path) && out.patchcore_enabled) missing_keys.push_back("patchcore_model_path");
    if (!TryGetString(ini, "models", "faiss_index_path", out.faiss_index_path) && out.patchcore_enabled) missing_keys.push_back("faiss_index_path");
    if (!TryGetString(ini, "models", "metadata_path", out.metadata_path) && out.patchcore_enabled) missing_keys.push_back("metadata_path");

    if (!missing_keys.empty()) {
        std::ostringstream oss;
        oss << "ini missing required keys in [models]: ";
        for (size_t i = 0; i < missing_keys.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << missing_keys[i];
        }
        err = oss.str();
        return false;
    }

    if (!out.yolo_model_path.empty()) out.yolo_model_path = ResolvePathRelativeToIni(config_path, out.yolo_model_path);
    if (!out.patchcore_model_path.empty()) out.patchcore_model_path = ResolvePathRelativeToIni(config_path, out.patchcore_model_path);
    if (!out.faiss_index_path.empty()) out.faiss_index_path = ResolvePathRelativeToIni(config_path, out.faiss_index_path);
    if (!out.metadata_path.empty()) out.metadata_path = ResolvePathRelativeToIni(config_path, out.metadata_path);

    out.yolo_score_threshold = GetFloatOr(ini, "yolo", "score_threshold", out.yolo_score_threshold);
    out.yolo_mask_threshold = GetFloatOr(ini, "yolo", "mask_threshold", out.yolo_mask_threshold);
    out.yolo_iou_threshold = GetFloatOr(ini, "yolo", "iou_threshold", out.yolo_iou_threshold);
    out.yolo_nms_class_aware = GetBoolOr(ini, "yolo", "nms_class_aware", out.yolo_nms_class_aware);
    out.yolo_large_box_shrink.enable = GetBoolOr(
        ini, "yolo", "large_box_shrink_enabled", out.yolo_large_box_shrink.enable);
    out.yolo_large_box_shrink.min_width = GetFloatOr(
        ini, "yolo", "large_box_shrink_min_width", out.yolo_large_box_shrink.min_width);
    out.yolo_large_box_shrink.min_height = GetFloatOr(
        ini, "yolo", "large_box_shrink_min_height", out.yolo_large_box_shrink.min_height);
    out.yolo_large_box_shrink.ratio = GetFloatOr(
        ini, "yolo", "large_box_shrink_ratio", out.yolo_large_box_shrink.ratio);
    out.ort_intra_threads = GetIntOr(ini, "ort", "intra_threads", out.ort_intra_threads);

    out.patchcore_score_threshold = GetFloatOr(ini, "patchcore", "score_threshold", out.patchcore_score_threshold);
    out.patchcore_area_threshold = GetFloatOr(ini, "patchcore", "area_threshold", out.patchcore_area_threshold);
    out.patchcore_mask_area_threshold = GetFloatOr(ini, "patchcore", "mask_area_threshold", out.patchcore_mask_area_threshold);
    out.patchcore_yolo_iou_threshold = GetFloatOr(
        ini,
        "post",
        "patchcore_yolo_iou_threshold",
        out.patchcore_yolo_iou_threshold);
    out.contrast_mode = GetIntOr(ini, "post", "contrast_mode", out.contrast_mode);
    out.draw_defect_box = GetBoolOr(ini, "post", "draw_defect_box", out.draw_defect_box);
    out.expand_defect_box = GetBoolOr(ini, "post", "expand_defect_box", out.expand_defect_box);
    out.draw_box_details = GetBoolOr(ini, "post", "draw_box_details", out.draw_box_details);
    out.draw_filtered_defects = GetBoolOr(
        ini, "post", "draw_filtered_defects", out.draw_filtered_defects);
    const std::string filtered_source = ToLowerCopy(TrimCopy(GetStringOr(
        ini, "post", "draw_filtered_defect_source", "all")));
    if (filtered_source == "all" || filtered_source == "both") {
        out.draw_filtered_defect_source = FilteredDefectSource::All;
    } else if (filtered_source == "yolo") {
        out.draw_filtered_defect_source = FilteredDefectSource::Yolo;
    } else if (filtered_source == "patchcore") {
        out.draw_filtered_defect_source = FilteredDefectSource::PatchCore;
    } else {
        out.draw_filtered_defect_source = FilteredDefectSource::Invalid;
    }
    out.draw_filtered_defect_categories = ParseFilterCategories(
        GetStringOr(ini, "post", "draw_filtered_defect_categories", ""));
    auto& filtered_size = out.filtered_defect_size_filter;
    filtered_size.enable = GetBoolOr(
        ini, "post", "draw_filtered_defect_size_filter_enabled", filtered_size.enable);
    filtered_size.max_width = GetFloatOr(
        ini, "post", "draw_filtered_defect_max_width", filtered_size.max_width);
    filtered_size.max_height = GetFloatOr(
        ini, "post", "draw_filtered_defect_max_height", filtered_size.max_height);
    out.draw_defect_mask = GetBoolOr(ini, "post", "draw_defect_mask", out.draw_defect_mask);
    out.concat_original_image = GetBoolOr(ini, "post", "concat_original_image", out.concat_original_image);
    out.defect_mask_color_r = GetIntOr(ini, "post", "defect_mask_color_r", out.defect_mask_color_r);
    out.defect_mask_color_g = GetIntOr(ini, "post", "defect_mask_color_g", out.defect_mask_color_g);
    out.defect_mask_color_b = GetIntOr(ini, "post", "defect_mask_color_b", out.defect_mask_color_b);
    out.defect_mask_alpha = GetFloatOr(ini, "post", "defect_mask_alpha", out.defect_mask_alpha);

    auto& board = out.board_zone_filter;
    board.enable = GetBoolOr(ini, "board_zone_filter", "enabled", board.enable);
    board.board_width_px = GetIntOr(ini, "board_zone_filter", "board_width_px", board.board_width_px);
    board.board_height_px = GetIntOr(ini, "board_zone_filter", "board_height_px", board.board_height_px);
    board.efl_mm = GetFloatOr(ini, "board_zone_filter", "efl_mm", board.efl_mm);
    board.pixel_size_um = GetFloatOr(ini, "board_zone_filter", "pixel_size_um", board.pixel_size_um);
    board.board_rotation_to_image = GetFloatOr(
        ini, "board_zone_filter", "board_rotation_to_image", board.board_rotation_to_image);
    board.zonep_center_x_deg = GetFloatOr(ini, "board_zone_filter", "zonep_center_x_deg", board.zonep_center_x_deg);
    board.zonep_center_y_deg = GetFloatOr(ini, "board_zone_filter", "zonep_center_y_deg", board.zonep_center_y_deg);
    board.zonep_width_deg = GetFloatOr(ini, "board_zone_filter", "zonep_width_deg", board.zonep_width_deg);
    board.zonep_height_deg = GetFloatOr(ini, "board_zone_filter", "zonep_height_deg", board.zonep_height_deg);
    board.zonemono_center_x_deg = GetFloatOr(ini, "board_zone_filter", "zonemono_center_x_deg", board.zonemono_center_x_deg);
    board.zonemono_center_y_deg = GetFloatOr(ini, "board_zone_filter", "zonemono_center_y_deg", board.zonemono_center_y_deg);
    board.zonemono_width_deg = GetFloatOr(ini, "board_zone_filter", "zonemono_width_deg", board.zonemono_width_deg);
    board.zonemono_height_deg = GetFloatOr(ini, "board_zone_filter", "zonemono_height_deg", board.zonemono_height_deg);
    board.white_gray_threshold = GetIntOr(
        ini, "board_zone_filter", "white_gray_threshold", board.white_gray_threshold);
    board.min_zonep_width_ratio = GetFloatOr(
        ini, "board_zone_filter", "min_zonep_width_ratio", board.min_zonep_width_ratio);
    board.min_zonep_height_ratio = GetFloatOr(
        ini, "board_zone_filter", "min_zonep_height_ratio", board.min_zonep_height_ratio);
    const std::string fallback_mode = ToLowerCopy(TrimCopy(GetStringOr(
        ini, "board_zone_filter", "fallback_mono_mode", "full_image")));
    if (fallback_mode == "full_image") {
        board.fallback_mono_mode = BoardZoneFallbackMode::FullImage;
    } else if (fallback_mode == "half_image") {
        board.fallback_mono_mode = BoardZoneFallbackMode::HalfImage;
    } else {
        board.fallback_mono_mode = BoardZoneFallbackMode::Invalid;
    }
    board.fixed_calibration_enable = GetBoolOr(
        ini, "board_zone_filter", "fixed_calibration_enabled", board.fixed_calibration_enable);
    board.fixed_calibration_image_width = GetIntOr(
        ini, "board_zone_filter", "fixed_calibration_image_width", board.fixed_calibration_image_width);
    board.fixed_calibration_image_height = GetIntOr(
        ini, "board_zone_filter", "fixed_calibration_image_height", board.fixed_calibration_image_height);
    for (int i = 0; i < 4; ++i) {
        board.fixed_zonep_corners[static_cast<size_t>(i * 2)] = GetFloatOr(
            ini, "board_zone_filter", "fixed_zonep_corner_" + std::to_string(i) + "_x",
            board.fixed_zonep_corners[static_cast<size_t>(i * 2)]);
        board.fixed_zonep_corners[static_cast<size_t>(i * 2 + 1)] = GetFloatOr(
            ini, "board_zone_filter", "fixed_zonep_corner_" + std::to_string(i) + "_y",
            board.fixed_zonep_corners[static_cast<size_t>(i * 2 + 1)]);
    }
    board.draw_zonemono = GetBoolOr(ini, "board_zone_filter", "draw_zonemono", board.draw_zonemono);
    out.log_enabled = GetBoolOr(ini, "log", "enabled", out.log_enabled);
    out.log_level = GetStringOr(ini, "log", "level", out.log_level);
    out.log_to_stderr = GetBoolOr(ini, "log", "log_to_stderr", out.log_to_stderr);
    out.log_to_file = GetBoolOr(ini, "log", "log_to_file", out.log_to_file);
    out.log_file_path = GetStringOr(ini, "log", "file_path", out.log_file_path);
    if (!out.log_file_path.empty()) {
        out.log_file_path = ResolvePathRelativeToIni(config_path, out.log_file_path);
    }

    out.abnormal_filter = LoadAbnormalFilter(ini);
    out.category_filters.clear();
    for (const auto& entry : kYoloCategorySections) {
        out.category_filters.emplace(entry.first, LoadCategoryFilter(ini, entry.second));
    }
    out.category_name_mapping = LoadCategoryNameMapping(ini);
    out.aa_filter = LoadAaFilter(ini);
    out.iqt_filter = LoadIqtFilter(ini);

    if (!ValidateConfig(out, err)) {
        return false;
    }

    return true;
}

}  // namespace InspectionConfig
