#include "ground_segmentation_fusion_ros.hpp"

#include <cstdio>    // snprintf
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// ╔══════════════════════════════════════════════════════════════╗
// ║  Plugin Implementations (CSF / GEM / GPF)                  ║
// ╚══════════════════════════════════════════════════════════════╝

void CSFFusionPlugin::declareParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->declare_parameter("csf.invert_z",           p.invert_z);
    node->declare_parameter("csf.enable_csf",         p.enable_csf);
    node->declare_parameter("csf.enable_voxel",       p.enable_voxel);
    node->declare_parameter("csf.enable_passthrough", p.enable_passthrough);
    node->declare_parameter("csf.enable_outlier",     p.enable_outlier);
    node->declare_parameter("csf.enable_ransac1",     p.enable_ransac1);
    node->declare_parameter("csf.enable_ransac2",     p.enable_ransac2);
    node->declare_parameter("csf.cloth_resolution",    p.cloth_resolution);
    node->declare_parameter("csf.rigidness",           p.rigidness);
    node->declare_parameter("csf.time_step",           p.time_step);
    node->declare_parameter("csf.class_threshold",     p.class_threshold);
    node->declare_parameter("csf.low_band_min",        p.low_band_min);
    node->declare_parameter("csf.iterations",          p.iterations);
    node->declare_parameter("csf.normal_k_search",     p.normal_k_search);
    node->declare_parameter("csf.normal_z_threshold",  p.normal_z_threshold);
    node->declare_parameter("csf.voxel_leaf_x",        p.voxel_leaf_x);
    node->declare_parameter("csf.voxel_leaf_y",        p.voxel_leaf_y);
    node->declare_parameter("csf.voxel_leaf_z",        p.voxel_leaf_z);
    node->declare_parameter("csf.passthrough_min_z",   p.passthrough_min_z);
    node->declare_parameter("csf.passthrough_max_z",   p.passthrough_max_z);
    node->declare_parameter("csf.radius_search",       p.radius_search);
    node->declare_parameter("csf.min_neighbors",       p.min_neighbors);
    node->declare_parameter("csf.ransac_max_iterations",     p.ransac_max_iterations);
    node->declare_parameter("csf.ransac_distance_threshold", p.ransac_distance_threshold);
    node->declare_parameter("csf.ransac_eps_angle_deg",      p.ransac_eps_angle_deg);
    node->declare_parameter("csf.ransac_inlier_threshold",   p.ransac_inlier_threshold);
}

void CSFFusionPlugin::fetchParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->get_parameter("csf.invert_z",           p.invert_z);
    node->get_parameter("csf.enable_csf",         p.enable_csf);
    node->get_parameter("csf.enable_voxel",       p.enable_voxel);
    node->get_parameter("csf.enable_passthrough", p.enable_passthrough);
    node->get_parameter("csf.enable_outlier",     p.enable_outlier);
    node->get_parameter("csf.enable_ransac1",     p.enable_ransac1);
    node->get_parameter("csf.enable_ransac2",     p.enable_ransac2);
    node->get_parameter("csf.cloth_resolution",    p.cloth_resolution);
    node->get_parameter("csf.rigidness",           p.rigidness);
    node->get_parameter("csf.time_step",           p.time_step);
    node->get_parameter("csf.class_threshold",     p.class_threshold);
    node->get_parameter("csf.low_band_min",        p.low_band_min);
    node->get_parameter("csf.iterations",          p.iterations);
    node->get_parameter("csf.normal_k_search",     p.normal_k_search);
    node->get_parameter("csf.normal_z_threshold",  p.normal_z_threshold);
    node->get_parameter("csf.voxel_leaf_x",        p.voxel_leaf_x);
    node->get_parameter("csf.voxel_leaf_y",        p.voxel_leaf_y);
    node->get_parameter("csf.voxel_leaf_z",        p.voxel_leaf_z);
    node->get_parameter("csf.passthrough_min_z",   p.passthrough_min_z);
    node->get_parameter("csf.passthrough_max_z",   p.passthrough_max_z);
    node->get_parameter("csf.radius_search",       p.radius_search);
    node->get_parameter("csf.min_neighbors",       p.min_neighbors);
    node->get_parameter("csf.ransac_max_iterations",     p.ransac_max_iterations);
    node->get_parameter("csf.ransac_distance_threshold", p.ransac_distance_threshold);
    node->get_parameter("csf.ransac_eps_angle_deg",      p.ransac_eps_angle_deg);
    node->get_parameter("csf.ransac_inlier_threshold",   p.ransac_inlier_threshold);
}

void CSFFusionPlugin::process(const pcl::PointCloud<PointT>::Ptr& input,
                              FusionSegmentationOutput& output)
{
    SegmentationOutput csf_out, ransac1_out, ransac2_out, final_out;
    seg_.process(input, csf_out, ransac1_out, ransac2_out, final_out);
    *output.ground   = *final_out.ground;
    *output.obstacle = *final_out.obstacle;
    output.has_floor_plane = seg_.lastFloorPlane(output.floor_plane);
}

void GEMFusionPlugin::declareParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->declare_parameter("gem.invert_z",           p.invert_z);
    node->declare_parameter("gem.lidar_height",       p.lidar_height);
    node->declare_parameter("gem.cell_size",          p.cell_size);
    node->declare_parameter("gem.th_ground",          p.th_ground);
    node->declare_parameter("gem.low_band_min",       p.low_band_min);
    node->declare_parameter("gem.th_height_diff",     p.th_height_diff);
    node->declare_parameter("gem.min_cell_points",    p.min_cell_points);
    node->declare_parameter("gem.smooth_radius",      p.smooth_radius);
    node->declare_parameter("gem.normal_k_search",    p.normal_k_search);
    node->declare_parameter("gem.normal_z_threshold", p.normal_z_threshold);
    node->declare_parameter("gem.voxel_leaf_x",       p.voxel_leaf_x);
    node->declare_parameter("gem.voxel_leaf_y",       p.voxel_leaf_y);
    node->declare_parameter("gem.voxel_leaf_z",       p.voxel_leaf_z);
    node->declare_parameter("gem.passthrough_min_z",  p.passthrough_min_z);
    node->declare_parameter("gem.passthrough_max_z",  p.passthrough_max_z);
    node->declare_parameter("gem.radius_search",      p.radius_search);
    node->declare_parameter("gem.min_neighbors",      p.min_neighbors);
}

void GEMFusionPlugin::fetchParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->get_parameter("gem.invert_z",           p.invert_z);
    node->get_parameter("gem.lidar_height",       p.lidar_height);
    node->get_parameter("gem.cell_size",          p.cell_size);
    node->get_parameter("gem.th_ground",          p.th_ground);
    node->get_parameter("gem.low_band_min",       p.low_band_min);
    node->get_parameter("gem.th_height_diff",     p.th_height_diff);
    node->get_parameter("gem.min_cell_points",    p.min_cell_points);
    node->get_parameter("gem.smooth_radius",      p.smooth_radius);
    node->get_parameter("gem.normal_k_search",    p.normal_k_search);
    node->get_parameter("gem.normal_z_threshold", p.normal_z_threshold);
    node->get_parameter("gem.voxel_leaf_x",       p.voxel_leaf_x);
    node->get_parameter("gem.voxel_leaf_y",       p.voxel_leaf_y);
    node->get_parameter("gem.voxel_leaf_z",       p.voxel_leaf_z);
    node->get_parameter("gem.passthrough_min_z",  p.passthrough_min_z);
    node->get_parameter("gem.passthrough_max_z",  p.passthrough_max_z);
    node->get_parameter("gem.radius_search",      p.radius_search);
    node->get_parameter("gem.min_neighbors",      p.min_neighbors);
}

void GEMFusionPlugin::process(const pcl::PointCloud<PointT>::Ptr& input,
                              FusionSegmentationOutput& output)
{
    SegmentationOutput gem_out, final_out;
    seg_.process(input, gem_out, final_out);
    *output.ground   = *final_out.ground;
    *output.obstacle = *final_out.obstacle;
}

void GPFFusionPlugin::declareParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->declare_parameter("gpf.invert_z",           p.invert_z);
    node->declare_parameter("gpf.ground_z_hint",      p.ground_z_hint);
    node->declare_parameter("gpf.num_iter",           p.num_iter);
    node->declare_parameter("gpf.num_lpr",            p.num_lpr);
    node->declare_parameter("gpf.th_seeds",           p.th_seeds);
    node->declare_parameter("gpf.th_dist",            p.th_dist);
    node->declare_parameter("gpf.low_band_min",       p.low_band_min);
    node->declare_parameter("gpf.normal_k_search",    p.normal_k_search);
    node->declare_parameter("gpf.normal_z_threshold", p.normal_z_threshold);
    node->declare_parameter("gpf.voxel_leaf_x",       p.voxel_leaf_x);
    node->declare_parameter("gpf.voxel_leaf_y",       p.voxel_leaf_y);
    node->declare_parameter("gpf.voxel_leaf_z",       p.voxel_leaf_z);
    node->declare_parameter("gpf.passthrough_min_z",  p.passthrough_min_z);
    node->declare_parameter("gpf.passthrough_max_z",  p.passthrough_max_z);
    node->declare_parameter("gpf.radius_search",      p.radius_search);
    node->declare_parameter("gpf.min_neighbors",      p.min_neighbors);
}

void GPFFusionPlugin::fetchParameters(rclcpp::Node* node)
{
    auto& p = seg_.params;
    node->get_parameter("gpf.invert_z",           p.invert_z);
    node->get_parameter("gpf.ground_z_hint",      p.ground_z_hint);
    node->get_parameter("gpf.num_iter",           p.num_iter);
    node->get_parameter("gpf.num_lpr",            p.num_lpr);
    node->get_parameter("gpf.th_seeds",           p.th_seeds);
    node->get_parameter("gpf.th_dist",            p.th_dist);
    node->get_parameter("gpf.low_band_min",       p.low_band_min);
    node->get_parameter("gpf.normal_k_search",    p.normal_k_search);
    node->get_parameter("gpf.normal_z_threshold", p.normal_z_threshold);
    node->get_parameter("gpf.voxel_leaf_x",       p.voxel_leaf_x);
    node->get_parameter("gpf.voxel_leaf_y",       p.voxel_leaf_y);
    node->get_parameter("gpf.voxel_leaf_z",       p.voxel_leaf_z);
    node->get_parameter("gpf.passthrough_min_z",  p.passthrough_min_z);
    node->get_parameter("gpf.passthrough_max_z",  p.passthrough_max_z);
    node->get_parameter("gpf.radius_search",      p.radius_search);
    node->get_parameter("gpf.min_neighbors",      p.min_neighbors);
}

void GPFFusionPlugin::process(const pcl::PointCloud<PointT>::Ptr& input,
                              FusionSegmentationOutput& output)
{
    SegmentationOutput gpf_out, final_out;
    seg_.process(input, gpf_out, final_out);
    *output.ground   = *final_out.ground;
    *output.obstacle = *final_out.obstacle;
    output.has_floor_plane = seg_.lastPlane(output.floor_plane);
}


// ╔══════════════════════════════════════════════════════════════╗
// ║  GroundSegmentationFusionNode + Obstacle Detection          ║
// ║  نسخهٔ قابل‌پیکربندی: ۱ تا ۳ سنسور                          ║
// ╚══════════════════════════════════════════════════════════════╝

GroundSegmentationFusionNode::GroundSegmentationFusionNode()
    : Node("ground_segmentation_fusion_node")
{
    tf_buffer_   = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // ── سنسورها — نام topicها باید با driverهای واقعی هم‌خوانی داشته باشد.
    //    frame_id هر ابر از هدر پیام خوانده می‌شود و با TF لانچ‌فایل
    //    (airy1_link / airy2_link / camera_depth_optical_frame) به base_link
    //    تبدیل می‌شود؛ پس نام‌گذاری frame در درایورها باید مطابق لانچ باشد.
    declare_parameter("algorithm",       std::string("csf"));
    declare_parameter("lidar1_topic",    std::string("/airy1/points"));
    declare_parameter("lidar2_topic",    std::string("/airy2/points"));
    declare_parameter("depth_topic",     std::string("/camera/camera/depth/color/points"));
    declare_parameter("target_frame",    std::string("base_link"));

    // ── فعال/غیرفعال کردن هر سنسور — برای اعتبارسنجی تک‌سنسوره ──────────
    //    مثلاً فقط یک RoboSense:  enable_lidar1:=true enable_lidar2:=false enable_depth:=false
    declare_parameter("enable_lidar1",   true);
    declare_parameter("enable_lidar2",   true);
    declare_parameter("enable_depth",    true);

    // ── کنترل هم‌زمانی سنسورها ────────────────────────────────────────────
    //    اختلاف stamp پیام‌های سنسورهای فعال در هر فریم با این آستانه سنجیده
    //    می‌شود؛ فریم‌های غیرهم‌زمان رد و شمرده می‌شوند. ≤0 یعنی کنترل خاموش
    //    (رفتار قبلی: ترکیب «آخرین پیام» هر سنسور بدون هیچ بررسی).
    declare_parameter("max_sync_diff",   0.0);     // [s]

    declare_parameter("lidar_voxel_leaf", 0.05);
    declare_parameter("depth_voxel_leaf", 0.05);
    declare_parameter("depth_max_range",  3.0);   // [m] برد مؤثر دوربین عمق (0 = بدون محدودیت)
    declare_parameter("max_range",            12.0);   // [m] ROI crop
    declare_parameter("z_min_crop",           -1000.0); // [m] حذف نقاط پایین‌تر از این (−1000 = off)
    declare_parameter("min_process_interval", 0.10);   // [s] throttle (10 Hz)

    // ── obstacle-cloud-level fusion ─────────────────────────────────────────
    // true : هر سنسور جداگانه ground/obstacle segmentation می‌شود و فقط
    //        obstacle cloudهای خروجی قبل از clustering ادغام می‌شوند.
    // false: رفتار قبلی — الحاق raw cloudها و segmentation یک‌بار روی ابر ادغامی.
    // توجه: Camera→LiDAR confirmation فقط در حالت segment_per_sensor=true اعمال می‌شود.
    declare_parameter("fusion.segment_per_sensor", true);
    declare_parameter("fusion.floor_plane_max_tilt_deg", 30.0);
    declare_parameter("fusion.floor_plane_max_offset",    1.0);  // [m]

    // تأیید obstacle دوربین با obstacle لیدار: مانع LiDAR-only معتبر می‌ماند،
    // اما خوشه‌های Camera-only فقط در صورت تطابق مکانی با شواهد لیدار قبول می‌شوند.
    declare_parameter("fusion.confirm_depth_with_lidar", true);
    declare_parameter("fusion.depth_cluster_tolerance",        0.25); // [m]
    declare_parameter("fusion.depth_min_cluster_points",       3);
    declare_parameter("fusion.depth_confirm_radius_xy",        0.35); // [m]
    declare_parameter("fusion.depth_confirm_max_dz",           0.30); // [m]
    declare_parameter("fusion.depth_confirm_min_lidar_points", 2);

    declare_parameter("fusion.use_passthrough", true);   // PassThrough روی ابر فیوژن
    declare_parameter("fusion.passthrough_field", std::string("z"));
    declare_parameter("fusion.passthrough_min", -0.5);
    declare_parameter("fusion.passthrough_max",  1.5);
    declare_parameter("fusion.use_passthrough2", true);
    declare_parameter("fusion.passthrough2_field", std::string("x"));
    declare_parameter("fusion.passthrough2_min", -5.0);
    declare_parameter("fusion.passthrough2_max", -1.0);
    declare_parameter("fusion.use_passthrough3", true);
    declare_parameter("fusion.passthrough3_field", std::string("y"));
    declare_parameter("fusion.passthrough3_min", -1.0);
    declare_parameter("fusion.passthrough3_max",  1.5);

    get_parameter("algorithm",       algorithm_name_);
    get_parameter("lidar1_topic",    lidar1_topic_);
    get_parameter("lidar2_topic",    lidar2_topic_);
    get_parameter("depth_topic",     depth_topic_);
    get_parameter("target_frame",    target_frame_);
    get_parameter("enable_lidar1",   enable_lidar1_);
    get_parameter("enable_lidar2",   enable_lidar2_);
    get_parameter("enable_depth",    enable_depth_);
    get_parameter("max_sync_diff",   max_sync_diff_);
    get_parameter("lidar_voxel_leaf", lidar_voxel_leaf_);
    get_parameter("depth_voxel_leaf", depth_voxel_leaf_);
    get_parameter("depth_max_range",  depth_max_range_);
    get_parameter("max_range",            max_range_);
    get_parameter("z_min_crop",           z_min_crop_);
    get_parameter("min_process_interval", min_process_interval_);
    get_parameter("fusion.segment_per_sensor", segment_per_sensor_);
    get_parameter("fusion.floor_plane_max_tilt_deg", floor_plane_max_tilt_deg_);
    get_parameter("fusion.floor_plane_max_offset",   floor_plane_max_offset_);
    get_parameter("fusion.confirm_depth_with_lidar", confirm_depth_with_lidar_);
    get_parameter("fusion.depth_cluster_tolerance",        depth_cluster_tolerance_);
    get_parameter("fusion.depth_min_cluster_points",       depth_min_cluster_points_);
    get_parameter("fusion.depth_confirm_radius_xy",        depth_confirm_radius_xy_);
    get_parameter("fusion.depth_confirm_max_dz",           depth_confirm_max_dz_);
    get_parameter("fusion.depth_confirm_min_lidar_points", depth_confirm_min_lidar_points_);

    // مقادیر نامعتبر پارامترها را به بازهٔ امن برگردان
    if (depth_cluster_tolerance_ <= 0.0) depth_cluster_tolerance_ = 0.25;
    if (depth_confirm_radius_xy_  <= 0.0) depth_confirm_radius_xy_  = 0.35;
    if (depth_confirm_max_dz_     <= 0.0) depth_confirm_max_dz_     = 0.30;
    depth_min_cluster_points_       = std::max(1, depth_min_cluster_points_);
    depth_confirm_min_lidar_points_ = std::max(1, depth_confirm_min_lidar_points_);

    get_parameter("fusion.use_passthrough", use_passthrough_);
    get_parameter("fusion.passthrough_field", passthrough_field_);
    get_parameter("fusion.passthrough_min", passthrough_min_);
    get_parameter("fusion.passthrough_max", passthrough_max_);
    get_parameter("fusion.use_passthrough2", use_passthrough2_);
    get_parameter("fusion.passthrough2_field", passthrough2_field_);
    get_parameter("fusion.passthrough2_min", passthrough2_min_);
    get_parameter("fusion.passthrough2_max", passthrough2_max_);
    get_parameter("fusion.use_passthrough3", use_passthrough3_);
    get_parameter("fusion.passthrough3_field", passthrough3_field_);
    get_parameter("fusion.passthrough3_min", passthrough3_min_);
    get_parameter("fusion.passthrough3_max", passthrough3_max_);

    // حداقل یک سنسور باید فعال باشد — وگرنه نود هرگز چیزی پردازش نمی‌کند
    if (!enable_lidar1_ && !enable_lidar2_ && !enable_depth_) {
        RCLCPP_ERROR(get_logger(),
            "All sensors disabled — falling back to lidar1 only.");
        enable_lidar1_ = true;
    }

    algorithm_ = createPlugin(algorithm_name_);
    if (!algorithm_) {
        RCLCPP_ERROR(get_logger(),
            "Algorithm '%s' invalid, falling back to csf.",
            algorithm_name_.c_str());
        algorithm_ = std::make_unique<CSFFusionPlugin>();
        algorithm_name_ = "csf";
    }
    algorithm_->declareParameters(this);
    algorithm_->fetchParameters(this);

    // ── پارامترهای Obstacle Detection ────────────────────────────────────
    declareObstacleParameters();
    fetchObstacleParameters();

    // ── Publishers ───────────────────────────────────────────────────────
    fused_pub_         = create_publisher<sensor_msgs::msg::PointCloud2>("/fused_cloud",        10);
    ground_pub_        = create_publisher<sensor_msgs::msg::PointCloud2>("/ground_cloud",       10);
    obstacle_pub_      = create_publisher<sensor_msgs::msg::PointCloud2>("/obstacle_cloud",     10);
    algo_ground_pub_   = create_publisher<sensor_msgs::msg::PointCloud2>("/algo/ground",        10);
    algo_obstacle_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/algo/obstacle",      10);

    obstacle_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/obstacle_markers", 10);
    obstacle_poses_pub_   = create_publisher<geometry_msgs::msg::PoseArray>("/obstacle_poses", 10);
    board_poses_pub_      = create_publisher<geometry_msgs::msg::PoseArray>("/board_poses", 10);
    box_poses_pub_        = create_publisher<geometry_msgs::msg::PoseArray>("/box_poses", 10);
    seg_runtime_pub_      = create_publisher<std_msgs::msg::Float64>("/seg_runtime_ms", 100);
    pipeline_runtime_pub_ = create_publisher<std_msgs::msg::Float64>("/pipeline_runtime_ms", 100);

    // ── خروجی ارزیابی: نقاط obstacle قبل از کلاسترینگ (A3) ────────────────
    // همیشه publish می‌شود — حتی وقتی خالی است — تا نود ارزیابی sync را از دست ندهد.
    raw_precluster_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/obstacle_raw_precluster", 10);

    // ── Publishers دیباگ (با obs.debug_mode:=true استفاده می‌شوند) ───────
    debug_polar_pub_    = create_publisher<sensor_msgs::msg::PointCloud2>("/debug/obstacle_after_polar", 10);
    debug_rejected_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/debug/rejected_clusters",   10);

    // ── Subscribers — فقط برای سنسورهای فعال ────────────────────────────
    if (enable_lidar1_)
        lidar1_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar1_topic_, rclcpp::QoS(10).reliable(),
            std::bind(&GroundSegmentationFusionNode::lidar1Callback, this, std::placeholders::_1));

    if (enable_lidar2_)
        lidar2_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar2_topic_, rclcpp::QoS(10).reliable(),
            std::bind(&GroundSegmentationFusionNode::lidar2Callback, this, std::placeholders::_1));

    if (enable_depth_)
        depth_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            depth_topic_, rclcpp::QoS(10).reliable(),
            std::bind(&GroundSegmentationFusionNode::depthCallback, this, std::placeholders::_1));

    auto& op = obstacle_detector_.params;
    RCLCPP_INFO(get_logger(), "================================================");
    RCLCPP_INFO(get_logger(), "  Ground Segmentation + Obstacle Detection");
    RCLCPP_INFO(get_logger(), "  Algorithm     : %s", algorithm_name_.c_str());
    RCLCPP_INFO(get_logger(), "  Sensors       :%s%s%s",
        enable_lidar1_ ? " LIDAR1" : "",
        enable_lidar2_ ? " LIDAR2" : "",
        enable_depth_  ? " DEPTH"  : "");
    if (enable_lidar1_)
        RCLCPP_INFO(get_logger(), "  LiDAR 1 topic : %s", lidar1_topic_.c_str());
    if (enable_lidar2_)
        RCLCPP_INFO(get_logger(), "  LiDAR 2 topic : %s", lidar2_topic_.c_str());
    if (enable_depth_)
        RCLCPP_INFO(get_logger(), "  Depth topic   : %s", depth_topic_.c_str());
    if (enable_depth_ && depth_max_range_ > 0.0)
        RCLCPP_INFO(get_logger(), "  Depth max rng : %.2f m (range gate for depth cloud)", depth_max_range_);
    RCLCPP_INFO(get_logger(), "  Max sync diff : %.0f ms%s",
        max_sync_diff_ * 1e3, max_sync_diff_ > 0.0 ? "" : " [OFF]");
    RCLCPP_INFO(get_logger(), "  Target frame  : %s", target_frame_.c_str());
    RCLCPP_INFO(get_logger(), "  Max range     : %.1f m (ROI crop)", max_range_);
    RCLCPP_INFO(get_logger(), "  Z min crop    : %.2f m (sub-floor removal%s)",
        z_min_crop_, z_min_crop_ > -999.0 ? "" : " [OFF]");
    RCLCPP_INFO(get_logger(), "  Min interval  : %.2f s (throttle)", min_process_interval_);
    RCLCPP_INFO(get_logger(), "  Fusion mode   : %s",
        segment_per_sensor_ ? "per-sensor segmentation + obstacle-cloud fusion"
                            : "raw-cloud fusion before segmentation");
    if (segment_per_sensor_) {
        RCLCPP_INFO(get_logger(),
            "  Floor plane   : largest valid per-sensor ground (tilt<=%.1f deg, |offset|<=%.2f m)",
            floor_plane_max_tilt_deg_, floor_plane_max_offset_);
        RCLCPP_INFO(get_logger(),
            "  Depth confirm : %s (cluster_eps=%.2f m, min_cluster=%d, LiDAR gate XY<=%.2f m, |dz|<=%.2f m, min_LiDAR=%d)",
            confirm_depth_with_lidar_ ? "ON" : "OFF",
            depth_cluster_tolerance_, depth_min_cluster_points_,
            depth_confirm_radius_xy_, depth_confirm_max_dz_,
            depth_confirm_min_lidar_points_);
    }
    RCLCPP_INFO(get_logger(), "  [PassThrough 1] %s (%s in [%.2f, %.2f])",
        use_passthrough_ ? "ON" : "OFF",
        passthrough_field_.c_str(), passthrough_min_, passthrough_max_);
    RCLCPP_INFO(get_logger(), "  [PassThrough 2] %s (%s in [%.2f, %.2f])",
        use_passthrough2_ ? "ON" : "OFF",
        passthrough2_field_.c_str(), passthrough2_min_, passthrough2_max_);
    RCLCPP_INFO(get_logger(), "  [PassThrough 3] %s (%s in [%.2f, %.2f])",
        use_passthrough3_ ? "ON" : "OFF",
        passthrough3_field_.c_str(), passthrough3_min_, passthrough3_max_);
    RCLCPP_INFO(get_logger(), "  [PolarFilter] %s (r_bin=%.2f m, theta_bin=%.1f deg, min_pts=%d)",
        op.use_polar_filter ? "ON" : "OFF",
        op.polar_radial_bin, op.polar_angular_bin, op.polar_min_points);
    RCLCPP_INFO(get_logger(), "  [Clustering]  %s (eps=%.2f+%.3f*r, max=%.2f)",
        op.adaptive_clustering ? "ADAPTIVE" : "FIXED",
        op.cluster_eps_near, op.cluster_eps_slope, op.cluster_eps_max);
    RCLCPP_INFO(get_logger(), "  [Size]        min=%d pts, far_min=%d @ >%.1f m",
        op.min_cluster_size, op.far_min_cluster_size, op.far_range);
    RCLCPP_INFO(get_logger(), "  [Dims]        h=[%.2f, %.2f] m, max_w=%.2f m, max_vol=%.1f m3%s%s",
        op.min_obstacle_height, op.max_obstacle_height,
        op.max_obstacle_width, op.max_obstacle_volume,
        op.min_obstacle_height_far > 0.0 ? " (min_h adaptive→far)" : "",
        op.use_floor_height_gate ? " (floor-relative)" : "");
    RCLCPP_INFO(get_logger(), "  [Tracking]    %s (gate=%.2f m, max_age=%d, min_hits=%d)",
        op.enable_tracking ? "ON" : "OFF", op.tracking_gate, op.track_max_age,
        op.min_track_hits);
    RCLCPP_INFO(get_logger(), "  [Shapes]      %s (board: thr<=%.2f m, P>=%.2f | box: %.2f-%.2f m)%s%s",
        op.enable_shape_classification ? "ON" : "OFF",
        op.board_thickness_max, op.board_planarity_min,
        op.box_min_dim, op.box_max_dim,
        op.keep_boards_only ? " | BOARDS-ONLY" : "",
        op.keep_boxes_only  ? " | BOXES-ONLY"  : "");
    RCLCPP_INFO(get_logger(), "  [Debug]       %s (per-cluster reject log + /debug/* topics)",
        obs_debug_mode_ ? "ON" : "OFF");
    RCLCPP_INFO(get_logger(), "================================================");
}

std::unique_ptr<FusionAlgorithmPlugin> GroundSegmentationFusionNode::createPlugin(const std::string& name)
{
    if (name == "csf") return std::make_unique<CSFFusionPlugin>();
    if (name == "gem") return std::make_unique<GEMFusionPlugin>();
    if (name == "gpf") return std::make_unique<GPFFusionPlugin>();
    return nullptr;
}

void GroundSegmentationFusionNode::declareObstacleParameters()
{
    auto& p = obstacle_detector_.params;
    declare_parameter("obs.use_polar_filter",   p.use_polar_filter);
    declare_parameter("obs.polar_radial_bin",   p.polar_radial_bin);
    declare_parameter("obs.polar_angular_bin",  p.polar_angular_bin);
    declare_parameter("obs.polar_min_points",   p.polar_min_points);
    declare_parameter("obs.polar_far_range",      p.polar_far_range);
    declare_parameter("obs.polar_min_points_far", p.polar_min_points_far);
    declare_parameter("obs.adaptive_clustering",p.adaptive_clustering);
    declare_parameter("obs.cluster_eps_near",   p.cluster_eps_near);
    declare_parameter("obs.cluster_eps_slope",  p.cluster_eps_slope);
    declare_parameter("obs.cluster_eps_max",    p.cluster_eps_max);
    declare_parameter("obs.cluster_eps_fixed",  p.cluster_eps_fixed);
    declare_parameter("obs.min_cluster_size",     p.min_cluster_size);
    declare_parameter("obs.far_min_cluster_size", p.far_min_cluster_size);
    declare_parameter("obs.far_range",            p.far_range);
    declare_parameter("obs.max_cluster_size",     p.max_cluster_size);
    declare_parameter("obs.min_obstacle_height",  p.min_obstacle_height);
    declare_parameter("obs.min_obstacle_height_far", p.min_obstacle_height_far);
    declare_parameter("obs.height_far_range",     p.height_far_range);
    declare_parameter("obs.use_floor_height_gate", p.use_floor_height_gate);
    declare_parameter("obs.floor_z",               p.floor_z);
    declare_parameter("obs.min_track_hits",       p.min_track_hits);
    declare_parameter("obs.max_obstacle_height",  p.max_obstacle_height);
    declare_parameter("obs.max_obstacle_width",   p.max_obstacle_width);
    declare_parameter("obs.max_obstacle_volume",  p.max_obstacle_volume);
    declare_parameter("obs.wall_aspect_ratio",    p.wall_aspect_ratio);
    declare_parameter("obs.wall_min_width",       p.wall_min_width);
    declare_parameter("obs.enable_tracking",      p.enable_tracking);
    declare_parameter("obs.tracking_gate",        p.tracking_gate);
    declare_parameter("obs.track_max_age",        p.track_max_age);
    declare_parameter("obs.min_range",            p.min_range);
    declare_parameter("obs.enable_shape_classification", p.enable_shape_classification);
    declare_parameter("obs.board_thickness_max",  p.board_thickness_max);
    declare_parameter("obs.board_planarity_min",  p.board_planarity_min);
    declare_parameter("obs.board_min_area",       p.board_min_area);
    declare_parameter("obs.box_min_dim",          p.box_min_dim);
    declare_parameter("obs.box_max_dim",          p.box_max_dim);
    declare_parameter("obs.keep_boards_only",     p.keep_boards_only);
    declare_parameter("obs.keep_boxes_only",      p.keep_boxes_only);
    declare_parameter("obs.debug_mode",           obs_debug_mode_);
}

void GroundSegmentationFusionNode::fetchObstacleParameters()
{
    auto& p = obstacle_detector_.params;
    get_parameter("obs.use_polar_filter",   p.use_polar_filter);
    get_parameter("obs.polar_radial_bin",   p.polar_radial_bin);
    get_parameter("obs.polar_angular_bin",  p.polar_angular_bin);
    get_parameter("obs.polar_min_points",   p.polar_min_points);
    get_parameter("obs.polar_far_range",      p.polar_far_range);
    get_parameter("obs.polar_min_points_far", p.polar_min_points_far);
    get_parameter("obs.adaptive_clustering",p.adaptive_clustering);
    get_parameter("obs.cluster_eps_near",   p.cluster_eps_near);
    get_parameter("obs.cluster_eps_slope",  p.cluster_eps_slope);
    get_parameter("obs.cluster_eps_max",    p.cluster_eps_max);
    get_parameter("obs.cluster_eps_fixed",  p.cluster_eps_fixed);
    get_parameter("obs.min_cluster_size",     p.min_cluster_size);
    get_parameter("obs.far_min_cluster_size", p.far_min_cluster_size);
    get_parameter("obs.far_range",            p.far_range);
    get_parameter("obs.max_cluster_size",     p.max_cluster_size);
    get_parameter("obs.min_obstacle_height",  p.min_obstacle_height);
    get_parameter("obs.min_obstacle_height_far", p.min_obstacle_height_far);
    get_parameter("obs.height_far_range",     p.height_far_range);
    get_parameter("obs.use_floor_height_gate", p.use_floor_height_gate);
    get_parameter("obs.floor_z",               p.floor_z);
    get_parameter("obs.min_track_hits",       p.min_track_hits);
    get_parameter("obs.max_obstacle_height",  p.max_obstacle_height);
    get_parameter("obs.max_obstacle_width",   p.max_obstacle_width);
    get_parameter("obs.max_obstacle_volume",  p.max_obstacle_volume);
    get_parameter("obs.wall_aspect_ratio",    p.wall_aspect_ratio);
    get_parameter("obs.wall_min_width",       p.wall_min_width);
    get_parameter("obs.enable_tracking",      p.enable_tracking);
    get_parameter("obs.tracking_gate",        p.tracking_gate);
    get_parameter("obs.track_max_age",        p.track_max_age);
    get_parameter("obs.min_range",            p.min_range);
    get_parameter("obs.enable_shape_classification", p.enable_shape_classification);
    get_parameter("obs.board_thickness_max",  p.board_thickness_max);
    get_parameter("obs.board_planarity_min",  p.board_planarity_min);
    get_parameter("obs.board_min_area",       p.board_min_area);
    get_parameter("obs.box_min_dim",          p.box_min_dim);
    get_parameter("obs.box_max_dim",          p.box_max_dim);
    get_parameter("obs.keep_boards_only",     p.keep_boards_only);
    get_parameter("obs.keep_boxes_only",      p.keep_boxes_only);
    get_parameter("obs.debug_mode",           obs_debug_mode_);
}

// ── callback ها — با محافظت در برابر پردازش مجدد استamp تکراری ──────────
// (در پخش bag ممکن است یک پیام چندبار برسد؛ برای هر سنسور فقط استampهای
//  جدیدتر از آخرین پردازش قبول می‌شوند. اگر استamp یک سنسور به‌شکل
//  محسوسی «عقب‌تر» برگشت، bag از ابتدا پخش شده (--loop / replay) و
//  وضعیت fusion ریست می‌شود تا پردازش ادامه پیدا کند)

bool GroundSegmentationFusionNode::acceptMessage(
    const rclcpp::Time& stamp,
    SensorId sensor,
    const std::string& frame_id)
{
    auto& last = last_fused_stamp_[static_cast<int>(sensor)];

    if (stamp > last)
        return true;

    // stamp به‌شکل محسوسی قدیمی‌تر = bag دوباره از ابتدا پخش شده
    // (آستانهٔ ۲s امن است: در پخش عادی فاصلهٔ استampها از این کمتر است و
    //  پایهٔ ساعت هر سنسور هم جداست، پس مقایسه per-sensor انجام می‌شود)
    if (last.nanoseconds() != 0 &&
        stamp < last - rclcpp::Duration::from_seconds(2.0))
    {
        RCLCPP_WARN(get_logger(),
            "[REPLAY] stamp reset on '%s' (%.2f -> %.2f) — fusion state reset",
            frame_id.c_str(), last.seconds(), stamp.seconds());

        for (auto& s : last_fused_stamp_)
            s = rclcpp::Time(0, 0, RCL_ROS_TIME);
        obstacle_detector_.resetTracks();   // ID ترک‌ها هم تازه شود
        has_last_stamp_ = false;            // dt ردیابی از نو حساب شود
        return true;
    }

    return false;   // پیام تکراری/قدیمی — رد شود
}

void GroundSegmentationFusionNode::lidar1Callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    if (!acceptMessage(rclcpp::Time(msg->header.stamp),
                       SensorId::LIDAR1, msg->header.frame_id))
        return;
    latest_lidar1_msg_ = msg;
    tryProcessFusion();
}

void GroundSegmentationFusionNode::lidar2Callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    if (!acceptMessage(rclcpp::Time(msg->header.stamp),
                       SensorId::LIDAR2, msg->header.frame_id))
        return;
    latest_lidar2_msg_ = msg;
    // پردازش فقط با سنسور اصلی (اولین سنسور فعال) تا هر فریم دقیقاً یک بار پردازش شود
    if (!enable_lidar1_) tryProcessFusion();
}

void GroundSegmentationFusionNode::depthCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    if (!acceptMessage(rclcpp::Time(msg->header.stamp),
                       SensorId::DEPTH, msg->header.frame_id))
        return;
    latest_depth_msg_ = msg;
    if (!enable_lidar1_ && !enable_lidar2_) tryProcessFusion();
}

void GroundSegmentationFusionNode::tryProcessFusion()
{
    // سنسور اصلی (که پردازش را شروع می‌کند) الزامی است؛ سنسورهای دیگر هر زمان
    // داده دادند وارد می‌شوند. قبلاً تا رسیدن اولین پیام همهٔ سنسورها (مثلاً depth
    // که در bag بعد از ~۷ ثانیه شروع می‌شد) فریم‌های اول bag دور ریخته می‌شد.

    // ── Throttle: حداقل min_process_interval_ ثانیه از اجرای قبلی گذشته باشد ──
    const auto now = get_clock()->now();
    if (has_last_process_ &&
        (now - last_process_time_).seconds() < min_process_interval_)
        return;

    // ── برداشتن snapshot پیام‌های سنسورهای فعال تا callback بعدی قفل نکند ──
    struct SensorMsg {
        SensorId id;
        const char* name;
        sensor_msgs::msg::PointCloud2::SharedPtr msg;
    };
    std::vector<SensorMsg> active;
    if (enable_lidar1_ && latest_lidar1_msg_) active.push_back({SensorId::LIDAR1, "L1",    latest_lidar1_msg_});
    if (enable_lidar2_ && latest_lidar2_msg_) active.push_back({SensorId::LIDAR2, "L2",    latest_lidar2_msg_});
    if (enable_depth_  && latest_depth_msg_)  active.push_back({SensorId::DEPTH,  "Depth", latest_depth_msg_});
    if (active.empty()) return;

    // ── کنترل هم‌زمانی: اختلاف stamp سنسورهای فعال ────────────────────────
    //    قبلاً فقط «آخرین پیام» هر سنسور ترکیب می‌شد و ممکن بود سنسورها از
    //    لحظات متفاوت فیوژ شوند. حالا فریم‌هایی با اختلاف stamp بیش از
    //    max_sync_diff رد و شمرده می‌شوند تا آمار اعتبارسنجی آلوده نشود.
    double t_min = std::numeric_limits<double>::max();
    double t_max = std::numeric_limits<double>::lowest();
    for (const auto& s : active) {
        const double t = rclcpp::Time(s.msg->header.stamp).seconds();
        t_min = std::min(t_min, t);
        t_max = std::max(t_max, t);
    }
    const double sync_diff_ms = (t_max - t_min) * 1e3;

    if (max_sync_diff_ > 0.0 && sync_diff_ms > max_sync_diff_ * 1e3) {
        sync_skip_count_++;
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[SYNC] stamp spread %.0f ms > threshold %.0f ms — frame skipped (total skipped: %ld)",
            sync_diff_ms, max_sync_diff_ * 1e3, sync_skip_count_);
        return;
    }

    sync_ok_count_++;
    sync_diff_sum_ms_ += sync_diff_ms;
    sync_diff_max_ms_  = std::max(sync_diff_max_ms_, sync_diff_ms);
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
        "[SYNC] stamp spread now %.1f ms | mean %.1f ms | max %.1f ms | skipped %ld / %ld",
        sync_diff_ms, sync_diff_sum_ms_ / sync_ok_count_,
        sync_diff_max_ms_, sync_skip_count_, sync_ok_count_ + sync_skip_count_);

    last_process_time_ = now;
    has_last_process_  = true;
    const auto t_cycle0 = std::chrono::steady_clock::now();   // برای لاگ زمان کل چرخه

    RCLCPP_INFO(get_logger(), "[FUSION] Processing (%zu sensor%s, sync %.1f ms)...",
        active.size(), active.size() > 1 ? "s" : "", sync_diff_ms);

    // ── پیش‌پردازش مستقل هر سنسور ─────────────────────────────────────────
    //    لازم است ROI/PassThrough قبل از segmentation روی «هر» سنسور اعمال شود؛
    //    در غیر این صورت ابر ترکیبی چگالی و مدل زمین سنسورها را به هم می‌ریزد.
    struct PreparedCloud {
        SensorId id;
        const char* name;
        pcl::PointCloud<PointT>::Ptr cloud;
    };
    std::vector<PreparedCloud> prepared;
    prepared.reserve(active.size());

    pcl::PointCloud<PointT>::Ptr fused(new pcl::PointCloud<PointT>);
    std::string fuse_log;
    for (const auto& s : active) {
        auto cloud = transformCloud(*s.msg, s.msg->header.frame_id, target_frame_);
        if (!cloud) return;

        // برد مؤثر دوربین عمق محدود است؛ نقاط دورتر از depth_max_range
        // عمدتاً نویزند و segmentation را دچار نشت کف/دیوار می‌کنند
        if (s.id == SensorId::DEPTH && depth_max_range_ > 0.0) {
            const size_t before = cloud->size();
            cloud = cropByRange(cloud, depth_max_range_);
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
                "[FUSION] Depth range gate %.2f m: %zu → %zu pts",
                depth_max_range_, before, cloud->size());
        }

        // داون‌سیمپل جداگانه (لیدارها دقیق‌تر از دوربین عمق)
        const double leaf = (s.id == SensorId::DEPTH) ? depth_voxel_leaf_
                                                      : lidar_voxel_leaf_;
        cloud = voxelDownsample(cloud, leaf);
        const size_t after_voxel = cloud->size();

        // ROI و فیلترهای پروژه روی هر سنسور اعمال می‌شوند. از نظر مجموعه نقاط
        // با اعمال همان فیلترها بعد از الحاق معادل است، اما برای segmentation
        // جداگانه باید قبل از آن انجام شوند.
        cloud = cropByRange(cloud, max_range_);
        if (z_min_crop_ > -999.0)
            cloud = cropByZMin(cloud, z_min_crop_);
        if (use_passthrough_)
            cloud = applyPassThrough(cloud,
                passthrough_field_, passthrough_min_, passthrough_max_);
        if (use_passthrough2_)
            cloud = applyPassThrough(cloud,
                passthrough2_field_, passthrough2_min_, passthrough2_max_);
        if (use_passthrough3_)
            cloud = applyPassThrough(cloud,
                passthrough3_field_, passthrough3_min_, passthrough3_max_);

        *fused += *cloud;
        prepared.push_back({s.id, s.name, cloud});

        char buf[96];
        std::snprintf(buf, sizeof(buf), " | %s: %zu->%zu",
            s.name, after_voxel, cloud->size());
        fuse_log += buf;
    }

    RCLCPP_INFO(get_logger(), "[FUSION]%s | Fused/ROI: %zu",
        fuse_log.c_str(), fused->size());

    // stamp خروجی = stamp سنسور اصلی (اولین سنسور فعال، همان که پردازش را شروع کرد).
    // قبلاً قدیمی‌ترین stamp بود؛ با سنسورهای دیرتر/با پایهٔ زمانی متفاوت، یک stamp
    // چند بار تکرار می‌شد و فریم‌ها در ارزیابی کم/تکراری شمرده می‌شدند.
    const std_msgs::msg::Header out_header = active.front().msg->header;

    // /fused_cloud برای سازگاری با نود ارزیابی: ابر پیش‌پردازش‌شدهٔ ادغامی
    publishCloud(out_header, fused, fused_pub_);

    FusionSegmentationOutput result;
    double seg_runtime_ms = 0.0;

    if (!segment_per_sensor_) {
        // ── حالت سازگاری با رفتار قبلی: raw fusion سپس segmentation ──────
        const auto t0 = std::chrono::steady_clock::now();
        try {
            algorithm_->process(fused, result);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "[FUSION] segmentation failed: %s", e.what());
            return;
        }
        const auto t1 = std::chrono::steady_clock::now();
        seg_runtime_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
        // ── فیوژن سطح obstacle cloud ──────────────────────────────────────
        //    segmentation روی هر سنسور جدا اجرا می‌شود تا چگالی/مدل زمین یک
        //    سنسور خروجی سنسور دیگر را خراب نکند؛ سپس فقط نقاط obstacle و
        //    ground ادغام می‌شوند و clustering/OBB همچنان یک‌بار روی ابر
        //    obstacle ادغامی اجرا می‌گردد.
        struct PlaneCandidate {
            Eigen::Vector4f plane;
            const char* source = "";
            size_t ground_points = 0;
        };
        PlaneCandidate best_plane;
        bool has_best_plane = false;
        constexpr double kPi = 3.14159265358979323846;
        std::string seg_log;

        // obstacleهای لیدار و دوربین را تا قبل از تأیید نهایی جدا نگه می‌داریم.
        // مانع LiDAR-only معتبر است؛ مانع Camera-only باید با شواهد لیدار تأیید شود.
        pcl::PointCloud<PointT>::Ptr lidar_obstacles(new pcl::PointCloud<PointT>);
        pcl::PointCloud<PointT>::Ptr depth_obstacles(new pcl::PointCloud<PointT>);

        for (const auto& s : prepared) {
            if (!s.cloud || s.cloud->empty()) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), " | %s: empty", s.name);
                seg_log += buf;
                continue;
            }

            FusionSegmentationOutput sensor_result;
            const auto ts = std::chrono::steady_clock::now();
            try {
                algorithm_->process(s.cloud, sensor_result);
            } catch (const std::exception& e) {
                RCLCPP_ERROR(get_logger(),
                    "[FUSION] %s segmentation failed: %s", s.name, e.what());
                continue;
            }
            const auto te = std::chrono::steady_clock::now();
            seg_runtime_ms += std::chrono::duration<double, std::milli>(te - ts).count();

            *result.ground += *sensor_result.ground;
            if (s.id == SensorId::DEPTH)
                *depth_obstacles += *sensor_result.obstacle;
            else
                *lidar_obstacles += *sensor_result.obstacle;

            char buf[160];
            std::snprintf(buf, sizeof(buf), " | %s: G%zu/O%zu",
                s.name, sensor_result.ground->size(), sensor_result.obstacle->size());
            seg_log += buf;

            // صفحه کف هر سنسور را اعتبارسنجی کن؛ سپس سالم‌ترین/قوی‌ترین
            // کاندید (بیشترین نقاط ground) برای height-gate مشترک انتخاب شود.
            if (!sensor_result.has_floor_plane)
                continue;

            Eigen::Vector4f plane = sensor_result.floor_plane;
            if (plane[2] < 0.0f) plane = -plane;
            const float norm = plane.head<3>().norm();
            if (norm < 1e-6f ||
                !std::isfinite(plane[0]) || !std::isfinite(plane[1]) ||
                !std::isfinite(plane[2]) || !std::isfinite(plane[3]))
                continue;
            plane /= norm;

            const double z_cos = std::max(-1.0,
                std::min(1.0, static_cast<double>(plane[2])));
            const double tilt_deg = std::acos(z_cos) * 180.0 / kPi;
            const double floor_offset = std::fabs(plane[3] /
                std::max(1e-6f, plane[2]));

            const bool tilt_ok = floor_plane_max_tilt_deg_ <= 0.0 ||
                                 tilt_deg <= floor_plane_max_tilt_deg_;
            const bool offset_ok = floor_plane_max_offset_ <= 0.0 ||
                                   floor_offset <= floor_plane_max_offset_;
            if (!tilt_ok || !offset_ok) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                    "[FUSION] %s floor plane rejected: tilt %.1f deg, offset %.2f m",
                    s.name, tilt_deg, floor_offset);
                continue;
            }

            if (!has_best_plane ||
                sensor_result.ground->size() > best_plane.ground_points) {
                best_plane.plane = plane;
                best_plane.source = s.name;
                best_plane.ground_points = sensor_result.ground->size();
                has_best_plane = true;
            }
        }

        // خروجی نهایی: همه obstacleهای لیدار + فقط خوشه‌های obstacle دوربین
        // که با شواهد لیدار تأیید شده‌اند. با این قانون، Camera-only به‌تنهایی
        // جعبه/مانع جدید در خروجی ایجاد نمی‌کند، اما LiDAR-only حذف نمی‌شود.
        auto confirmed_depth = depth_obstacles;
        if (confirm_depth_with_lidar_)
            confirmed_depth = filterDepthObstaclesByLidar(depth_obstacles,
                                                          lidar_obstacles);

        *result.obstacle += *lidar_obstacles;
        *result.obstacle += *confirmed_depth;

        RCLCPP_INFO(get_logger(),
            "[FUSION] Obstacle sources | LiDAR: %zu | Depth raw: %zu | Depth confirmed: %zu",
            lidar_obstacles->size(), depth_obstacles->size(), confirmed_depth->size());

        if (has_best_plane) {
            result.floor_plane = best_plane.plane;
            result.has_floor_plane = true;
            RCLCPP_INFO(get_logger(),
                "[FUSION] Floor plane from %s (%zu ground pts)",
                best_plane.source, best_plane.ground_points);
        } else {
            result.has_floor_plane = false;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[FUSION] No valid per-sensor floor plane; using obs.floor_z fallback");
        }

        RCLCPP_INFO(get_logger(), "[SEG]%s", seg_log.c_str());
    }

    std_msgs::msg::Float64 rt_msg;
    rt_msg.data = seg_runtime_ms;
    seg_runtime_pub_->publish(rt_msg);

    RCLCPP_INFO(get_logger(), "[FUSION] Ground: %zu | Obstacle: %zu | Seg: %.1f ms | Since cycle start: %.1f ms",
        result.ground->size(), result.obstacle->size(), seg_runtime_ms,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cycle0).count());

    publishCloud(out_header, result.ground,   ground_pub_);
    publishCloud(out_header, result.obstacle, obstacle_pub_);
    publishCloud(out_header, result.ground,   algo_ground_pub_);
    publishCloud(out_header, result.obstacle, algo_obstacle_pub_);

    // صفحه کف فریم جاری را به detector بده تا گیت ارتفاع برای اجسام مسطح
    // به‌جای ضخامت لایه نقاط، ارتفاع واقعی بالاترین نقطه از کف را بسنجد.
    if (result.has_floor_plane)
        obstacle_detector_.setFloorPlane(result.floor_plane);
    else
        obstacle_detector_.clearFloorPlane();

    detectObstacles(result.obstacle, out_header);

    // کل زمان پردازش این فریم: پیش‌پردازش + segmentation + تشخیص مانع تا انتشار مارکرها
    std_msgs::msg::Float64 total_msg;
    total_msg.data = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_cycle0).count();
    pipeline_runtime_pub_->publish(total_msg);

    // ── علامت‌گذاری استampهای پردازش‌شده برای سنسورهای فعال ──────────────
    for (const auto& s : active)
        last_fused_stamp_[static_cast<int>(s.id)] = rclcpp::Time(s.msg->header.stamp);
}


// ╔══════════════════════════════════════════════════════════════╗
// ║  Obstacle Detection — Polar Filter + Adaptive Clustering    ║
// ║  + OBB + Tracking                                           ║
// ╚══════════════════════════════════════════════════════════════╝

// ساخت ColorRGBA ساده
static std_msgs::msg::ColorRGBA makeColor(float r, float g, float b, float a)
{
    std_msgs::msg::ColorRGBA c;
    c.r = r; c.g = g; c.b = b; c.a = a;
    return c;
}

// پالت رنگ برای موانع نامشخص (بر اساس id)
static std_msgs::msg::ColorRGBA idColor(int id, float alpha)
{
    static const float palette[][3] = {
        {1.0f, 0.2f, 0.2f}, {0.2f, 1.0f, 0.2f}, {0.3f, 0.4f, 1.0f},
        {1.0f, 1.0f, 0.1f}, {1.0f, 0.2f, 1.0f}, {0.1f, 1.0f, 1.0f},
        {1.0f, 0.6f, 0.1f}, {0.7f, 0.3f, 1.0f}, {0.9f, 0.5f, 0.4f},
        {0.4f, 0.9f, 0.5f},
    };
    const auto& c = palette[id % 10];
    return makeColor(c[0], c[1], c[2], alpha);
}

// رنگ/namespace/برچسب بر اساس کلاس شکل
static void shapeStyle(const OrientedBox& b, int id,
                       std::string& ns, std_msgs::msg::ColorRGBA& color, std::string& tag)
{
    switch (b.shape_class)
    {
        case ShapeClass::BOARD:
            ns = "boards";   color = makeColor(1.0f, 0.55f, 0.0f, 0.6f); tag = "B"; break;
        case ShapeClass::BOX:
            ns = "boxes";    color = makeColor(0.2f, 0.9f, 0.3f, 0.6f);  tag = "X"; break;
        default:
            ns = "obstacles"; color = idColor(id, 0.5f);                tag = "";  break;
    }
}

void GroundSegmentationFusionNode::detectObstacles(
    const pcl::PointCloud<PointT>::Ptr& obstacle_cloud,
    const std_msgs::msg::Header& header)
{
    // آماده‌سازی خروجی‌ها
    visualization_msgs::msg::MarkerArray marker_array;
    visualization_msgs::msg::Marker delete_all;
    delete_all.header = header;   // stamp معتبر → نود ارزیاب فریم‌های بدون مانع را هم sync می‌کند
    delete_all.action = visualization_msgs::msg::Marker::DELETEALL;
    marker_array.markers.push_back(delete_all);

    geometry_msgs::msg::PoseArray pose_array;
    pose_array.header = header;
    pose_array.header.frame_id = target_frame_;

    geometry_msgs::msg::PoseArray board_poses, box_poses;
    board_poses.header = pose_array.header;
    box_poses.header   = pose_array.header;

    if (!obstacle_cloud || obstacle_cloud->empty()) {
        obstacle_detector_.resetTracks();
        obstacle_markers_pub_->publish(marker_array);
        obstacle_poses_pub_->publish(pose_array);
        board_poses_pub_->publish(board_poses);
        box_poses_pub_->publish(box_poses);
        // A3: انتشار ابر خالی با stamp معتبر — sync در evaluation_node
        {
            pcl::PointCloud<PointT>::Ptr empty(new pcl::PointCloud<PointT>);
            sensor_msgs::msg::PointCloud2 emsg;
            pcl::toROSMsg(*empty, emsg);
            emsg.header = header;
            emsg.header.frame_id = target_frame_;
            raw_precluster_pub_->publish(emsg);
        }
        return;
    }

    // ── محاسبه dt از روی stamp هدر ───────────────────────────────────────
    const rclcpp::Time now(header.stamp);
    double dt = 0.1;  // پیش‌فرض 10 Hz
    if (has_last_stamp_) {
        double d = (now - last_obstacle_stamp_).seconds();
        if (d > 1e-4 && d < 1.0) dt = d;
    }
    last_obstacle_stamp_ = now;
    has_last_stamp_ = true;

    // ── اجرای pipeline تشخیص ─────────────────────────────────────────────
    auto tracks = obstacle_detector_.detect(obstacle_cloud, dt);

    // ── A3: انتشار همیشگی نقاط obstacle قبل از کلاسترینگ ─────────────────
    // خروجی فیلتر پلاری = ورودی adaptiveClustering؛ حتی خالی هم publish می‌شود
    // تا evaluation برای هر فریم مقدار داشته باشد.
    {
        const auto& fc = obstacle_detector_.lastFilteredCloud();
        pcl::PointCloud<PointT>::Ptr out = fc
            ? fc : pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
        sensor_msgs::msg::PointCloud2 rmsg;
        pcl::toROSMsg(*out, rmsg);
        rmsg.header = header;
        rmsg.header.frame_id = target_frame_;
        raw_precluster_pub_->publish(rmsg);
    }

    // ── دیباگ per-cluster: چرا هر کلاستر قبول/رد شد؟ ─────────────────────
    //    پاسخ قطعی به «چرا جعبه در نیمی از فریم‌ها تشخیص داده نمی‌شود»:
    //    برای هر کلاستر → تعداد نقاط، فاصله، ابعاد OBB و دلیل دقیق رد.
    //    نقاط کلاسترهای ردشده روی /debug/rejected_clusters منتشر می‌شوند تا
    //    در RViz دیده شوند (با ابر /obstacle_cloud مقایسه کن).
    if (obs_debug_mode_) {
        const auto& dbg = obstacle_detector_.lastDebugInfo();
        RCLCPP_INFO(get_logger(),
            "[DEBUG] polar: %d → %d pts | clusters: %zu",
            obstacle_detector_.lastPolarIn(),
            obstacle_detector_.lastPolarOut(), dbg.size());

        pcl::PointCloud<PointT>::Ptr rejected(new pcl::PointCloud<PointT>);
        int n_pass = 0;
        for (const auto& c : dbg) {
            if (c.reason == RejectReason::NONE) {
                n_pass++;
                RCLCPP_INFO(get_logger(),
                    "[DEBUG]   cluster %4d pts @ %5.2f m | OBB %.2f x %.2f x %.2f m | h_floor %.2f m → PASS",
                    c.point_count, c.range, c.dx, c.dy, c.dz, c.h_floor);
            } else {
                RCLCPP_INFO(get_logger(),
                    "[DEBUG]   cluster %4d pts @ %5.2f m | OBB %.2f x %.2f x %.2f m | h_floor %.2f m → REJECT: %s",
                    c.point_count, c.range, c.dx, c.dy, c.dz, c.h_floor,
                    rejectReasonStr(c.reason));
                rejected->points.insert(rejected->points.end(),
                                        c.pts.begin(), c.pts.end());
            }
        }
        if (dbg.empty())
            RCLCPP_INFO(get_logger(),
                "[DEBUG]   no cluster at all (polar out=%d pts < min_cluster_size?)",
                obstacle_detector_.lastPolarOut());
        else if (n_pass == 0)
            RCLCPP_WARN(get_logger(),
                "[DEBUG]   ALL %zu cluster(s) REJECTED — see reasons above", dbg.size());

        publishCloud(header, obstacle_detector_.lastFilteredCloud(), debug_polar_pub_);
        publishCloud(header, rejected, debug_rejected_pub_);
    }

    const auto& op = obstacle_detector_.params;
    int id = 0;
    int n_boards = 0, n_boxes = 0, n_other = 0;
    for (const auto& t : tracks)
    {
        if (t.missed > 0) continue;  // فقط موانع دیده‌شده در این فریم

        const auto& b = t.box;
        Eigen::Quaternionf q(b.axes);

        std::string ns, tag;
        std_msgs::msg::ColorRGBA color;
        shapeStyle(b, t.id, ns, color, tag);

        if      (b.shape_class == ShapeClass::BOARD) n_boards++;
        else if (b.shape_class == ShapeClass::BOX)   n_boxes++;
        else                                         n_other++;

        // ── Marker: جعبه OBB ─────────────────────────────────────────────
        visualization_msgs::msg::Marker box_mk;
        box_mk.header = header;
        box_mk.header.frame_id = target_frame_;
        box_mk.ns = ns;
        box_mk.id = id++;
        box_mk.type = visualization_msgs::msg::Marker::CUBE;
        box_mk.action = visualization_msgs::msg::Marker::ADD;
        box_mk.pose.position.x = b.center.x();
        box_mk.pose.position.y = b.center.y();
        box_mk.pose.position.z = b.center.z();
        box_mk.pose.orientation.x = q.x();
        box_mk.pose.orientation.y = q.y();
        box_mk.pose.orientation.z = q.z();
        box_mk.pose.orientation.w = q.w();
        box_mk.scale.x = std::max(0.05, static_cast<double>(b.dimensions.x()));
        box_mk.scale.y = std::max(0.05, static_cast<double>(b.dimensions.y()));
        box_mk.scale.z = std::max(0.05, static_cast<double>(b.dimensions.z()));
        box_mk.color = color;
        box_mk.lifetime = rclcpp::Duration::from_seconds(0.5);
        marker_array.markers.push_back(box_mk);

        // ── Marker: شناسه track + کلاس شکل ──────────────────────────────
        visualization_msgs::msg::Marker text_mk;
        text_mk.header = box_mk.header;
        text_mk.ns = ns + "_ids";
        text_mk.id = 1000 + t.id;
        text_mk.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text_mk.action = visualization_msgs::msg::Marker::ADD;
        text_mk.pose.position.x = b.center.x();
        text_mk.pose.position.y = b.center.y();
        text_mk.pose.position.z = b.center.z() + b.dimensions.z() * 0.5f + 0.20;
        text_mk.pose.orientation.w = 1.0;
        text_mk.scale.z = 0.25;
        text_mk.color = color; text_mk.color.a = 1.0f;
        text_mk.text = tag + std::to_string(t.id);   // مثلاً "B3" یا "X7" یا "12"
        text_mk.lifetime = rclcpp::Duration::from_seconds(0.5);
        marker_array.markers.push_back(text_mk);

        // ── Marker: فلش سرعت (اگر قابل توجه باشد) ───────────────────────
        const double speed = t.velocity.norm();
        if (speed > 0.1) {
            visualization_msgs::msg::Marker arrow_mk;
            arrow_mk.header = box_mk.header;
            arrow_mk.ns = "obstacle_velocity";
            arrow_mk.id = 2000 + t.id;
            arrow_mk.type = visualization_msgs::msg::Marker::ARROW;
            arrow_mk.action = visualization_msgs::msg::Marker::ADD;
            geometry_msgs::msg::Point p0, p1;
            p0.x = b.center.x(); p0.y = b.center.y();
            p0.z = b.center.z() + b.dimensions.z() * 0.5f;
            p1.x = p0.x + t.velocity.x();
            p1.y = p0.y + t.velocity.y();
            p1.z = p0.z;
            arrow_mk.points = {p0, p1};
            arrow_mk.scale.x = 0.03; arrow_mk.scale.y = 0.06;
            arrow_mk.color = color; arrow_mk.color.a = 1.0f;
            arrow_mk.lifetime = rclcpp::Duration::from_seconds(0.3);
            marker_array.markers.push_back(arrow_mk);
        }

        // ── PoseArrayها ──────────────────────────────────────────────────
        geometry_msgs::msg::Pose pose;
        pose.position.x = b.center.x();
        pose.position.y = b.center.y();
        pose.position.z = b.center.z();
        pose.orientation.x = q.x();
        pose.orientation.y = q.y();
        pose.orientation.z = q.z();
        pose.orientation.w = q.w();
        pose_array.poses.push_back(pose);
        if (b.shape_class == ShapeClass::BOARD) board_poses.poses.push_back(pose);
        if (b.shape_class == ShapeClass::BOX)   box_poses.poses.push_back(pose);
    }

    obstacle_markers_pub_->publish(marker_array);
    obstacle_poses_pub_->publish(pose_array);
    board_poses_pub_->publish(board_poses);
    box_poses_pub_->publish(box_poses);

    RCLCPP_INFO(get_logger(),
        "[OBSTACLE] input: %zu pts | %d boards, %d boxes, %d other (gate=%.2f m)",
        obstacle_cloud->size(), n_boards, n_boxes, n_other, op.tracking_gate);
}

// ╔══════════════════════════════════════════════════════════════╗
// ║  Helper Functions                                           ║
// ╚══════════════════════════════════════════════════════════════╝

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::transformCloud(
    const sensor_msgs::msg::PointCloud2& msg,
    const std::string& source_frame,
    const std::string& target_frame)
{
    geometry_msgs::msg::TransformStamped tf;

    // ابتدا ترانسفورم در زمان stamp خود پیام خوانده می‌شود تا فیوژن
    // زمانیِ درست انجام شود (برای TF پویا مثل base_link متحرک مهم است).
    // اگر در ۱۰۰ms در دسترس نبود، آخرین ترانسفورم موجود استفاده می‌شود —
    // برای static transformهای لانچ‌فایل (airy1_link، camera_link و...) که
    // همیشه معتبرند، همین fallback کافی است.
    try {
        tf = tf_buffer_->lookupTransform(
            target_frame, source_frame,
            tf2_ros::fromMsg(msg.header.stamp),
            std::chrono::milliseconds(0));   // بدون انتظار؛ در صورت نبود، fallback به آخرین TF
    } catch (const tf2::TransformException&) {
        try {
            tf = tf_buffer_->lookupTransform(
                target_frame, source_frame,
                tf2::TimePointZero, std::chrono::milliseconds(0));
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "TF at stamp failed (%s → %s) — using latest transform",
                source_frame.c_str(), target_frame.c_str());
        } catch (const tf2::TransformException& ex) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                "TF failed (%s → %s): %s", source_frame.c_str(), target_frame.c_str(), ex.what());
            return nullptr;
        }
    }

    sensor_msgs::msg::PointCloud2 transformed_msg;
    tf2::doTransform(msg, transformed_msg, tf);

    pcl::PointCloud<PointT>::Ptr cloud(new pcl::PointCloud<PointT>);
    pcl::fromROSMsg(transformed_msg, *cloud);
    return cloud;
}

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::voxelDownsample(
    const pcl::PointCloud<PointT>::Ptr& cloud, double leaf_size)
{
    if (leaf_size <= 1e-6 || cloud->empty()) return cloud;
    pcl::PointCloud<PointT>::Ptr out(new pcl::PointCloud<PointT>);
    pcl::VoxelGrid<PointT> vg;
    vg.setInputCloud(cloud);
    vg.setLeafSize(leaf_size, leaf_size, leaf_size);
    vg.filter(*out);
    return out;
}

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::cropByRange(
    const pcl::PointCloud<PointT>::Ptr& cloud, double max_range)
{
    if (max_range <= 0.0 || cloud->empty()) return cloud;
    auto out = std::make_shared<pcl::PointCloud<PointT>>();
    out->reserve(cloud->size());
    const double r2 = max_range * max_range;
    for (const auto& p : cloud->points)
    {
        const double d2 = static_cast<double>(p.x) * p.x +
                          static_cast<double>(p.y) * p.y;
        if (d2 <= r2) out->points.push_back(p);
    }
    out->width  = out->points.size();
    out->height = 1;
    return out;
}

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::cropByZMin(
    const pcl::PointCloud<PointT>::Ptr& cloud, double z_min)
{
    if (z_min <= -999.0 || cloud->empty()) return cloud;
    auto out = std::make_shared<pcl::PointCloud<PointT>>();
    out->reserve(cloud->size());
    for (const auto& p : cloud->points)
        if (p.z >= z_min) out->points.push_back(p);
    out->width  = out->points.size();
    out->height = 1;
    return out;
}

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::filterDepthObstaclesByLidar(
    const pcl::PointCloud<PointT>::Ptr& depth_obstacles,
    const pcl::PointCloud<PointT>::Ptr& lidar_obstacles)
{
    pcl::PointCloud<PointT>::Ptr confirmed(new pcl::PointCloud<PointT>);

    if (!depth_obstacles || depth_obstacles->empty())
        return confirmed;

    // بدون شواهد obstacle لیدار، مانع Camera-only وارد خروجی نهایی نمی‌شود.
    if (!lidar_obstacles || lidar_obstacles->empty()) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "[FUSION] Depth confirmation: %zu depth pts rejected — no LiDAR obstacle evidence",
            depth_obstacles->size());
        return confirmed;
    }

    // ابتدا نقاط obstacle دوربین خوشه‌بندی می‌شوند تا «تأیید» در سطح خوشه/جسم
    // انجام شود، نه فقط در سطح چند نقطهٔ پراکنده.
    pcl::search::KdTree<PointT>::Ptr depth_tree(new pcl::search::KdTree<PointT>);
    depth_tree->setInputCloud(depth_obstacles);

    std::vector<char> visited(depth_obstacles->size(), 0);
    const double r2_xy = depth_confirm_radius_xy_ * depth_confirm_radius_xy_;
    size_t total_clusters = 0;
    size_t confirmed_clusters = 0;

    for (size_t seed = 0; seed < depth_obstacles->size(); ++seed) {
        if (visited[seed]) continue;

        std::vector<int> cluster;
        std::vector<int> stack(1, static_cast<int>(seed));
        visited[seed] = 1;

        while (!stack.empty()) {
            const int idx = stack.back();
            stack.pop_back();
            cluster.push_back(idx);

            std::vector<int> nn_indices;
            std::vector<float> nn_distances;
            depth_tree->radiusSearch(
                depth_obstacles->points[idx], depth_cluster_tolerance_,
                nn_indices, nn_distances);

            for (const int j : nn_indices) {
                if (visited[static_cast<size_t>(j)]) continue;
                visited[static_cast<size_t>(j)] = 1;
                stack.push_back(j);
            }
        }

        if (cluster.size() < static_cast<size_t>(depth_min_cluster_points_))
            continue;
        total_clusters++;

        // مرکز خوشهٔ دوربین
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const int idx : cluster) {
            const auto& p = depth_obstacles->points[idx];
            cx += p.x; cy += p.y; cz += p.z;
        }
        cx /= cluster.size(); cy /= cluster.size(); cz /= cluster.size();

        // وجود حداقل depth_confirm_min_lidar_points نقطه obstacle لیدار در
        // همان ناحیه، نشانهٔ این است که دوربین یک false positive مستقل نساخته است.
        int lidar_support = 0;
        for (const auto& lp : lidar_obstacles->points) {
            const double dx = static_cast<double>(lp.x) - cx;
            const double dy = static_cast<double>(lp.y) - cy;
            const double dz = static_cast<double>(lp.z) - cz;
            if (dx * dx + dy * dy <= r2_xy &&
                std::fabs(dz) <= depth_confirm_max_dz_)
                ++lidar_support;
        }

        if (lidar_support >= depth_confirm_min_lidar_points_) {
            confirmed_clusters++;
            confirmed->points.reserve(confirmed->points.size() + cluster.size());
            for (const int idx : cluster)
                confirmed->points.push_back(depth_obstacles->points[idx]);
        }
    }

    confirmed->width  = confirmed->points.size();
    confirmed->height = 1;

    RCLCPP_INFO(get_logger(),
        "[FUSION] Depth confirmation: %zu/%zu clusters confirmed | %zu → %zu pts",
        confirmed_clusters, total_clusters, depth_obstacles->size(), confirmed->size());

    return confirmed;
}

pcl::PointCloud<PointT>::Ptr GroundSegmentationFusionNode::applyPassThrough(
    const pcl::PointCloud<PointT>::Ptr& cloud,
    const std::string& field,
    double min_val,
    double max_val)
{
    if (cloud->empty()) return cloud;
    auto before = cloud->size();
    pcl::PointCloud<PointT>::Ptr out(new pcl::PointCloud<PointT>);
    pcl::PassThrough<PointT> pass;
    pass.setInputCloud(cloud);
    pass.setFilterFieldName(field);
    pass.setFilterLimits(min_val, max_val);
    pass.filter(*out);
    RCLCPP_INFO(get_logger(), "[FUSION] PassThrough %s [%.2f, %.2f]: %zu → %zu",
        field.c_str(), min_val, max_val, before, out->size());
    return out;
}

void GroundSegmentationFusionNode::publishCloud(
    const std_msgs::msg::Header& header,
    const pcl::PointCloud<PointT>::Ptr& cloud,
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub)
{
    if (cloud->empty()) return;
    cloud->width    = cloud->points.size();
    cloud->height   = 1;
    cloud->is_dense = true;

    sensor_msgs::msg::PointCloud2 msg;
    pcl::toROSMsg(*cloud, msg);
    msg.header.stamp = header.stamp;
    msg.header.frame_id = target_frame_;
    pub->publish(msg);
}

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<GroundSegmentationFusionNode>());
    rclcpp::shutdown();
    return 0;
}
