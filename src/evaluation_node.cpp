#include "evaluation_node.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <filesystem>
#include <iomanip>
#include <sstream>

// حداکثر سن پیام در بافر قبل از پاک شدن [s]
static constexpr double kBufferKeepSec = 5.0;

static double nowWallSec()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

EvaluationNode::EvaluationNode()
    : Node("evaluation_node")
{
    // ── پارامترها ──────────────────────────────────────────────────────────
    declare_parameter("algorithm",    std::string(""));
    declare_parameter("experiment_id", std::string("EXP_UNKNOWN"));
    declare_parameter("output_dir",    std::string("~/experiment_results"));
    declare_parameter("input_topic",    std::string("/fused_cloud"));
    declare_parameter("ground_topic",   std::string("/ground_cloud"));
    declare_parameter("obstacle_topic", std::string("/obstacle_cloud"));
    declare_parameter("markers_topic",  std::string("/obstacle_markers"));
    declare_parameter("sync_tolerance", 0.05);
    declare_parameter("distance_m", -1.0);      // فاصلهٔ nominal از نام bag [m]
    declare_parameter("sensor", std::string(""));
    declare_parameter("scenario", std::string(""));
    declare_parameter("seg_runtime_topic", std::string("/seg_runtime_ms"));
    declare_parameter("pipeline_runtime_topic", std::string("/pipeline_runtime_ms"));
    declare_parameter("use_x_distance", false);   // true = فاصله فقط روی محور x (نه hypot)
    declare_parameter("dedup_by_stamp", false);   // true = stamp تکراری در --loop دوباره شمرده نشود
    // تعداد فریم‌های لیدار در bag (مثلاً از ros2 bag info). اگر > 0 باشد مخرج
    // detection rate همین عدد است و فریمی که پردازش/ثبت نشده miss حساب می‌شود.
    declare_parameter("expected_frames", 0);

    get_parameter("algorithm",     algorithm_);
    get_parameter("experiment_id", experiment_id_);
    get_parameter("output_dir",    output_dir_);
    get_parameter("input_topic",    input_topic_);
    get_parameter("ground_topic",   ground_topic_);
    get_parameter("obstacle_topic", obstacle_topic_);
    get_parameter("markers_topic",  markers_topic_);
    get_parameter("sync_tolerance", sync_tol_);
    get_parameter("distance_m", distance_m_);
    get_parameter("sensor", sensor_);
    get_parameter("scenario", scenario_);
    std::string seg_rt_topic;
    get_parameter("seg_runtime_topic", seg_rt_topic);
    std::string pipeline_rt_topic;
    get_parameter("pipeline_runtime_topic", pipeline_rt_topic);
    get_parameter("use_x_distance", use_x_distance_);
    get_parameter("dedup_by_stamp", dedup_by_stamp_);
    get_parameter("expected_frames", expected_frames_);

    // ── A1/A2: GT / ROI ────────────────────────────────────────────────────
    declare_parameter("distances_m", std::vector<double>{});  // فاصله اجسام روی محور x (legacy multi)
    declare_parameter("object_x_m",  std::vector<double>{});  // مختصات x اجسام GT در base_link
    declare_parameter("object_y_m",  std::vector<double>{});  // مختصات y اجسام GT (پیش‌فرض صفر)
    declare_parameter("roi_radius_xy", 0.5);
    declare_parameter("ignore_x_m", std::vector<double>{});   // ناحیهٔ ثابت غیرهدف (برای همهٔ الگوریتم‌ها یکسان)
    declare_parameter("ignore_y_m", std::vector<double>{});
    declare_parameter("ignore_radius_xy", 0.3);
    declare_parameter("roi_z_min", -0.2);
    declare_parameter("roi_z_max",  1.0);
    declare_parameter("fp_roi_x", std::vector<double>{-6.0, 6.0});
    declare_parameter("fp_roi_y", std::vector<double>{-3.0, 3.0});
    declare_parameter("fp_roi_z", std::vector<double>{-0.5, 2.0});
    // ── A3: نقاط obstacle قبل از کلاسترینگ ───────────────────────────────
    declare_parameter("raw_obstacle_topic", std::string("/obstacle_raw_precluster"));

    {
        std::vector<double> xs, ys;
        get_parameter("object_x_m", xs);
        get_parameter("object_y_m", ys);
        if (xs.empty()) {
            std::vector<double> ds;
            get_parameter("distances_m", ds);
            if (!ds.empty()) xs = ds;                          // اجسام روی محور x
            else if (distance_m_ != -1.0) xs = {distance_m_};  // تک‌جسم legacy
        }
        if (xs.empty()) ys.clear();
        else if (ys.empty()) ys.assign(xs.size(), 0.0);
        if (!xs.empty() && ys.size() != xs.size()) {
            RCLCPP_WARN(get_logger(),
                "[EVAL] طول object_y_m با object_x_m نمی‌خواند؛ y=0 استفاده شد");
            ys.assign(xs.size(), 0.0);
        }
        gt_x_ = xs;
        gt_y_ = ys;
        get_parameter("roi_radius_xy", roi_radius_xy_);
        get_parameter("ignore_x_m", ign_x_);
        get_parameter("ignore_y_m", ign_y_);
        get_parameter("ignore_radius_xy", ign_radius_xy_);
        if (ign_y_.size() != ign_x_.size()) ign_y_.assign(ign_x_.size(), 0.0);
        get_parameter("roi_z_min", roi_z_min_);
        get_parameter("roi_z_max", roi_z_max_);
        std::vector<double> v;
        get_parameter("fp_roi_x", v);
        if (v.size() == 2) { fp_x_min_ = v[0]; fp_x_max_ = v[1]; }
        get_parameter("fp_roi_y", v);
        if (v.size() == 2) { fp_y_min_ = v[0]; fp_y_max_ = v[1]; }
        get_parameter("fp_roi_z", v);
        if (v.size() == 2) { fp_z_min_ = v[0]; fp_z_max_ = v[1]; }
    }
    get_parameter("raw_obstacle_topic", raw_topic_);

    // ── باز کردن ~ در مسیرها (bash داخل -p آن را باز نمی‌کند) ─────────────
    auto expandTilde = [](std::string path) {
        if (!path.empty() && path[0] == '~') {
            const char* home = std::getenv("HOME");
            if (home) path = std::string(home) + path.substr(1);
        }
        return path;
    };
    output_dir_ = expandTilde(output_dir_);

    RCLCPP_INFO(get_logger(), "================================================");
    RCLCPP_INFO(get_logger(), "  Evaluation Node (no-GT version)");
    RCLCPP_INFO(get_logger(), "  Experiment : %s", experiment_id_.c_str());
    RCLCPP_INFO(get_logger(), "  Topics     : in=%s ground=%s obstacle=%s markers=%s",
        input_topic_.c_str(), ground_topic_.c_str(),
        obstacle_topic_.c_str(), markers_topic_.c_str());
    RCLCPP_INFO(get_logger(), "================================================");

    openCsvFiles();

    // ── Subscriber ها ──────────────────────────────────────────────────────
    sub_input_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        input_topic_, rclcpp::QoS(50),
        std::bind(&EvaluationNode::inputCallback, this, std::placeholders::_1));
    sub_ground_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        ground_topic_, rclcpp::QoS(50),
        std::bind(&EvaluationNode::groundCallback, this, std::placeholders::_1));
    sub_obstacle_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        obstacle_topic_, rclcpp::QoS(50),
        std::bind(&EvaluationNode::obstacleCallback, this, std::placeholders::_1));
    if (!raw_topic_.empty()) {
        sub_raw_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            raw_topic_, rclcpp::QoS(50),
            std::bind(&EvaluationNode::rawCallback, this, std::placeholders::_1));
    }
    sub_markers_ = create_subscription<visualization_msgs::msg::MarkerArray>(
        markers_topic_, rclcpp::QoS(50),
        std::bind(&EvaluationNode::markersCallback, this, std::placeholders::_1));
    sub_pipeline_rt_ = create_subscription<std_msgs::msg::Float64>(
        pipeline_rt_topic, rclcpp::QoS(100),
        std::bind(&EvaluationNode::pipelineRuntimeCallback, this, std::placeholders::_1));
    sub_seg_rt_ = create_subscription<std_msgs::msg::Float64>(
        seg_rt_topic, rclcpp::QoS(100),
        std::bind(&EvaluationNode::segRuntimeCallback, this, std::placeholders::_1));
}

// ═══════════════════════════════════════════════════════════════════════════
//  باز کردن فایل‌های CSV خروجی
// ═══════════════════════════════════════════════════════════════════════════
void EvaluationNode::openCsvFiles()
{
    exp_dir_ = output_dir_ + "/" + experiment_id_;
    std::filesystem::create_directories(exp_dir_);

    // ── فایل جامع نتایج (یک ردیف به ازای هر آزمایش) ────────────────────────
    const std::string table_path = output_dir_ + "/results_table.csv";
    table_header_written_ = std::filesystem::exists(table_path);
    f_summary_.open(table_path, std::ios::app);

    f_frames_.open(exp_dir_ + "/frames.csv");
    f_frames_ << "stamp_sec,n_input,n_ground,n_obstacle,n_detections,latency_ms,"
                 "distance_m,det_mean_range_m,range_err_m,"
                 "n_gt,detected_objects,missed_objects,fp_clusters,outside_roi_markers,raw_fp_points";
    for (size_t i = 0; i < gt_x_.size(); ++i)
        f_frames_ << ",gt" << i << "_det";
    // موقعیت مرکز همه‌ی مارکرها — برای تشخیص دقیق پرش centroid (حتی فریم‌های miss)
    f_frames_ << ",n_markers,marker0_x,marker0_y,marker0_z,marker1_x,marker1_y,marker1_z,marker2_x,marker2_y,marker2_z";
    f_frames_ << "\n";

    f_timing_.open(exp_dir_ + "/timing.csv");
    f_timing_ << "stamp_sec,pipeline_latency_ms\n";

    files_open_ = true;
    RCLCPP_INFO(get_logger(), "[EVAL] خروجی‌ها در: %s", exp_dir_.c_str());
}

// ═══════════════════════════════════════════════════════════════════════════
//  Callback ها
// ═══════════════════════════════════════════════════════════════════════════
void EvaluationNode::inputCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    InputArrival a;
    a.id          = next_arrival_id_++;
    a.stamp       = rclcpp::Time(msg->header.stamp);
    a.msg         = *msg;
    a.arrival_sec = nowWallSec();
    n_input_received_++;
    input_arrivals_.push_back(std::move(a));
    tryProcessFrame();
}

void EvaluationNode::groundCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    Timed<sensor_msgs::msg::PointCloud2> t;
    t.msg         = *msg;
    t.arrival_sec = nowWallSec();
    ground_buf_[rclcpp::Time(msg->header.stamp)] = std::move(t);
    tryProcessFrame();
}

void EvaluationNode::obstacleCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    Timed<sensor_msgs::msg::PointCloud2> t;
    t.msg         = *msg;
    t.arrival_sec = nowWallSec();
    obstacle_buf_[rclcpp::Time(msg->header.stamp)] = std::move(t);
    tryProcessFrame();
}

void EvaluationNode::rawCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    Timed<sensor_msgs::msg::PointCloud2> t;
    t.msg         = *msg;
    t.arrival_sec = nowWallSec();
    raw_buf_[rclcpp::Time(msg->header.stamp)] = std::move(t);
    tryProcessFrame();
}

void EvaluationNode::markersCallback(const visualization_msgs::msg::MarkerArray::SharedPtr msg)
{
    // نکته: مارکر DELETEALL در نود پردازش stamp صفر دارد و معمولاً اول آرایه
    // است؛ جدیدترین stamp غیرصفر را انتخاب می‌کنیم.
    rclcpp::Time stamp(0, 0, RCL_ROS_TIME);
    for (const auto& mk : msg->markers) {
        const rclcpp::Time t(mk.header.stamp);
        if (t > stamp) stamp = t;
    }
    if (stamp.nanoseconds() == 0) return;

    Timed<visualization_msgs::msg::MarkerArray> t;
    t.msg         = *msg;
    t.arrival_sec = nowWallSec();
    markers_buf_[stamp] = std::move(t);
    tryProcessFrame();
}

void EvaluationNode::pipelineRuntimeCallback(const std_msgs::msg::Float64::SharedPtr msg)
{
    if (std::isfinite(msg->data) && msg->data >= 0.0) pipeline_ms_vec_.push_back(msg->data);
}

void EvaluationNode::segRuntimeCallback(const std_msgs::msg::Float64::SharedPtr msg)
{
    if (std::isfinite(msg->data) && msg->data >= 0.0) seg_rt_ms_vec_.push_back(msg->data);
}

template <typename MsgT>
const Timed<MsgT>* EvaluationNode::findByStamp(
    const std::map<rclcpp::Time, Timed<MsgT>>& buf,
    const rclcpp::Time& stamp,
    double tol) const
{
    // ۱) تطبیق دقیق stamp
    auto it = buf.find(stamp);
    if (it != buf.end()) return &it->second;

    // ۲) نزدیک‌ترین پیام در بازه tol
    auto ub = buf.lower_bound(stamp);
    const Timed<MsgT>* best = nullptr;
    double best_dt = tol;
    auto check = [&](typename std::map<rclcpp::Time, Timed<MsgT>>::const_iterator i) {
        if (i == buf.end()) return;
        const double dt = std::fabs((i->first - stamp).seconds());
        if (dt <= best_dt) { best_dt = dt; best = &i->second; }
    };
    check(ub);
    if (ub != buf.begin()) check(std::prev(ub));
    return best;
}

// ═══════════════════════════════════════════════════════════════════════════
//  همگام‌سازی و پردازش فریم
// ═══════════════════════════════════════════════════════════════════════════
void EvaluationNode::tryProcessFrame()
{
    if (!files_open_ || input_arrivals_.empty()) return;

    const rclcpp::Time newest = input_arrivals_.back().stamp;

    // پاک‌سازی بافر از پیام‌های قدیمی
    const rclcpp::Time cutoff = newest - rclcpp::Duration::from_seconds(kBufferKeepSec);
    while (!ground_buf_.empty()   && ground_buf_.begin()->first   < cutoff) ground_buf_.erase(ground_buf_.begin());
    while (!obstacle_buf_.empty() && obstacle_buf_.begin()->first < cutoff) obstacle_buf_.erase(obstacle_buf_.begin());
    while (!markers_buf_.empty()  && markers_buf_.begin()->first  < cutoff) markers_buf_.erase(markers_buf_.begin());
    while (!raw_buf_.empty()      && raw_buf_.begin()->first      < cutoff) raw_buf_.erase(raw_buf_.begin());

    // رسیدهای بسیار قدیمی که پردازش نشدند را حذف کن (مثلاً ground نرسید)
    while (!input_arrivals_.empty() &&
           input_arrivals_.front().stamp < cutoff) {
        processed_ids_.erase(input_arrivals_.front().id);
        input_arrivals_.erase(input_arrivals_.begin());
    }

    for (const auto& arrival : input_arrivals_) {
        if (processed_ids_.count(arrival.id)) continue;

        // dedup_by_stamp: در پخش --loop bag همان stamp دوباره می‌رسد؛
        // فقط اولین رخداد هر stamp شمرده می‌شود (آمار تکراری نمی‌شود)
        if (dedup_by_stamp_ && processed_stamps_.count(arrival.stamp.nanoseconds())) {
            processed_ids_.insert(arrival.id);
            n_dedup_skipped_++;
            continue;
        }

        const auto* g = findByStamp(ground_buf_,  arrival.stamp, sync_tol_);
        const auto* o = findByStamp(obstacle_buf_, arrival.stamp, sync_tol_);
        const auto* m = findByStamp(markers_buf_,  arrival.stamp, sync_tol_);
        const auto* r = raw_topic_.empty() ? nullptr
                      : findByStamp(raw_buf_, arrival.stamp, sync_tol_);
        // raw قبل از مارکر publish می‌شود؛ اگر فعال است صبر می‌کنیم
        if (!raw_topic_.empty() && !r) continue;

        // ground تقریباً همیشه منتشر می‌شود؛ اگر نبود صبر کن
        if (!g) continue;

        // مارکرها همیشه publish می‌شوند (حتی DELETEALL با stamp معتبر).
        // BUGFIX: باید صبر کرد تا مارکرها برسند — چون نود فیوژن مارکرها را
        // بعد از obstacle منتشر می‌کند وگرنه فریم قبل از رسیدن مارکرها
        // پردازش و تشخیص‌ها گم می‌شد (n_detections همیشه صفر می‌ماند).
        if (!m) continue;

        processed_ids_.insert(arrival.id);
        processed_stamps_.insert(arrival.stamp.nanoseconds());
        processFrame(arrival, g, o, m, r);
    }
}

void EvaluationNode::processFrame(
    const InputArrival& arrival,
    const Timed<sensor_msgs::msg::PointCloud2>* ground,
    const Timed<sensor_msgs::msg::PointCloud2>* obstacle,
    const Timed<visualization_msgs::msg::MarkerArray>* markers,
    const Timed<sensor_msgs::msg::PointCloud2>* raw)
{
    const rclcpp::Time stamp(arrival.msg.header.stamp);
    const double stamp_sec = stamp.seconds();

    // ── تبدیل به ابر PCL و شمارش نقاط ──────────────────────────────────────
    pcl::PointCloud<eval::PointT>::Ptr input(new pcl::PointCloud<eval::PointT>);
    pcl::PointCloud<eval::PointT>::Ptr pred_ground(new pcl::PointCloud<eval::PointT>);
    pcl::PointCloud<eval::PointT>::Ptr pred_obstacle(new pcl::PointCloud<eval::PointT>);
    pcl::fromROSMsg(arrival.msg, *input);
    pcl::fromROSMsg(ground->msg, *pred_ground);
    if (obstacle) pcl::fromROSMsg(obstacle->msg, *pred_obstacle);

    // BUGFIX (ghost detection): اگر ابر obstacle برای این stamp خالی است ولی
    // مارکر تشخیص دارد، آن مارکرها مربوط به پاس قبلی bag با stamp یکسان‌اند
    // (در --loop). نادیده گرفته می‌شوند وگرنه در آمار به‌صورت تشخیصِ شبح ظاهر
    // می‌شوند — همان الگوی n_obstacle=0 ولی n_detections=1 در داده‌های واقعی.
    const Timed<visualization_msgs::msg::MarkerArray>* markers_eff = markers;
    if (markers_eff && (!obstacle || pred_obstacle->empty()))
        markers_eff = nullptr;

    // ═══ A1: تطبیق مارکرها با سیلندرهای GT + شمارش FP ════════════════════
    std::vector<int> det_flags(gt_x_.size(), 0);
    int n_fp_clusters = 0, n_outside_roi = 0, n_matched = 0, n_ignored = 0;
    (void)n_ignored;
    double sum_match_range = 0.0, sum_match_err = 0.0;

    auto inSceneRoi = [&](double x, double y, double z) {
        return x >= fp_x_min_ && x <= fp_x_max_ &&
               y >= fp_y_min_ && y <= fp_y_max_ &&
               z >= fp_z_min_ && z <= fp_z_max_;
    };

    // ناحیهٔ ignore: جسم ثابت شناخته‌شده که هدف نیست؛ فقط اگر GT را نپوشاند
    auto ignDist = [&](double x, double y) {
        double d = 1e9;
        for (size_t i = 0; i < ign_x_.size(); ++i)
            d = std::min(d, std::hypot(x - ign_x_[i], y - ign_y_[i]));
        return d;
    };
    auto inIgnore = [&](double x, double y) { return ignDist(x, y) <= ign_radius_xy_; };

    std::vector<std::array<double,3>> marker_pos;   // موقعیت همه‌ی مارکرهای معتبر
    if (markers_eff) {
        for (const auto& mk : markers_eff->msg.markers) {
            if (mk.type != visualization_msgs::msg::Marker::CUBE ||
                mk.action != visualization_msgs::msg::Marker::ADD) continue;
            if (mk.ns.find("_ids") != std::string::npos) continue;

            const double mx = mk.pose.position.x;
            marker_pos.push_back({{mx, mk.pose.position.y, mk.pose.position.z}});
            const double my = mk.pose.position.y;
            const double mz = mk.pose.position.z;

            if (!inSceneRoi(mx, my, mz)) { n_outside_roi++; continue; }

            // نزدیک‌ترین جسم GT در صفحه xy
            int best = -1; double best_d = roi_radius_xy_;
            for (size_t i = 0; i < gt_x_.size(); ++i) {
                const double d = std::hypot(mx - gt_x_[i], my - gt_y_[i]);
                if (d < best_d) { best_d = d; best = static_cast<int>(i); }
            }
            // marker به مرکز ignore نزدیک‌تر از GT است → جسم ثابت، نه هدف
            if (inIgnore(mx, my) && ignDist(mx, my) < best_d) { n_ignored++; continue; }
            if (best >= 0 && mz >= roi_z_min_ && mz <= roi_z_max_) {
                det_flags[best] = 1;
                n_matched++;
                const double r_det = std::hypot(mx, my);
                const double r_gt  = std::hypot(gt_x_[best], gt_y_[best]);
                sum_match_range += r_det;
                sum_match_err   += std::fabs(
                    use_x_distance_ ? (mx - gt_x_[best]) : (r_det - r_gt));
            } else if (inIgnore(mx, my)) {
                n_ignored++;       // جسم ثابت غیرهدف — نه FP نه تشخیص
            } else {
                n_fp_clusters++;   // داخل ناحیه آزاد ولی روی هیچ جسم GT نیفتاد
            }
        }
    }

    // ═══ A3: شمارش raw FP points (قبل از کلاسترینگ) ════════════════════════
    long raw_fp_points = -1;
    if (raw) {
        pcl::PointCloud<eval::PointT>::Ptr rc(new pcl::PointCloud<eval::PointT>);
        pcl::fromROSMsg(raw->msg, *rc);
        raw_fp_points = 0;
        for (const auto& p : rc->points) {
            if (!inSceneRoi(p.x, p.y, p.z) || inIgnore(p.x, p.y)) continue;
            bool in_gt = false;
            for (size_t i = 0; i < gt_x_.size() && !in_gt; ++i) {
                if (std::hypot(p.x - gt_x_[i], p.y - gt_y_[i]) <= roi_radius_xy_ &&
                    p.z >= roi_z_min_ && p.z <= roi_z_max_) in_gt = true;
            }
            if (!in_gt) raw_fp_points++;
        }
    }

    // مارکرهای معتبر داخل صحنه = تطبیق‌یافته + FP
    const int n_detections = n_matched + n_fp_clusters;
    const int n_detected_obj = std::accumulate(det_flags.begin(), det_flags.end(), 0);

    frame_count_++;
    n_input_vec_.push_back(static_cast<long>(input->size()));
    n_ground_vec_.push_back(static_cast<long>(pred_ground->size()));
    n_obstacle_vec_.push_back(static_cast<long>(pred_obstacle->size()));
    det_count_vec_.push_back(n_detections);
    det_flags_vec_.push_back(det_flags);
    fp_cluster_vec_.push_back(n_fp_clusters);
    outside_roi_vec_.push_back(n_outside_roi);
    raw_fp_vec_.push_back(raw_fp_points);

    double det_mean_range = std::numeric_limits<double>::quiet_NaN();
    double range_err      = std::numeric_limits<double>::quiet_NaN();
    if (n_matched > 0) {
        det_mean_range = sum_match_range / n_matched;
        range_err      = sum_match_err   / n_matched;
        det_range_vec_.push_back(det_mean_range);
        range_err_vec_.push_back(range_err);
    }

    // ── CSV per-frame (ستون‌های قدیمی حفظ + A4) ────────────────────────────
    f_frames_ << std::fixed << std::setprecision(6)
              << stamp_sec << "," << input->size() << ","
              << pred_ground->size() << "," << pred_obstacle->size() << ","
              << n_detections;

    const double latency_ms = (ground->arrival_sec - arrival.arrival_sec) * 1000.0;
    if (latency_ms >= 0.0) {
        latency_ms_vec_.push_back(latency_ms);
    } else {
        latency_invalid_n_++;
    }
    // latency کامل: از رسیدن /fused_cloud تا رسیدن مارکرها (segmentation + clustering + OBB)
    const double e2e_ms = (markers->arrival_sec - arrival.arrival_sec) * 1000.0;
    if (e2e_ms >= 0.0) e2e_latency_ms_vec_.push_back(e2e_ms);
    f_frames_ << "," << std::setprecision(3) << latency_ms;
    if (distance_m_ != -1.0) f_frames_ << "," << distance_m_;
    else                       f_frames_ << ",";
    if (std::isfinite(det_mean_range))
        f_frames_ << "," << det_mean_range;
    else
        f_frames_ << ",";
    if (std::isfinite(range_err))
        f_frames_ << "," << range_err;
    else
        f_frames_ << ",";

    // ── A4: ستون‌های detection / FP / raw FP ─────────────────────────────
    f_frames_ << "," << gt_x_.size() << "," << n_detected_obj << ","
              << (static_cast<int>(gt_x_.size()) - n_detected_obj) << ","
              << n_fp_clusters << "," << n_outside_roi << ",";
    if (raw_fp_points >= 0) f_frames_ << raw_fp_points;
    for (size_t i = 0; i < det_flags.size(); ++i)
        f_frames_ << "," << det_flags[i];
    f_frames_ << "," << marker_pos.size();
    for (size_t i = 0; i < 3; ++i) {
        if (i < marker_pos.size())
            f_frames_ << "," << std::setprecision(3)
                      << marker_pos[i][0] << "," << marker_pos[i][1] << "," << marker_pos[i][2];
        else
            f_frames_ << ",,,";
    }
    f_frames_ << "\n";
    f_frames_.flush();

    f_timing_ << std::fixed << std::setprecision(6)
              << stamp_sec << "," << std::setprecision(3) << latency_ms << "\n";
}

// ═══════════════════════════════════════════════════════════════════════════
//  Summary نهایی (پس از توقف spin صدا زده می‌شود)
// ═══════════════════════════════════════════════════════════════════════════
void EvaluationNode::writeSummaryAndClose()
{
    if (!files_open_) return;

    const eval::TimingSummary t   = eval::summarizeTimings(latency_ms_vec_);
    const eval::TimingSummary srt = eval::summarizeTimings(seg_rt_ms_vec_);
    const eval::TimingSummary e2e = eval::summarizeTimings(e2e_latency_ms_vec_);
    const eval::TimingSummary tot = eval::summarizeTimings(pipeline_ms_vec_);

    auto meanLong = [](const std::vector<long>& v) -> double {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        double s = 0.0;
        for (long x : v) s += static_cast<double>(x);
        return s / v.size();
    };
    auto meanInt = [](const std::vector<int>& v) -> double {
        if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
        double s = 0.0;
        for (int x : v) s += static_cast<double>(x);
        return s / v.size();
    };

    // ═══ A4: نرخ کشف / FP / raw FP ════════════════════════════════════════
    std::vector<long> obj_hits(gt_x_.size(), 0);
    for (const auto& f : det_flags_vec_)
        for (size_t i = 0; i < f.size() && i < obj_hits.size(); ++i)
            obj_hits[i] += f[i];
    // مخرج: تعداد فریم‌های bag (expected_frames)، وگرنه فریم‌های ثبت‌شده
    const long denom_frames = std::max<long>(frame_count_, expected_frames_);
    long missed_total = 0;
    for (size_t i = 0; i < gt_x_.size(); ++i)
        missed_total += denom_frames - obj_hits[i];
    const double det_rate =
        (gt_x_.empty() || denom_frames == 0)
            ? std::numeric_limits<double>::quiet_NaN()
            : 100.0 * std::accumulate(obj_hits.begin(), obj_hits.end(), 0L) /
                  (static_cast<double>(gt_x_.size()) * denom_frames);

    // نرخ تشخیص فقط روی فریم‌های پردازش‌شده + پوشش فریم‌ها نسبت به bag
    const double det_rate_processed =
        (gt_x_.empty() || frame_count_ == 0)
            ? std::numeric_limits<double>::quiet_NaN()
            : 100.0 * std::accumulate(obj_hits.begin(), obj_hits.end(), 0L) /
                  (static_cast<double>(gt_x_.size()) * frame_count_);
    const double frame_coverage =
        denom_frames == 0 ? std::numeric_limits<double>::quiet_NaN()
                          : 100.0 * frame_count_ / denom_frames;

    long frames_with_fp = 0;
    for (int fp : fp_cluster_vec_) if (fp > 0) frames_with_fp++;
    const double fp_frame_pct = (frame_count_ == 0)
        ? std::numeric_limits<double>::quiet_NaN()
        : 100.0 * frames_with_fp / frame_count_;
    const double mean_fp_clusters = meanInt(fp_cluster_vec_);

    double mean_raw_fp = std::numeric_limits<double>::quiet_NaN();
    long   max_raw_fp  = 0;
    {
        double s2 = 0.0; long n = 0;
        for (long v : raw_fp_vec_) if (v >= 0) {
            s2 += v; if (v > max_raw_fp) max_raw_fp = v; n++;
        }
        if (n > 0) mean_raw_fp = s2 / n;
    }

    std::ostringstream s;
    s << "experiment_id: " << experiment_id_ << "\n"
      << "algorithm: " << (algorithm_.empty() ? "-" : algorithm_) << "\n"
      << "frames: " << frame_count_ << "\n"
      << "input_msgs_received:  " << n_input_received_ << "\n"
      << "dedup_skipped:        " << n_dedup_skipped_ << "\n"
      << "expected_frames:      " << expected_frames_ << "  (0 = not set)\n"
      << "\n[Frame statistics]\n"
      << std::fixed << std::setprecision(2)
      << "mean_input_points:    " << meanLong(n_input_vec_) << "\n"
      << "mean_ground_points:   " << meanLong(n_ground_vec_) << "\n"
      << "mean_obstacle_points: " << meanLong(n_obstacle_vec_) << "\n"
      << "mean_detections:      " << meanInt(det_count_vec_) << "\n"
      << "\n[Detection / False Positives (A1, A4)]\n"
      << std::setprecision(2)
      << "gt_objects:            " << gt_x_.size();
    for (size_t i = 0; i < gt_x_.size(); ++i)
        s << "  obj" << i << "=(" << gt_x_[i] << "," << gt_y_[i] << ")";
    s << "\n"
      << "roi:                   r=" << roi_radius_xy_
      << " m, z in [" << roi_z_min_ << ", " << roi_z_max_ << "]\n"
      << "fp_scene_roi:          x[" << fp_x_min_ << "," << fp_x_max_ << "] y["
      << fp_y_min_ << "," << fp_y_max_ << "] z[" << fp_z_min_ << "," << fp_z_max_ << "]\n"
      << "detection_rate_%:      " << det_rate << "   (denominator = bag frames if expected_frames set)\n"
      << "detection_rate_processed_%: " << det_rate_processed << "   (only processed frames)\n"
      << "frame_coverage_%:      " << frame_coverage << "\n";
    for (size_t i = 0; i < obj_hits.size(); ++i)
        s << "  obj" << i << ": " << obj_hits[i] << " / " << denom_frames
          << "  (" << (100.0 * obj_hits[i] / std::max(1L, denom_frames)) << " %)\n";
    s << "missed_frames:         " << missed_total << "\n"
      << std::setprecision(2)
      << "frames_with_fp_%:      " << fp_frame_pct << "\n"
      << "mean_fp_clusters:      " << mean_fp_clusters << "\n"
      << "mean_raw_fp_points:    " << mean_raw_fp << "\n"
      << "max_raw_fp_points:     " << max_raw_fp << "\n"
      << "\n[Distance evaluation]\n"
      << std::setprecision(3)
      << "nominal_distance_m:    " << (distance_m_ != -1.0 ? std::to_string(distance_m_) : std::string("-")) << "\n"
      << (use_x_distance_ ? "mean_det_x_m:          " : "mean_det_range_m:      ")
      << eval::meanOf(det_range_vec_) << "\n"
      << (use_x_distance_ ? "mean_abs_x_err_m:      " : "mean_abs_range_err_m:  ")
      << eval::meanOf(range_err_vec_) << "\n"
      << "frames_with_detection: " << det_range_vec_.size() << " / " << frame_count_ << "\n"
      << "\n[Runtime / pipeline latency]\n"
      << std::setprecision(3)
      << "n:      " << t.n
      << "  (invalid: " << latency_invalid_n_ << ")\n"
      << "mean:   " << t.mean   << " ms\n"
      << "median: " << t.median << " ms\n"
      << "p95:    " << t.p95    << " ms\n"
      << "p99:    " << t.p99    << " ms\n"
      << "max:    " << t.max_v  << " ms\n"
      << "\n[Total processing time: cycle start -> markers (preprocess + segmentation + detection)]\n"
      << "n:      " << tot.n << "\n"
      << "mean:   " << tot.mean   << " ms\n"
      << "median: " << tot.median << " ms\n"
      << "p95:    " << tot.p95    << " ms\n"
      << "p99:    " << tot.p99    << " ms\n"
      << "max:    " << tot.max_v  << " ms\n"
      << "\n[End-to-end latency: fused_cloud -> markers]\n"
      << "n:      " << e2e.n << "\n"
      << "mean:   " << e2e.mean   << " ms\n"
      << "median: " << e2e.median << " ms\n"
      << "p95:    " << e2e.p95    << " ms\n"
      << "max:    " << e2e.max_v  << " ms\n"
      << "\n[Segmentation runtime (in-node, protocol §11)]\n"
      << "n:      " << srt.n << "\n"
      << "mean:   " << srt.mean   << " ms\n"
      << "median: " << srt.median << " ms\n"
      << "p95:    " << srt.p95    << " ms\n"
      << "p99:    " << srt.p99    << " ms\n"
      << "max:    " << srt.max_v  << " ms\n";

    const std::string summary_path = exp_dir_ + "/summary.txt";
    std::ofstream summary_file(summary_path);
    summary_file << s.str();
    summary_file.close();

    // ── ردیف جامع نتایج (جدول اصلی) ────────────────────────────────────────
    if (f_summary_.is_open()) {
        if (!table_header_written_) {
            f_summary_ << "experiment_id,algorithm,sensor,scenario,distance_m,frames,"
                          "mean_input_points,mean_ground_points,mean_obstacle_points,"
                          "mean_detections,mean_det_range_m,mean_abs_range_err_m,"
                          "latency_mean_ms,latency_median_ms,latency_p95_ms,"
                          "latency_p99_ms,latency_max_ms,"
                          "seg_rt_mean_ms,seg_rt_median_ms,seg_rt_p95_ms,"
                          "seg_rt_p99_ms,seg_rt_max_ms,"
                          "n_gt_objects,detection_rate_pct,frames_with_fp_pct,"
                          "mean_fp_clusters,mean_raw_fp_points,max_raw_fp_points\n";
            table_header_written_ = true;
        }
        f_summary_ << std::fixed << std::setprecision(4)
                   << experiment_id_ << "," << algorithm_ << ","
                   << sensor_ << "," << scenario_ << ",";
        if (distance_m_ != -1.0) f_summary_ << distance_m_;
        f_summary_ << "," << frame_count_ << ","
                   << std::setprecision(2)
                   << meanLong(n_input_vec_) << ","
                   << meanLong(n_ground_vec_) << ","
                   << meanLong(n_obstacle_vec_) << ","
                   << meanInt(det_count_vec_) << ","
                   << eval::meanOf(det_range_vec_) << ","
                   << eval::meanOf(range_err_vec_) << ",";
        if (std::isnan(t.mean)) f_summary_ << ",,,,,";
        else
            f_summary_ << std::setprecision(3)
                       << t.mean << "," << t.median << "," << t.p95 << ","
                       << t.p99 << "," << t.max_v;
        if (std::isnan(srt.mean)) f_summary_ << ",,,,,";
        else
            f_summary_ << "," << srt.mean << "," << srt.median << ","
                       << srt.p95 << "," << srt.p99 << "," << srt.max_v;
        // ── A4: ستون‌های detection / FP / raw FP ──────────────────────────
        f_summary_ << "," << gt_x_.size() << ","
                   << std::setprecision(2) << det_rate << ","
                   << fp_frame_pct << ","
                   << mean_fp_clusters << ","
                   << mean_raw_fp << "," << max_raw_fp << "\n";
        f_summary_.flush();
    }

    RCLCPP_INFO(get_logger(), "[EVAL] خلاصه آزمایش %s:\n%s",
        experiment_id_.c_str(), s.str().c_str());
}

// ═══════════════════════════════════════════════════════════════════════════
//  main
// ═══════════════════════════════════════════════════════════════════════════
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    // summary باید پس از توقف spin نوشته شود
    auto node = std::make_shared<EvaluationNode>();
    rclcpp::spin(node);

    node->writeSummaryAndClose();

    rclcpp::shutdown();
    return 0;
}
