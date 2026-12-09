#include "obstacle_detection.hpp"
#include <numeric>

// ============================================================
//  eps تطبیقی: رشد خطی با فاصله + سقف
// ============================================================
double ObstacleDetector::epsForRange(double range) const
{
    const double eps = params.cluster_eps_near + params.cluster_eps_slope * range;
    return std::min(eps, params.cluster_eps_max);
}

// کپی نقاط کلاستر در ساختار دیباگ (برای لاگ/انتشار)
static void fillDebugPts(ClusterDebugInfo& info,
                         const pcl::PointCloud<PointT>::Ptr& cloud,
                         const std::vector<int>& indices)
{
    info.pts.reserve(indices.size());
    for (int i : indices)
        info.pts.push_back(cloud->points[i]);
}

// ============================================================
//  ۱. فیلتر چگالی پلاری — حذف نویز پراکنده دوربین عمق
//
//  ایده: نویز دوربین عمق در فضای پلاری (r, θ) پراکنده و گپ‌دار است
//  ولی مانع واقعی در سلول‌های مجاور چگالیت دارد. هر نقطه فقط اگر
//  در همسایگی 3×3 سلول پلاری خود حداقل polar_min_points نقطه داشته
//  باشد نگه داشته می‌شود.
// ============================================================
pcl::PointCloud<PointT>::Ptr ObstacleDetector::polarDensityFilter(
    const pcl::PointCloud<PointT>::Ptr& cloud)
{
    auto out = std::make_shared<pcl::PointCloud<PointT>>();
    if (!cloud || cloud->empty()) return out;

    const double dr     = std::max(1e-3, params.polar_radial_bin);
    const double dt_deg = std::max(0.1,  params.polar_angular_bin);
    const int n_theta   = static_cast<int>(std::ceil(360.0 / dt_deg));

    // ── ساخت هیستوگرام پلاری ─────────────────────────────────────────────
    std::unordered_map<long long, int> bin_count;
    bin_count.reserve(cloud->size() / 2 + 1);

    auto binOf = [&](const PointT& p, int& ri, int& ti) -> bool {
        double r = std::hypot(p.x, p.y);
        if (r < params.min_range) return false;
        ri = static_cast<int>(std::floor(r / dr));
        double deg = std::atan2(static_cast<double>(p.y), static_cast<double>(p.x)) * 180.0 / M_PI;
        if (deg < 0.0) deg += 360.0;
        ti = static_cast<int>(std::floor(deg / dt_deg)) % n_theta;
        return true;
    };

    const int N = static_cast<int>(cloud->size());
    std::vector<int> ris(N, -1), tis(N, -1);
    for (int i = 0; i < N; ++i)
    {
        if (!binOf(cloud->points[i], ris[i], tis[i])) continue;
        long long key = (static_cast<long long>(ris[i]) << 21) ^ tis[i];
        bin_count[key]++;
    }

    // ── فیلتر کردن ────────────────────────────────────────────────────────
    out->reserve(cloud->size());
    for (int i = 0; i < N; ++i)
    {
        if (ris[i] < 0) continue;  // نزدیک‌تر از min_range → حذف
        int count = 0;
        for (int a = -1; a <= 1; ++a)
        {
            int rr = ris[i] + a;
            if (rr < 0) continue;
            for (int b = -1; b <= 1; ++b)
            {
                int tt = (tis[i] + b + n_theta) % n_theta;
                long long key = (static_cast<long long>(rr) << 21) ^ tt;
                auto it = bin_count.find(key);
                if (it != bin_count.end()) count += it->second;
            }
        }
        // v2: آستانهٔ چگالی وابسته به فاصله — نقاط دور (مانع کم‌نقطه) راحت‌تر عبور می‌کنند
        const double r_i = std::hypot(static_cast<double>(cloud->points[i].x),
                                      static_cast<double>(cloud->points[i].y));
        const int thr = (r_i >= params.polar_far_range)
                            ? std::max(1, params.polar_min_points_far)
                            : params.polar_min_points;
        if (count >= thr)
            out->points.push_back(cloud->points[i]);
    }

    out->width  = out->points.size();
    out->height = 1;
    return out;
}

// ============================================================
//  ۲. Adaptive Euclidean Clustering (BFS + kd-tree)
//
//  هر نقطه با شعاع eps(r) خودش همسایه‌ها را جمع می‌کند:
//      eps(r) = min(eps_max, eps_near + slope * r)
//
//  اگر size_rejects داده شود، کلاسترهای ردشده در گیت اندازه با
//  دلیل دقیق (TOO_FEW_POINTS / TOO_MANY_POINTS) در آن ثبت می‌شوند.
// ============================================================
std::vector<std::vector<int>> ObstacleDetector::adaptiveClustering(
    const pcl::PointCloud<PointT>::Ptr& cloud,
    std::vector<ClusterDebugInfo>* size_rejects)
{
    std::vector<std::vector<int>> clusters;
    if (!cloud || cloud->empty()) return clusters;

    if (!tree_) tree_.reset(new pcl::search::KdTree<PointT>);
    tree_->setInputCloud(cloud);

    const int N = static_cast<int>(cloud->size());
    std::vector<char> visited(N, 0);
    std::vector<int>   search_idx;
    std::vector<float> search_dist;

    for (int seed = 0; seed < N; ++seed)
    {
        if (visited[seed]) continue;

        std::vector<int> cluster;
        std::vector<int> queue(1, seed);
        visited[seed] = 1;

        while (!queue.empty())
        {
            int cur = queue.back();
            queue.pop_back();
            cluster.push_back(cur);

            const PointT& cp = cloud->points[cur];
            const double  cr = std::hypot(cp.x, cp.y);
            const double  ce = params.adaptive_clustering
                                   ? epsForRange(cr)
                                   : params.cluster_eps_fixed;

            int found = tree_->radiusSearch(cp, ce, search_idx, search_dist);
            for (int k = 0; k < found; ++k)
            {
                int j = search_idx[k];
                if (!visited[j]) { visited[j] = 1; queue.push_back(j); }
            }
        }

        // ── گیت اندازه + فاصله ────────────────────────────────────────────
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*cloud, cluster, centroid);
        const double range = std::hypot(centroid[0], centroid[1]);

        bool keep = cluster.size() >= static_cast<size_t>(params.min_cluster_size);
        if (!keep && range > params.far_range &&
            cluster.size() >= static_cast<size_t>(params.far_min_cluster_size))
            keep = true;  // مانع دور با نقاط کم
        if (params.max_cluster_size > 0 &&
            cluster.size() > static_cast<size_t>(params.max_cluster_size))
            keep = false; // کلاستر غول‌پیکر = دیوار/سقف

        if (keep) {
            clusters.push_back(std::move(cluster));
        } else if (size_rejects) {
            ClusterDebugInfo info;
            info.point_count = static_cast<int>(cluster.size());
            info.range       = range;
            info.reason      = (params.max_cluster_size > 0 &&
                                cluster.size() > static_cast<size_t>(params.max_cluster_size))
                                   ? RejectReason::TOO_MANY_POINTS
                                   : RejectReason::TOO_FEW_POINTS;
            fillDebugPts(info, cloud, cluster);
            size_rejects->push_back(std::move(info));
        }
    }

    return clusters;
}

// ============================================================
//  ۳. محاسبه OBB با PCA + تراز محور z با جاذبه
// ============================================================
bool ObstacleDetector::computeOBB(const pcl::PointCloud<PointT>::Ptr& cloud,
                                  const std::vector<int>& indices,
                                  OrientedBox& box)
{
    const size_t n = indices.size();
    if (n < 3) return false;

    // مرکز
    Eigen::Vector3f mean = Eigen::Vector3f::Zero();
    for (int idx : indices)
        mean += Eigen::Vector3f(cloud->points[idx].x,
                                cloud->points[idx].y,
                                cloud->points[idx].z);
    mean /= static_cast<float>(n);

    // کوواریانس
    Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
    for (int idx : indices)
    {
        Eigen::Vector3f v = Eigen::Vector3f(cloud->points[idx].x,
                                            cloud->points[idx].y,
                                            cloud->points[idx].z) - mean;
        cov += v * v.transpose();
    }
    cov /= static_cast<float>(n);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> es(cov);
    if (es.info() != Eigen::Success) return false;
    const Eigen::Matrix3f& V = es.eigenvectors();  // ستون‌ها صعودی اند

    // انتخاب محوری که بیشترین |z| را دارد به‌عنوان محور عمودی
    int zcol = 0;
    float best = -1.0f;
    for (int k = 0; k < 3; ++k)
    {
        float az = std::fabs(V(2, k));
        if (az > best) { best = az; zcol = k; }
    }
    Eigen::Vector3f zax = V.col(zcol);
    if (zax.z() < 0.0f) zax = -zax;

    // ساخت قاب راست‌گرد با محور عمودی تراز با جاذبه
    Eigen::Vector3f xax = Eigen::Vector3f::UnitZ().cross(zax);
    if (xax.norm() < 1e-4f) xax = Eigen::Vector3f::UnitX();
    xax.normalize();
    Eigen::Vector3f yax = zax.cross(xax).normalized();

    Eigen::Matrix3f R;
    R.col(0) = xax;  R.col(1) = yax;  R.col(2) = zax;

    // پروجکت روی محورها و یافتن min/max
    Eigen::Vector3f mn =  Eigen::Vector3f::Constant( std::numeric_limits<float>::max());
    Eigen::Vector3f mx =  Eigen::Vector3f::Constant(-std::numeric_limits<float>::max());
    for (int idx : indices)
    {
        Eigen::Vector3f q = R.transpose() *
            (Eigen::Vector3f(cloud->points[idx].x,
                             cloud->points[idx].y,
                             cloud->points[idx].z) - mean);
        mn = mn.cwiseMin(q);
        mx = mx.cwiseMax(q);
    }

    box.dimensions = (mx - mn).cwiseMax(0.02f);
    box.center     = mean + R * (0.5f * (mx + mn));
    box.axes       = R;
    // مقادیر ویژه به ترتیب نزولی (λ1 ≥ λ2 ≥ λ3) — برای تشخیص شکل
    box.eigenvalues = Eigen::Vector3f(es.eigenvalues()(2),
                                      es.eigenvalues()(1),
                                      es.eigenvalues()(0));
    box.point_count = static_cast<int>(n);
    box.range      = std::hypot(box.center.x(), box.center.y());
    return true;
}

// ============================================================
//  ۳.۵ تشخیص شکل: صفحه چوبی (BOARD) یا جعبه (BOX)
//
//  λ1 ≥ λ2 ≥ λ3  (واریانس روی محورهای اصلی PCA):
//    planarity = (λ2 - λ3) / λ1    → نزدیک ۱ یعنی «صفحه»
//  صفحه: planarity بالا + ضخامت (کوچک‌ترین بعد) کم + مساحت وجه کافی
//  جعبه: هر سه بعد در بازه مجاز (نه صفحه نخست باشد)
// ============================================================
void ObstacleDetector::classifyShape(OrientedBox& box) const
{
    box.shape_class = ShapeClass::UNKNOWN;

    const float l1 = box.eigenvalues.x();
    const float l2 = box.eigenvalues.y();
    const float l3 = box.eigenvalues.z();
    if (l1 <= 0.0f) return;

    const double planarity = static_cast<double>((l2 - l3) / l1);

    double d[3] = { static_cast<double>(box.dimensions.x()),
                    static_cast<double>(box.dimensions.y()),
                    static_cast<double>(box.dimensions.z()) };
    std::sort(d, d + 3, std::greater<double>());
    const double dmax     = d[0];
    const double thickness = d[2];
    const double face_area = d[0] * d[1];   // مساحت بزرگ‌ترین وجه

    // ── صفحه/تخته ─────────────────────────────────────────────────────────
    if (planarity >= params.board_planarity_min &&
        thickness  <= params.board_thickness_max &&
        face_area  >= params.board_min_area)
    {
        box.shape_class = ShapeClass::BOARD;
        return;
    }

    // ── جعبه‌مانند ─────────────────────────────────────────────────────────
    if (thickness >= params.box_min_dim && dmax <= params.box_max_dim)
        box.shape_class = ShapeClass::BOX;
}

// ============================================================
//  ۴+۵. فیلتر ابعادی + ردیابی زمانی
//
//  هر کلاستر با دلیل دقیق قبول/رد در debug_info_ ثبت می‌شود تا
//  علت گم شدن مانع در هر فریم قابل ردیابی باشد (لاگ [DEBUG] در نود).
// ============================================================
std::vector<TrackedObstacle> ObstacleDetector::detect(
    const pcl::PointCloud<PointT>::Ptr& obstacle_cloud,
    double dt)
{
    debug_info_.clear();
    last_filtered_cloud_.reset();
    polar_in_  = obstacle_cloud ? static_cast<int>(obstacle_cloud->size()) : 0;
    polar_out_ = 0;

    if (!obstacle_cloud || obstacle_cloud->empty()) {
        resetTracks();
        return {};
    }

    // ── فیلتر پلاری ───────────────────────────────────────────────────────
    pcl::PointCloud<PointT>::Ptr cloud = params.use_polar_filter
        ? polarDensityFilter(obstacle_cloud)
        : obstacle_cloud;
    polar_out_ = static_cast<int>(cloud->size());
    last_filtered_cloud_ = cloud;

    if (cloud->empty()) {
        resetTracks();
        return {};
    }

    // ── کلاسترینگ تطبیقی (کلاسترهای ردشده در گیت اندازه هم ثبت می‌شوند) ───
    auto clusters = adaptiveClustering(cloud, &debug_info_);

    // ── OBB + فیلتر ابعادی ────────────────────────────────────────────────
    std::vector<OrientedBox> boxes;
    boxes.reserve(clusters.size());
    for (const auto& c : clusters)
    {
        ClusterDebugInfo info;
        info.point_count = static_cast<int>(c.size());

        OrientedBox b;
        if (!computeOBB(cloud, c, b)) {
            info.reason = RejectReason::OBB_FAILED;
            fillDebugPts(info, cloud, c);
            debug_info_.push_back(std::move(info));
            continue;
        }
        info.range = b.range;
        info.dx = b.dimensions.x();
        info.dy = b.dimensions.y();
        info.dz = b.dimensions.z();

        const double h_geom = b.dimensions.z();   // ضخامت عمودی نقاط دیده‌شده
        double h_floor = -1.0;                    // ارتفاع بالاترین نقطه از کف
        if (params.use_floor_height_gate) {
            if (has_floor_plane_) {
                Eigen::Vector4f plane = floor_plane_;
                if (plane[2] < 0.0f) plane = -plane;   // فاصلهٔ مثبت = بالای کف
                float max_dist = -std::numeric_limits<float>::max();
                for (int idx : c) {
                    const auto& p = cloud->points[idx];
                    const float dist = plane[0]*p.x + plane[1]*p.y +
                                       plane[2]*p.z + plane[3];
                    if (dist > max_dist) max_dist = dist;
                }
                h_floor = max_dist;
            } else {
                float max_z = -std::numeric_limits<float>::max();
                for (int idx : c)
                    max_z = std::max(max_z, cloud->points[idx].z);
                h_floor = max_z - params.floor_z;
            }
        }
        info.h_floor = h_floor;

        // برای ابزار/جسم مسطح، نقاط زمین‌نشکن زیر جسم حذف شده‌اند و OBB فقط
        // ضخامت لایه بازمانده را می‌دهد؛ پس معیار درست «ارتفاع بالاترین نقطه
        // از کف» است. برای جسم معمولی هم این مقدار همان ارتفاع واقعی را می‌دهد.
        const double h  = (params.use_floor_height_gate && h_floor > -1.0)
                          ? h_floor
                          : h_geom;
        const double dx = b.dimensions.x();
        const double dy = b.dimensions.y();
        const double w  = std::max(dx, dy);           // عرض بزرگ‌ترین بعد افقی
        const double wmin = std::min(dx, dy);         // عرض کوچک‌ترین بعد افقی
        const double vol  = static_cast<double>(b.dimensions.prod());

        // حداقل ارتفاع تطبیقی با فاصله: نویز عمقی و چگالی لیدار با فاصله
        // رشد می‌کنند، پس آستانه هم باید رشد کند — نزدیک: اجسام کوتاه (ابزار)
        // دیده شوند؛ دور: نویز کف به‌عنوان مانع قلمداد نشود.
        double min_h = params.min_obstacle_height;
        if (params.min_obstacle_height_far > 0.0 && params.height_far_range > 0.0) {
            const double t = std::min(1.0, std::max(0.0, b.range / params.height_far_range));
            min_h = params.min_obstacle_height +
                    (params.min_obstacle_height_far - params.min_obstacle_height) * t;
        }

        // گیت‌های ابعادی — اولین گیتی که رد کند به‌عنوان دلیل ثبت می‌شود
        RejectReason reason = RejectReason::NONE;
        if      (h < min_h)                        reason = RejectReason::TOO_SHORT;
        else if (h > params.max_obstacle_height)   reason = RejectReason::TOO_TALL;
        else if (w > params.max_obstacle_width)    reason = RejectReason::TOO_WIDE;
        else if (vol > params.max_obstacle_volume) reason = RejectReason::TOO_BIG_VOLUME;
        // دیوار واقعی: پهن در هر دو جهت افقی + نسبت ارتفاع/عرض بالا
        else if (wmin > params.wall_min_width &&
                 w > 0.05 && h / w > params.wall_aspect_ratio)
            reason = RejectReason::WALL;

        // ── تشخیص شکل (صفحه چوبی / جعبه) ──────────────────────────────────
        if (reason == RejectReason::NONE && params.enable_shape_classification)
            classifyShape(b);

        // فیلتر «فقط صفحه‌ها» / «فقط جعبه‌ها»
        if (reason == RejectReason::NONE &&
            params.keep_boards_only && b.shape_class != ShapeClass::BOARD)
            reason = RejectReason::NOT_BOARD;
        if (reason == RejectReason::NONE &&
            params.keep_boxes_only && b.shape_class != ShapeClass::BOX)
            reason = RejectReason::NOT_BOX;

        info.reason = reason;
        fillDebugPts(info, cloud, c);
        debug_info_.push_back(std::move(info));

        if (reason == RejectReason::NONE)
            boxes.push_back(b);
    }

    // ── ردیابی ────────────────────────────────────────────────────────────
    if (!params.enable_tracking) {
        std::vector<TrackedObstacle> instant;
        instant.reserve(boxes.size());
        for (const auto& b : boxes) {
            TrackedObstacle t;
            t.id = next_id_++;
            t.box = b;
            t.age = 1;
            instant.push_back(t);
        }
        return instant;
    }

    auto tracks = updateTracks(boxes, dt);

    // تأیید زمانی: فقط ترک‌هایی که حداقل min_track_hits فریم متوالی دیده
    // شده‌اند منتشر می‌شوند. شبح‌نقطه‌ها و نویز segmentation فلیکر دارند و
    // از این گیت رد می‌شوند؛ اجسام واقعی (حتی کوچک/کوتاه) پایدارند.
    // نکته: tracks_ داخلی دست‌نخورده می‌ماند تا تطبیق فریم بعد ممکن شود.
    if (params.min_track_hits > 1) {
        std::vector<TrackedObstacle> confirmed;
        confirmed.reserve(tracks.size());
        for (const auto& tr : tracks)
            if (tr.age >= params.min_track_hits)
                confirmed.push_back(tr);
        return confirmed;
    }
    return tracks;
}

// ============================================================
//  ردیابی: تطبیق حریصانه نزدیک‌ترین مرکز + EMA سرعت
// ============================================================
std::vector<TrackedObstacle> ObstacleDetector::updateTracks(
    const std::vector<OrientedBox>& boxes, double dt)
{
    const size_t nt = tracks_.size();
    const size_t nb = boxes.size();
    std::vector<char> track_matched(nt, 0), box_matched(nb, 0);

    // ساخت کاندیدهای تطبیق و مرتب‌سازی بر اساس فاصله
    struct Cand { double d; size_t t, b; };
    std::vector<Cand> cands;
    for (size_t t = 0; t < nt; ++t)
    for (size_t b = 0; b < nb; ++b)
    {
        double dx = boxes[b].center.x() - tracks_[t].box.center.x();
        double dy = boxes[b].center.y() - tracks_[t].box.center.y();
        double d  = std::hypot(dx, dy);
        if (d < params.tracking_gate) cands.push_back({d, t, b});
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b){ return a.d < b.d; });

    // تطبیق حریصانه
    std::vector<Eigen::Vector2f> new_vel(nt, Eigen::Vector2f::Zero());
    std::vector<char> has_vel(nt, 0);
    for (const auto& c : cands)
    {
        if (track_matched[c.t] || box_matched[c.b]) continue;
        track_matched[c.t] = 1;
        box_matched[c.b]   = 1;

        auto& tr = tracks_[c.t];
        if (dt > 1e-4)
        {
            Eigen::Vector2f v((boxes[c.b].center.x() - tr.box.center.x()) / dt,
                              (boxes[c.b].center.y() - tr.box.center.y()) / dt);
            new_vel[c.t] = tr.velocity * 0.7f + v * 0.3f;  // EMA هموارسازی
            has_vel[c.t] = 1;
        }
        tr.box    = boxes[c.b];
        tr.age++;
        tr.missed = 0;
    }

    // آپدیت سرعت‌های تطبیق‌یافته
    for (size_t t = 0; t < nt; ++t)
        if (track_matched[t] && has_vel[t]) tracks_[t].velocity = new_vel[t];

    // کلاسترهای جدید → track تازه
    for (size_t b = 0; b < nb; ++b)
    {
        if (box_matched[b]) continue;
        TrackedObstacle tr;
        tr.id  = next_id_++;
        tr.box = boxes[b];
        tr.age = 1;
        tracks_.push_back(std::move(tr));
    }

    // حذف trackهای گم‌شده زیاد
    // BUGFIX: فقط trackهای «قدیمی» (i < nt) که در این فریم تطبیق نیافتند
    // missed می‌شوند. trackهای تازه‌ساخته‌شده (i >= nt) فقط همین حالا
    // دیده شده‌اند و نباید missed شمارش شوند. دسترسی به track_matched[i]
    // برای i >= nt بیرون از محدوده وکتور بود و در فریم اول کرش می‌زد.
    std::vector<TrackedObstacle> active;
    active.reserve(tracks_.size());
    for (size_t i = 0; i < tracks_.size(); ++i)
    {
        if (i < nt && !track_matched[i]) tracks_[i].missed++;
        if (tracks_[i].missed <= params.track_max_age)
            active.push_back(std::move(tracks_[i]));
    }
    tracks_.swap(active);

    return tracks_;
}

void ObstacleDetector::resetTracks()
{
    tracks_.clear();
    next_id_ = 1;
}
