#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <visualization/local_display.hpp>
#include <visualization/visualization.hpp>

#if defined(ENABLE_OCCUPANCY)
#include <visualization/occupancy_view.hpp>
#endif

namespace visualization
{
LocalDisplay::LocalDisplay(bool show_window, bool pip_window, int pip_width, int pip_height,
                           int pip_x, int pip_y, int pip_fps)
  : show_window_(show_window),
    pip_window_(pip_window),
    pip_width_(pip_width),
    pip_height_(pip_height),
    pip_x_(pip_x),
    pip_y_(pip_y),
    pip_interval_ms_(1000 / std::max(1, pip_fps))
{
  if (show_window_) {
    cv::namedWindow("VisionPilot", cv::WINDOW_NORMAL);
    if (pip_window_) {
      cv::resizeWindow("VisionPilot", pip_width_, pip_height_);
      cv::moveWindow("VisionPilot", pip_x_, pip_y_);
      // Supported by common X11 HighGUI backends. Backends that do not expose
      // this property ignore it; the user can still raise the named window.
      cv::setWindowProperty("VisionPilot", cv::WND_PROP_TOPMOST, 1);
    }
  }
}

LocalDisplay::~LocalDisplay()
{
  cv::destroyAllWindows();
}

void LocalDisplay::set_aux_frame(const cv::Mat & aux)
{
  if (aux.empty()) {
    aux_frame_.release();
    return;
  }
  aux.copyTo(aux_frame_);
}

bool LocalDisplay::render_frame(const cv::Mat & display_frame)
{
  if (!show_window_) return true;

  if (pip_window_) {
    const auto now = std::chrono::steady_clock::now();
    if (last_pip_render_ != std::chrono::steady_clock::time_point{} &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_pip_render_).count() <
          pip_interval_ms_) {
      return true;
    }
    cv::Mat pip_frame;
    cv::resize(display_frame, pip_frame, cv::Size(pip_width_, pip_height_), 0.0, 0.0,
               cv::INTER_AREA);
    cv::imshow("VisionPilot", pip_frame);
    cv::moveWindow("VisionPilot", pip_x_, pip_y_);
    cv::waitKey(1);
    last_pip_render_ = now;
    return true;
  }

  constexpr int kOriginX = 40;
  constexpr int kOriginY = 40;
  constexpr int kGap = 8;

  cv::Mat occ_show;
  if (!aux_frame_.empty()) {
    if (aux_frame_.rows != display_frame.rows && aux_frame_.rows > 0) {
      const double s =
        static_cast<double>(display_frame.rows) / static_cast<double>(aux_frame_.rows);
      cv::resize(aux_frame_, occ_show, cv::Size(), s, s, cv::INTER_AREA);
    } else {
      occ_show = aux_frame_;
    }
  }

  cv::resizeWindow("VisionPilot", display_frame.cols, display_frame.rows);
  cv::imshow("VisionPilot", display_frame);

  if (!occ_show.empty()) {
    if (!aux_window_ready_) {
      cv::namedWindow("Occupancy", cv::WINDOW_NORMAL);
#if defined(ENABLE_OCCUPANCY)
      cv::setMouseCallback("Occupancy", occupancy::on_mouse, nullptr);
#endif
      aux_window_ready_ = true;
      layout_done_ = false;
    }

    cv::resizeWindow("Occupancy", occ_show.cols, occ_show.rows);
    cv::imshow("Occupancy", occ_show);

    const bool size_changed = display_frame.cols != last_main_w_ ||
                              display_frame.rows != last_main_h_ || occ_show.cols != last_aux_w_ ||
                              occ_show.rows != last_aux_h_;

    if (!layout_done_ || size_changed) {
      cv::moveWindow("VisionPilot", kOriginX, kOriginY);
      cv::moveWindow("Occupancy", kOriginX + display_frame.cols + kGap, kOriginY);
      layout_done_ = true;
      last_main_w_ = display_frame.cols;
      last_main_h_ = display_frame.rows;
      last_aux_w_ = occ_show.cols;
      last_aux_h_ = occ_show.rows;
    }
  }

  const int key = cv::waitKey(1);
#if defined(ENABLE_OCCUPANCY)
  if (key >= 0) occupancy::on_key(key);
#else
  (void)key;
#endif
  return true;
}

bool LocalDisplay::stop()
{
  cv::destroyAllWindows();
  aux_window_ready_ = false;
  layout_done_ = false;
  return true;
}
}  // namespace visualization
