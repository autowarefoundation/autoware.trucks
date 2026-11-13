#ifndef VISUALIZATION__LOCAL_DISPLAY_HPP_
#define VISUALIZATION__LOCAL_DISPLAY_HPP_
#include <opencv2/core/mat.hpp>
#include <chrono>
#include <visualization/visual_interface.hpp>

namespace visualization
{
class LocalDisplay : public VisualInterface
{
public:
  // show_window == false runs headless: no OpenCV window is created and
  // render_frame() becomes a no-op. This keeps VisionPilot usable in
  // environments without a display (e.g. containers, CI).
  LocalDisplay(bool show_window = true, bool pip_window = false, int pip_width = 640,
               int pip_height = 400, int pip_x = 1256, int pip_y = 24, int pip_fps = 15);
  ~LocalDisplay();

  bool render_frame(const cv::Mat & display_frame) override;
  void set_aux_frame(const cv::Mat & aux) override;
  bool stop() override;

private:
  bool show_window_;
  bool pip_window_;
  int pip_width_;
  int pip_height_;
  int pip_x_;
  int pip_y_;
  int pip_interval_ms_;
  std::chrono::steady_clock::time_point last_pip_render_{};
  cv::Mat aux_frame_;
  bool aux_window_ready_ = false;
  bool layout_done_ = false;
  int last_main_w_ = 0;
  int last_main_h_ = 0;
  int last_aux_w_ = 0;
  int last_aux_h_ = 0;
};
}  // namespace visualization

#endif  // VISUALIZATION__LOCAL_DISPLAY_HPP_
