#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

#include "imu_guard.h"

int main() {
  using R = ImuGuard::Result;
  ImuGuard guard;

  // Normal 1 g stationary sample (in m/s^2) must be accepted.
  const float one_g[3] = {0.0f, 0.0f, cfg::IMU_G_MPS2};
  assert(guard.observe(true, one_g) == R::Accept);
  assert(guard.streak() == 0);

  // Realistic motion inside 0.5..1.5 g must be accepted.
  const float mild_hi[3] = {0.0f, 1.4f * cfg::IMU_G_MPS2, 0.0f};
  const float mild_lo[3] = {0.6f * cfg::IMU_G_MPS2, 0.0f, 0.0f};
  assert(guard.observe(true, mild_hi) == R::Accept);
  assert(guard.observe(true, mild_lo) == R::Accept);

  // Mid-band outlier (1.7 g, < 2 g) is dropped without tripping a bus reset.
  const float mid_hi[3] = {1.7f * cfg::IMU_G_MPS2, 0.0f, 0.0f};
  assert(guard.observe(true, mid_hi) == R::Drop);
  assert(guard.observe(true, mid_hi) == R::Drop);
  assert(guard.streak() == 0);

  // Single >= 2 g spike is dropped; a normal sample clears the streak.
  const float two_g[3] = {2.0f * cfg::IMU_G_MPS2, 0.0f, 0.0f};
  assert(guard.observe(true, two_g) == R::Drop);
  assert(guard.streak() == 1);
  assert(guard.observe(true, one_g) == R::Accept);
  assert(guard.streak() == 0);

  // Two consecutive >= 2 g samples trip a bus reset and clear the streak.
  assert(guard.observe(true, two_g) == R::Drop);
  assert(guard.observe(true, two_g) == R::Reset);
  assert(guard.streak() == 0);

  // Stuck-zero (<= 0.25 g) twice in a row also trips a bus reset.
  const float zero[3] = {0.0f, 0.0f, 0.0f};
  assert(guard.observe(true, zero) == R::Drop);
  assert(guard.observe(true, zero) == R::Reset);

  // Non-finite values twice in a row trip a bus reset.
  const float nan_vec[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
  assert(guard.observe(true, nan_vec) == R::Drop);
  assert(guard.observe(true, nan_vec) == R::Reset);

  // Read failure clears severe streak and returns Drop.
  assert(guard.observe(true, two_g) == R::Drop);
  assert(guard.observe(false, two_g) == R::Drop);
  assert(guard.streak() == 0);
  assert(guard.observe(true, two_g) == R::Drop);

  std::printf("test_imu_guard: all assertions passed\n");
  return 0;
}
