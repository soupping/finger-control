#pragma once
// Board UTC clock: one SNTP sync per boot, freezing unix - monotonic offset.
#include <cstdint>

namespace board_clock {

// Start SNTP with cfg::NTP_SERVERS (idempotent).
void startNtp(uint32_t now_ms);

// Poll SNTP state; returns true once on the transition to a valid clock.
bool poll(uint32_t now_ms);

bool valid();
int64_t unixFromMonoUs(int64_t mono_us);
int64_t nowUnixUs();

}  // namespace board_clock
