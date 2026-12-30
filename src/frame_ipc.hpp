#pragma once

namespace pixvqa {

// Serve FIPC/3 over stdin/stdout. Diagnostics must stay on stderr.
int run_frame_worker(const char* version, const char* build);

}  // namespace pixvqa
